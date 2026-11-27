"""
Role-conditioned candidate generation and heuristic task selection.

For each role (pickup/retrieval, relay, goal/delivery, return/reallocation) the
CandidateFeatureBuilder enumerates admissible targets, applies the role-aware
feasibility masks and ranks them with a role-specific heuristic score h(.).
HeuristicTaskSelector picks the highest-scoring admissible candidate
(argmax_a h(a)), falling back to a neighbouring-sector transition when no
candidate is admissible.
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Set, Tuple, Optional, Any

import numpy as np

from rbtarware.definitions import (
    AgentType, MissionType, Mission, RewardConfig, RequestPriority, CollisionLayers
)
from rbtarware.utils.utils import (
    coords_to_flat, flat_to_coords, ewma,
    get_doss_swap_locations, _inv_time_bonus
)


# =============================================================================
#                           CONFIGURATION
# =============================================================================
@dataclass
class CandidateConfig:
    """Configuration for candidate-based action space."""
    max_candidates: int = 16
    candidate_features: int = 14

    # Scoring weights for different roles
    pickup_weights: Dict[str, float] = field(default_factory=lambda: {
        'priority': 2.0,
        'age': 1.5,
        'order_match': 2.0,
        'distance': -0.05,
        'capability_match': 1.0
    })

    relay_weights: Dict[str, float] = field(default_factory=lambda: {
        'goal_dist': -0.15,
        'req_prob': -2.0,
        'congestion': -1.0,
        'distance': -0.02
    })

    goal_weights: Dict[str, float] = field(default_factory=lambda: {
        'queue_len': -3.0,
        'distance': -0.1,
        'congestion': -0.5
    })

    return_weights: Dict[str, float] = field(default_factory=lambda: {
        'req_prob': -2.5,
        'distance': -0.03,
        'congestion': -0.5
    })



# =============================================================================
#                      CANDIDATE FEATURE BUILDER
# =============================================================================

class CandidateFeatureBuilder:
    """
    Builds role-specific candidate sets with features and heuristic scores.

    For each role (pickup, relay, goal, return), generates:
    - Candidate locations (x, y)
    - Feature vectors per candidate
    - Validity masks
    - Associated objects (shelves, goals, etc.)
    """

    # Feature indices for interpretability and debugging
    FEAT_DX = 0  # Relative x position (normalized)
    FEAT_DY = 1  # Relative y position (normalized)
    FEAT_DIST = 2  # Manhattan distance (normalized)
    FEAT_REQ_PROB = 3  # Request probability of location/shelf
    FEAT_CONGESTION = 4  # Local congestion measure
    FEAT_GOAL_DIST = 5  # Distance to nearest goal sector
    FEAT_PRIORITY = 6  # Task priority (shelves)
    FEAT_AGE = 7  # Task age / waiting time
    FEAT_QUEUE_LEN = 8  # Goal queue length
    FEAT_IS_REQUESTED = 9  # Binary: is shelf currently requested?
    FEAT_ORDER_MATCH = 10  # Binary: matches order of carried shelves?
    FEAT_CAPABILITY = 11  # Capability compatibility score
    FEAT_SECTOR_SAME = 12  # Binary: same sector as agent?
    FEAT_SCORE = 13  # Pre-computed heuristic score

    N_FEATURES = 14

    def __init__(self, env, config: CandidateConfig = None):
        self.env = env
        self.config = config or CandidateConfig()
        self.max_candidates = self.config.max_candidates

        # Cache for efficiency
        self._goal_positions = None
        self._shelf_positions = None

    def build_candidates(
        self,
        agent,
        role: str,
        controller=None  # Optional: for checking reservations
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple], List[Any]]:
        """
        Build candidate features and mask for given role.

        Args:
            agent: The agent making the decision
            role: One of "pickup", "relay", "goal", "return"
            controller: Optional controller for reservation checking

        Returns:
            features: (K, F_cand) candidate feature matrix
            mask: (K,) validity mask (1=valid, 0=padded)
            coords: List of (x, y) coordinates for each candidate
            objects: List of associated objects (shelf, goal location, etc.)
        """
        if role == "pickup":
            return self._build_pickup_candidates(agent, controller)
        elif role == "relay":
            return self._build_relay_candidates(agent, controller)
        elif role == "goal":
            return self._build_goal_candidates(agent, controller)
        elif role == "return":
            return self._build_return_candidates(agent, controller)
        else:
            raise ValueError(f"Unknown role: {role}")

    def _build_pickup_candidates(
        self,
        agent,
        controller=None
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple], List[Any]]:
        """
        Pickup candidates: requested shelves in agent's sector.

        Scoring prioritizes:
        - High priority shelves
        - Older requests (age)
        - Order batching (same order as carried shelves)
        - Proximity
        - Capability compatibility
        """
        env = self.env
        sector_id = agent.sector_id
        weights = self.config.pickup_weights

        raw_candidates = []

        for shelf in env.request_queue:
            # Sector filter
            shelf_sector = env.get_sector((shelf.x, shelf.y))
            if shelf_sector != sector_id:
                continue

            # Skip if already being carried
            if any(shelf in a.carrying_shelves for a in env.agents):
                continue

            # Skip if reserved by another agent
            if controller and self._is_shelf_reserved(shelf, agent, controller):
                continue

            # Capability check
            can_pick = agent.can_pick_shelf(shelf) if hasattr(agent, 'can_pick_shelf') else True
            capability_score = 1.0 if can_pick else 0.0

            if not can_pick and not self._picker_available_for_shelf(agent, shelf):
                continue

            # Compute features
            dx = shelf.x - agent.x
            dy = shelf.y - agent.y
            dist = abs(dx) + abs(dy)

            priority = getattr(shelf, 'priority', 1.0)
            age = shelf.age(env._cur_steps)/env.max_steps
            req_prob = self._get_request_probability(shelf.x, shelf.y)
            congestion = self._local_congestion(shelf.x, shelf.y)
            goal_dist = self._min_goal_distance(shelf.x, shelf.y)

            # Order matching bonus
            order_match = self._compute_order_match(agent, shelf)

            # Heuristic score
            # p= priority if priority not isinstance(RequestPriority) else priority.real
            score = (
                weights['priority'] * priority +
                weights['age'] * age+
                weights['order_match'] * order_match +
                weights['distance'] * dist +
                weights.get('capability_match', 1.0) * capability_score
            )

            raw_candidates.append({
                'x': shelf.x,
                'y': shelf.y,
                'dx': dx,
                'dy': dy,
                'dist': dist,
                'req_prob': req_prob,
                'congestion': congestion,
                'goal_dist': goal_dist,
                'priority': priority,
                'age': age,
                'queue_len': 0,
                'is_requested': 1.0,
                'order_match': order_match,
                'capability': capability_score,
                'sector_same': 1.0,
                'score': score,
                'obj': shelf
            })

        return self._format_candidates(raw_candidates, agent)

    def _build_relay_candidates(
        self,
        agent,
        controller=None
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple], List[Any]]:
        """
        Relay candidates: empty locations for placing shelves.

        Scoring prioritizes:
        - Proximity to goal sectors
        - Low request probability (less likely to need the spot)
        - Low congestion
        - Reasonable distance from agent
        """
        env = self.env
        sector_id = agent.sector_id
        weights = self.config.relay_weights

        raw_candidates = []

        # Get empty placement locations in neighboring/current sectors.
        # Strict no-swap semantics: relay placement must never target an
        # occupied shelf cell, even if the occupant is not currently requested.
        empty_locs = []
        sector_hierarchy = env.get_neighbor_sectors(sector_id)

        for sid in sector_hierarchy:
            empty_locs += self._get_empty_locations(sid)
        if len(empty_locs) < 1:
            empty_locs = self._get_empty_locations(sector_id)
        for (x, y) in empty_locs:
            # Skip if reserved or if the cell became occupied after candidate generation.
            if (controller and self._is_location_reserved(x, y, agent, controller)):
                continue
            if env.grid[CollisionLayers.SHELVES, y, x] != 0:
                continue

            dx = x - agent.x
            dy = y - agent.y
            dist = abs(dx) + abs(dy)

            req_prob = self._get_request_probability(x, y)
            congestion = self._local_congestion(x, y)
            goal_dist = self._min_goal_distance(x, y)

            # Score: prefer close to goals, low request prob, low congestion
            score = (
                weights['goal_dist'] * goal_dist +
                weights['req_prob'] * req_prob +
                weights['congestion'] * congestion +
                weights['distance'] * dist
            )

            raw_candidates.append({
                'x': x,
                'y': y,
                'dx': dx,
                'dy': dy,
                'dist': dist,
                'req_prob': req_prob,
                'congestion': congestion,
                'goal_dist': goal_dist,
                'priority': 0,
                'age': 0,
                'queue_len': 0,
                'is_requested': 0,
                'order_match': 0,
                'capability': 1.0,
                'sector_same': 1.0,
                'score': score,
                'obj': None
            })

        return self._format_candidates(raw_candidates, agent)

    def _build_goal_candidates(
        self,
        agent,
        controller=None
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple], List[Any]]:
        """
        Goal candidates: goal stations for delivery.

        Scoring prioritizes:
        - Short queue lengths
        - Proximity
        - Low congestion
        """
        env = self.env
        sector_id = agent.sector_id
        weights = self.config.goal_weights

        raw_candidates = []

        target_shelf = getattr(agent, "last_requested_shelf", None)
        required_goal = None
        if getattr(env, "enforce_assigned_goal", False) and target_shelf is not None:
            order = getattr(target_shelf, "in_order", None)
            if order is not None and target_shelf in getattr(order, "items", []):
                required_goal = order.goal_locations[order.items.index(target_shelf)]

        for (gx, gy) in env.goals:
            if required_goal is not None and (gx, gy) != required_goal:
                continue

            goal_sector = env.get_sector((gx, gy))

            # Include goals in current sector or adjacent sectors
            if goal_sector != sector_id:
                if not env.is_neighbor_sector(sector_id, goal_sector):
                    continue

            dx = gx - agent.x
            dy = gy - agent.y
            dist = abs(dx) + abs(dy)

            queue_len = self._goal_queue_length(gx, gy)
            congestion = self._local_congestion(gx, gy)

            # Is this the assigned goal for carried shelf?
            goal_match = self._compute_goal_match(agent, gx, gy)

            score = (
                weights['queue_len'] * queue_len +
                weights['distance'] * dist +
                weights['congestion'] * congestion +
                2.0 * goal_match  # Bonus for matching assigned goal
            )

            sector_same = 1.0 if goal_sector == sector_id else 0.0

            raw_candidates.append({
                'x': gx,
                'y': gy,
                'dx': dx,
                'dy': dy,
                'dist': dist,
                'req_prob': 0,
                'congestion': congestion,
                'goal_dist': 0,
                'priority': goal_match,
                'age': 0,
                'queue_len': queue_len,
                'is_requested': 0,
                'order_match': goal_match,
                'capability': 1.0,
                'sector_same': sector_same,
                'score': score,
                'obj': (gx, gy)  # Goal location tuple
            })

        return self._format_candidates(raw_candidates, agent)

    def _build_return_candidates(
        self,
        agent,
        controller=None
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple], List[Any]]:
        """
        Return candidates: empty storage slots for returning non-requested shelves.

        Similar to relay but optimized for shelf return after delivery.
        """
        env = self.env
        sector_id = agent.sector_id
        weights = self.config.return_weights

        raw_candidates = []

        # Prefer returning the delivered/non-requested shelf to its home sector.
        # This closes the no-swap storage loop: pickup creates an empty slot in
        # the home sector, and final reallocation consumes an empty slot there.
        target_shelf = getattr(agent, "last_unrequested_shelf", None)
        home_sector = getattr(target_shelf, "home_sector", None) if target_shelf is not None else None
        home_xy = None
        if target_shelf is not None and hasattr(target_shelf, "home_x") and hasattr(target_shelf, "home_y"):
            home_xy = (int(target_shelf.home_x), int(target_shelf.home_y))

        target_sectors = []
        if home_sector is not None and 0 <= int(home_sector) < env.num_sectors:
            target_sectors.append(int(home_sector))
        target_sectors.append(int(sector_id))
        for sid in env.get_neighbor_sectors(sector_id):
            if sid not in target_sectors:
                target_sectors.append(int(sid))

        empty_locs = []
        seen = set()
        for sid in target_sectors:
            for loc in self._get_empty_locations(sid):
                if loc not in seen:
                    empty_locs.append(loc)
                    seen.add(loc)

        for (x, y) in empty_locs:
            # Skip if reserved or no longer empty
            if controller and self._is_location_reserved(x, y, agent, controller):
                continue

            if env._is_highway(x, y) or env.grid[CollisionLayers.SHELVES, y, x] != 0:
                continue

            dx = x - agent.x
            dy = y - agent.y
            dist = abs(dx) + abs(dy)

            req_prob = self._get_request_probability(x, y)
            congestion = self._local_congestion(x, y)

            cand_sector = int(env.get_sector((x, y)))
            home_sector_bonus = 1.0 if home_sector is not None and cand_sector == int(home_sector) else 0.0
            home_slot_bonus = 0.0
            home_dist = 0.0
            if home_xy is not None:
                home_dist = abs(x - home_xy[0]) + abs(y - home_xy[1])
                home_slot_bonus = 1.0 if (x, y) == home_xy else 0.0

            score = (
                weights['req_prob'] * req_prob +
                weights['distance'] * dist +
                weights['congestion'] * congestion +
                3.0 * home_slot_bonus +
                1.5 * home_sector_bonus -
                0.05 * home_dist
            )

            raw_candidates.append({
                'x': x,
                'y': y,
                'dx': dx,
                'dy': dy,
                'dist': dist,
                'req_prob': req_prob,
                'congestion': congestion,
                'goal_dist': self._min_goal_distance(x, y),
                'priority': home_sector_bonus,
                'age': 0,
                'queue_len': 0,
                'is_requested': 0,
                'order_match': home_slot_bonus,
                'capability': 1.0,
                'sector_same': 1.0 if cand_sector == int(sector_id) else 0.0,
                'score': score,
                'obj': target_shelf
            })

        return self._format_candidates(raw_candidates, agent)

    def _format_candidates(
        self,
        raw_candidates: List[dict],
        agent
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple], List[Any]]:
        """
        Sort by score, take top K, and format into arrays.
        """
        # Sort by score descending
        raw_candidates.sort(key=lambda c: c['score'], reverse=True)

        # Take top K
        selected = raw_candidates[:self.max_candidates]

        # Initialize outputs
        features = np.zeros((self.max_candidates, self.N_FEATURES), dtype=np.float32)
        mask = np.zeros(self.max_candidates, dtype=np.float32)
        coords = [(0, 0)] * self.max_candidates  # Placeholder coords
        objects = [None] * self.max_candidates

        # Normalization factor
        grid_max = max(self.env.grid_size)

        for i, cand in enumerate(selected):
            # Normalized features
            features[i, self.FEAT_DX] = cand['dx'] / grid_max
            features[i, self.FEAT_DY] = cand['dy'] / grid_max
            features[i, self.FEAT_DIST] = cand['dist'] / grid_max
            features[i, self.FEAT_REQ_PROB] = cand['req_prob']
            features[i, self.FEAT_CONGESTION] = min(cand['congestion'], 1.0)
            features[i, self.FEAT_GOAL_DIST] = cand['goal_dist'] / grid_max
            features[i, self.FEAT_PRIORITY] = cand['priority']
            features[i, self.FEAT_AGE] = min(cand['age'] / 100.0, 1.0)
            features[i, self.FEAT_QUEUE_LEN] = min(cand['queue_len'] / 10.0, 1.0)
            features[i, self.FEAT_IS_REQUESTED] = cand['is_requested']
            features[i, self.FEAT_ORDER_MATCH] = cand['order_match']
            features[i, self.FEAT_CAPABILITY] = cand['capability']
            features[i, self.FEAT_SECTOR_SAME] = cand['sector_same']
            features[i, self.FEAT_SCORE] = cand['score']  # Keep raw for learning

            mask[i] = 1.0
            coords[i] = (cand['x'], cand['y'])
            objects[i] = cand.get('obj', None)

        return features, mask, coords, objects

    # ==================== Helper Methods ====================

    def _get_empty_locations(self, sector_id: int) -> List[Tuple[int, int]]:
        """Get empty shelf locations in sector."""
        env = self.env
        empty_map = env.get_empty_shelf_information(sector=sector_id)

        locations = []
        for loc_id, is_empty in enumerate(empty_map):
            if is_empty > 0:
                # Convert location ID to coordinates
                # This depends on your env.action_id_to_coords_map structure
                non_goal_ids = [aid for aid, c in env.action_id_to_coords_map.items()
                                if (c[1], c[0]) not in env.goals]
                if loc_id < len(non_goal_ids):
                    aid = non_goal_ids[loc_id]
                    if aid in env.action_id_to_coords_map:
                        coords = env.action_id_to_coords_map[aid]
                        x, y = coords[1], coords[0]  # Note coordinate swap
                        if env.get_sector((x, y)) == sector_id:
                            locations.append((x, y))

        return locations

    def _get_request_probability(self, x: int, y: int) -> float:
        """Get request probability at location."""
        env = self.env
        if hasattr(env, 'get_request_probability_map'):
            prob_map = env.get_request_probability_map()
            if 0 <= y < prob_map.shape[0] and 0 <= x < prob_map.shape[1]:
                return float(prob_map[y, x])
        return 0.0

    def _local_congestion(self, x: int, y: int, radius: int = 2) -> float:
        """Compute local agent density."""
        count = 0
        for agent in self.env.agents:
            if abs(agent.x - x) <= radius and abs(agent.y - y) <= radius:
                count += 1
        return count / ((2 * radius + 1) ** 2)

    def _min_goal_distance(self, x: int, y: int) -> float:
        """Manhattan distance to nearest goal."""
        env = self.env
        if not env.goals:
            return 0.0
        return min(abs(x - gx) + abs(y - gy) for (gx, gy) in env.goals)

    def _goal_queue_length(self, gx: int, gy: int) -> int:
        """Count agents at or heading to this goal."""
        count = 0
        for agent in self.env.agents:
            # At goal
            if (agent.x, agent.y) == (gx, gy):
                count += 1
            # Heading to goal
            elif hasattr(agent, 'path') and agent.path:
                if len(agent.path) > 0 and agent.path[-1] == (gx, gy):
                    count += 1
        return count

    def _compute_order_match(self, agent, shelf) -> float:
        """Check if shelf matches order of carried shelves."""
        if not hasattr(shelf, 'in_order') or shelf.in_order is None:
            return 0.0

        for carried in agent.carrying_shelves:
            if hasattr(carried, 'in_order') and carried.in_order == shelf.in_order:
                return 1.0
        return 0.0

    def _compute_goal_match(self, agent, gx: int, gy: int) -> float:
        """Check if goal matches assigned goal for carried shelves."""
        for shelf in agent.carrying_shelves:
            if hasattr(shelf, 'in_order') and shelf.in_order:
                order = shelf.in_order
                if shelf in order.items:
                    idx = order.items.index(shelf)
                    if idx < len(order.goal_locations):
                        assigned_goal = order.goal_locations[idx]
                        if (gx, gy) == assigned_goal:
                            return 1.0
        return 0.0

    def _is_shelf_reserved(self, shelf, agent, controller) -> bool:
        """Check if shelf is reserved by another agent."""
        if controller is None:
            return False
        assigned_items = getattr(controller, 'assigned_items', {})
        if shelf.id in assigned_items:
            return assigned_items[shelf.id] != agent
        return False

    def _is_location_reserved(self, x: int, y: int, agent, controller) -> bool:
        """Check if location is reserved by another agent."""
        if controller is None:
            return False
        reserved_loc = getattr(controller, 'reserved_loc', {})
        # Find location ID
        coords_to_id = {v: k for k, v in self.env.action_id_to_coords_map.items()}
        loc_id = coords_to_id.get((y, x))  # Note coordinate swap
        if loc_id and loc_id in reserved_loc:
            return reserved_loc[loc_id] != agent
        return False

    def _picker_available_for_shelf(self, agent, shelf) -> bool:
        """Check if a picker is available to assist with this shelf."""
        env = self.env
        if not hasattr(shelf, 'required_capability'):
            return True

        for picker in env.agents:
            if picker.type != AgentType.PICKER:
                continue
            # Check if picker is nearby and has capability
            if abs(picker.x - shelf.x) <= 1 and abs(picker.y - shelf.y) <= 1:
                if hasattr(picker, 'capabilities'):
                    if shelf.required_capability in picker.capabilities:
                        return True
        return False



# =============================================================================
#                      HEURISTIC TASK SELECTOR
# =============================================================================

class HeuristicTaskSelector:
    """Selects a macro-action target for an agent's current role by argmax_a h(a)."""

    def __init__(self, env, config: CandidateConfig = None):
        self.env = env
        self.config = config or CandidateConfig()
        self.num_sectors = env.num_sectors
        self.node_feat_dim = 16
        self.candidate_builder = CandidateFeatureBuilder(env, self.config)
        self.sector_node = None
        self._coords_to_id = None

    @property
    def coords_to_id(self):
        if self._coords_to_id is None:
            self._coords_to_id = {v: k for k, v in self.env.action_id_to_coords_map.items()}
        return self._coords_to_id


    def build_sector_graph_state(self, agent) -> Tuple[np.ndarray, np.ndarray]:
        env = self.env
        N = self.num_sectors
        F = self.node_feat_dim

        node_feats = np.zeros((N, F), dtype=np.float32)
        adj = np.zeros((N, N), dtype=np.float32)

        # Build adjacency
        if hasattr(env, 'get_neighbor_sectors'):
            for s in range(N):
                for n in env.get_neighbor_sectors(s):
                    adj[s, n] = 1.0
        else:
            adj[:] = 1.0
        np.fill_diagonal(adj, 1.0)
        # Normalize adjacency
        row_sums = adj.sum(axis=1, keepdims=True) + 1e-8
        adj = adj / row_sums

        # Precompute values
        prob_map = env.get_request_probability_map() if hasattr(env, 'get_request_probability_map') else None
        congestion = env.get_congestion_per_sector()
        agent_xy = np.array([agent.x, agent.y])
        load_ratio = len(agent.carrying_shelves) / max(1, agent.load_capacity)

        for sid in range(N-1):
            # Get sector requests
            n_requests = 0
            # print(sid,N)
            if self.sector_node and sid in self.sector_node.sector_queues:
                n_requests = len(self.sector_node.sector_queues[sid])

            # AGVs in sector
            agvs_in_sector = [a for a in env.agents
                              if a.type == AgentType.AGV and a.sector_id == sid]
            n_agvs = len(agvs_in_sector)
            n_busy = sum(1 for a in agvs_in_sector if a.busy)
            free_cap = sum(max(0, a.load_capacity - len(a.carrying_shelves))
                           for a in agvs_in_sector)

            # Goals in sector
            n_goals = sum(1 for g in env.goals if env.get_sector(g) == sid)

            # Probability mass
            prob_mass = 0.0
            if prob_map is not None:
                for flat in env.get_sector_locations(sid):
                    x, y = flat_to_coords(flat, env.grid_size)
                    if 0 <= y < prob_map.shape[0] and 0 <= x < prob_map.shape[1]:
                        prob_mass += prob_map[y, x]

            # Distances
            center = env.sector_centers[sid]
            dist_to_agent = np.linalg.norm(center - agent_xy)
            dist_to_goal = env.nearest_goal_dist(sid)
            mean_goal_dist = env.mean_dist_to_goals(sid)

            # Relocation features
            is_current = 1.0 if sid == agent.sector_id else 0.0

            # Build feature vector
            node_feats[sid] = np.array([
                n_requests / 20.0,
                prob_mass,
                n_agvs / 10.0,
                n_busy / 10.0,
                free_cap / 10.0,
                n_goals / 5.0,
                dist_to_goal / 30.0,
                mean_goal_dist / 30.0,
                load_ratio,
                dist_to_agent / 30.0,
                congestion[sid],
                is_current,
                0.0,  # Placeholder
                0.0,  # Placeholder
                0.0,  # Placeholder
                0.0  # Placeholder
            ], dtype=np.float32)
        norm_cols = list(range(11))
        for c in norm_cols:
            col_max = np.abs(node_feats[:, c]).max() + 1e-6
            node_feats[:, c] /= col_max

        return node_feats, adj

    def build_border_features(self, agent, node_feats: np.ndarray) -> np.ndarray:
        env = self.env
        F = node_feats.shape[1]
        border = np.zeros((4, F), dtype=np.float32)

        sector_id = agent.sector_id
        directions = ["up", "down", "left", "right"]

        for i, d in enumerate(directions):
            neighbor_sid = env.get_neighbor(sector_id, d)
            if neighbor_sid is not None and 0 <= neighbor_sid < self.num_sectors:
                border[i] = node_feats[neighbor_sid]

        return border

    def build_sector_mask(self, agent) -> np.ndarray:
        """Build mask for valid sector transitions."""
        env = self.env
        mask = np.zeros(4, dtype=np.float32)

        sector_id = agent.sector_id
        directions = ["up", "down", "left", "right"]

        for i, d in enumerate(directions):
            neighbor = env.get_neighbor(sector_id, d)
            if neighbor is not None:
                mask[i] = 1.0

        return mask

    def _select_heuristic_action(
        self,
        role: str,
        candidate_feats: np.ndarray,
        candidate_mask: np.ndarray,
        border_feats: np.ndarray,
        sector_mask: np.ndarray,
        allow_sector_change: bool = True,
    ) -> Optional[int]:
        K = self.config.max_candidates
        if candidate_mask is not None and float(np.sum(candidate_mask)) > 0.0:
            h = candidate_feats[:, CandidateFeatureBuilder.FEAT_SCORE].astype(np.float64)
            h = np.where(candidate_mask > 0, h, -np.inf)
            return int(np.argmax(h))

        if (not allow_sector_change) or sector_mask is None or float(np.sum(sector_mask)) <= 0.0:
            return None

        direction_scores = np.full(4, -np.inf, dtype=np.float64)
        for i in range(4):
            if sector_mask[i] <= 0:
                continue
            f = border_feats[i]
            request_pressure = float(f[0]) if len(f) > 0 else 0.0
            free_capacity = float(f[4]) if len(f) > 4 else 0.0
            goal_distance = float(f[6]) if len(f) > 6 else 0.0
            agent_distance = float(f[9]) if len(f) > 9 else 0.0
            congestion = float(f[10]) if len(f) > 10 else 0.0

            if role == "pickup":
                score = 2.0 * request_pressure + 0.5 * free_capacity - congestion - 0.2 * agent_distance
            elif role in {"relay", "goal"}:
                score = -goal_distance - congestion - 0.2 * agent_distance
            else:  # return / reallocation
                score = free_capacity - congestion - 0.2 * agent_distance
            direction_scores[i] = score

        if not np.isfinite(direction_scores).any():
            return None
        return K + int(np.argmax(direction_scores))

    def request_decision(
        self,
        role: str,
        agent,
        controller=None,
        allow_sector_change: bool = True
    ) -> Tuple[str, Any]:
        node_feats, _adj = self.build_sector_graph_state(agent)
        border_feats = self.build_border_features(agent, node_feats)
        sector_mask = self.build_sector_mask(agent)

        if not allow_sector_change:
            sector_mask[:] = 0.0

        cand_feats, cand_mask, coords, objects = self.candidate_builder.build_candidates(
            agent, role, controller
        )

        if cand_mask.sum() == 0 and sector_mask.sum() == 0:
            return None, None

        action_idx = self._select_heuristic_action(
            role=role,
            candidate_feats=cand_feats,
            candidate_mask=cand_mask,
            border_feats=border_feats,
            sector_mask=sector_mask,
            allow_sector_change=allow_sector_change,
        )
        if action_idx is None:
            return None, None

        K = self.config.max_candidates
        if action_idx < K:
            if cand_mask[action_idx] > 0:
                x, y = coords[action_idx]
                return "candidate", (x, y, objects[action_idx])
            return None, None

        direction_idx = action_idx - K
        directions = ["up", "down", "left", "right"]
        if sector_mask[direction_idx] > 0:
            direction = directions[direction_idx]
            target_sector = self.env.get_neighbor(agent.sector_id, direction)
            return "sector", (direction, target_sector)
        return None, None

    def record_outcome(self, agent, outcome: Dict, done: bool = False) -> Dict:
        """Called by the controller when a macro-action terminates. No-op for the heuristic."""
        return {}
