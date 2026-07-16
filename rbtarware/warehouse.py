import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Set, Any
import gymnasium as gym
import networkx as nx
import numpy as np
import pyastar2d
from gymnasium import spaces
from pyastar2d import Heuristic
from scipy.spatial.distance import cdist
import os

from rbtarware.agent_reward import LocalReward


os.environ["OMP_NUM_THREADS"] = "1"
from rbtarware.definitions import (Action, AgentType, Direction,
                                   RewardType, CollisionLayers, OrderStatus, Order, MissionType)
from rbtarware.utils import find_sections, get_next_micro_action
import time

from rbtarware.utils.utils import flat_to_coords, coords_to_flat, doss_adjust

_FIXING_CLASH_TIME = 4
_STUCK_THRESHOLD = 5
_MAX_BATTERY = 100.0
_BATTERY_CONSUMPTION_RATE = 0.00001  # Battery consumed per step
_CHARGING_RATE = 2.0  # Battery charged per step at charging station


# =============================================================================
#                    CONGESTION TRACKING DATA STRUCTURES
# =============================================================================

@dataclass
class CongestionSnapshot:
    timestep: int
    agents_per_goal: Dict[Tuple[int, int], int]  # goal_pos -> agent count
    agents_per_goal_sector: Dict[int, int]  # sector_id -> agent count
    total_agents_at_goals: int
    total_agents_in_goal_sectors: int
    goal_density: float  # agents at goals / num goals
    goal_sector_density: float  # agents in goal sectors / num goal sectors
    sector_congestion: Dict[int, float]  # sector_id -> zeta_i(t)
    sector_congestion_mean: float        # (1 / N_S) * sum_i zeta_i(t)

    # Carrying status at goals
    loaded_agents_at_goals: int  # agents carrying shelves at goals
    unloaded_agents_at_goals: int  # empty agents at goals


@dataclass
class CongestionTracker:
    history: List[CongestionSnapshot] = field(default_factory=list)
    def add_snapshot(self, snapshot: CongestionSnapshot):
        """Add a congestion snapshot to history."""
        self.history.append(snapshot)

    def get_congestion_index(self) -> float:
        if not self.history:
            return 0.0

        means = [float(getattr(s, "sector_congestion_mean", 0.0)) for s in self.history]
        return float(np.mean(means)) if means else 0.0

    def get_goal_count_std_ci(self) -> float:
        """Legacy diagnostic: std over time of the total agents at goal cells."""
        if not self.history:
            return 0.0

        agents_at_goals = [s.total_agents_at_goals for s in self.history]
        return float(np.std(agents_at_goals))

    def get_goal_sector_ci(self) -> float:
        """Legacy diagnostic: std over time of agents in goal sectors."""
        if not self.history:
            return 0.0

        agents_in_sectors = [s.total_agents_in_goal_sectors for s in self.history]
        return float(np.std(agents_in_sectors))

    def get_per_goal_ci(self) -> Dict[Tuple[int, int], float]:
        """Legacy diagnostic: std over time for each individual goal location."""
        if not self.history:
            return {}

        all_goals = set()
        for snapshot in self.history:
            all_goals.update(snapshot.agents_per_goal.keys())

        per_goal_ci = {}
        for goal in all_goals:
            counts = [s.agents_per_goal.get(goal, 0) for s in self.history]
            per_goal_ci[goal] = float(np.std(counts))

        return per_goal_ci

    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive congestion statistics for the episode."""
        if not self.history:
            return {
                'CI': 0.0,
                'CI_sector_mean': 0.0,
                'CI_goal_std': 0.0,
                'CI_goal_sector_std': 0.0,
                'CI_goal_sectors': 0.0,  # backward-compatible alias
                'mean_agents_at_goals': 0.0,
                'max_agents_at_goals': 0,
                'mean_goal_density': 0.0,
                'loaded_ratio_at_goals': 0.0,
                'mean_sector_congestion': 0.0,
                'max_sector_congestion_mean': 0.0,
            }

        agents_at_goals = [s.total_agents_at_goals for s in self.history]
        goal_densities = [s.goal_density for s in self.history]
        sector_means = [float(getattr(s, "sector_congestion_mean", 0.0)) for s in self.history]

        total_loaded = sum(s.loaded_agents_at_goals for s in self.history)
        total_at_goals = sum(agents_at_goals)
        ci = self.get_congestion_index()
        goal_sector_std = self.get_goal_sector_ci()
        return {
            # Primary paper metric: mean_t mean_i zeta_i(t), lower is better.
            'CI': ci,
            'CI_sector_mean': ci,
            'mean_sector_congestion': ci,
            'max_sector_congestion_mean': float(np.max(sector_means)) if sector_means else 0.0,

            # Legacy/diagnostic imbalance metrics retained under explicit names.
            'CI_goal_std': self.get_goal_count_std_ci(),
            'CI_goal_sector_std': goal_sector_std,
            'CI_goal_sectors': goal_sector_std,  # backward-compatible alias
            'per_goal_std': self.get_per_goal_ci(),

            'mean_agents_at_goals': float(np.mean(agents_at_goals)),
            'max_agents_at_goals': int(np.max(agents_at_goals)),
            'min_agents_at_goals': int(np.min(agents_at_goals)),
            'std_agents_at_goals': float(np.std(agents_at_goals)),
            'mean_goal_density': float(np.mean(goal_densities)),
            'loaded_ratio_at_goals': total_loaded / max(total_at_goals, 1),
            'num_snapshots': len(self.history),
        }

    def reset(self):
        """Reset tracker for new episode."""
        self.history.clear()
class Entity:
    def __init__(self, id_: int, x: int, y: int):
        self.id = id_
        self.prev_x = None
        self.prev_y = None
        self.x = x
        self.y = y

class Agent(Entity):
    counter = 0

    def __init__(self, x: int, y: int, dir_: Direction, agent_type: AgentType,
                 capabilities: Optional[Set[int]] = None, load_capacity: int = 1):
        self.replan = False
        Agent.counter += 1
        super().__init__(Agent.counter, x, y)
        self.dir = dir_
        self.req_action: Optional[Action] = None
        self.carrying_shelves: List['Shelf'] = []  # Changed to list for multiple shelves
        self.previous_cargo: List['Shelf'] = []  # Changed to list for multiple shelves
        self.delivered_shelves: List['Shelf'] = []  # Changed to list for multiple shelves
        self.canceled_action = None
        self.has_delivered = False
        self.path = None
        self.current_path = []
        self.busy = False
        self.fixing_clash = 0
        self.type = agent_type
        self.action_completed = False
        # True when the current macro-action terminated unsuccessfully.
        # The controller consumes this flag to clear/replan stale missions.
        self.failed_macro_action = False
        self.target = 0
        self.mission_type = None
        self.request_queue = None

        # New attributes
        self.battery = _MAX_BATTERY
        # PATCH 1: Fix mutable default argument — use None sentinel + copy
        self.capabilities = capabilities.copy() if capabilities is not None else {0}
        self.load_capacity = load_capacity if agent_type == AgentType.AGV else 0
        self.is_charging = False
        self.assigned_order: Optional[Order] = None
        self.bio_arbiter = None
        self.near_by = ['Agent']

    @property
    def carrying_shelf(self):
        """Backward compatibility property"""
        return self.carrying_shelves[len(self.carrying_shelves) - 1] if self.carrying_shelves else None

    @property
    def num_carrying(self) -> int:
        return len(self.carrying_shelves)

    @property
    def can_carry_more(self) -> bool:
        # Strict no-swap semantics: an agent can pick/load only when it has
        # physical capacity.  The previous ``or self.last_unrequested_shelf``
        # branch allowed a full agent to pick by swapping out an unrequested
        # shelf, which complicates shelf ownership and return accounting.
        return self.num_carrying < self.load_capacity

    @property
    def full_capacity(self) -> bool:
        return not self.num_carrying < self.load_capacity

    @property
    def last_unrequested_shelf(self) -> Optional['Shelf']:
        """Return FILO-consistent last carried shelf that is NOT currently requested."""

        request_queue = self.request_queue
        for shelf in reversed(self.carrying_shelves):
            if shelf not in request_queue:
                return shelf
        return None

    @property
    def last_requested_shelf(self) -> Optional['Shelf']:
        """Return FILO-consistent last carried shelf that IS currently requested."""

        request_queue = self.request_queue
        for shelf in reversed(self.carrying_shelves):
            if shelf in request_queue:
                return shelf
        return None

    def can_pick_shelf(self, shelf: 'Shelf') -> bool:
        """Check if agent has required capabilities for shelf"""
        if self.type == AgentType.PICKER:
            return shelf.required_capability in self.capabilities
        elif self.type in [AgentType.AGV, AgentType.AGENT]:
            return self.can_carry_more
        return False

    def undelivered_shelves(self) -> List['Shelf']:
        return [shelf for shelf in self.carrying_shelves if shelf not in self.delivered_shelves]

    def req_location(self, grid_size) -> Tuple[int, int]:
        if self.req_action != Action.FORWARD:
            return self.x, self.y
        # grid_size = (rows, cols)
        max_y, max_x = grid_size[0] - 1, grid_size[1] - 1
        dx, dy = 0, 0
        if self.dir == Direction.UP:
            dx, dy = 0, -1
        elif self.dir == Direction.DOWN:
            dx, dy = 0, 1
        elif self.dir == Direction.LEFT:
            dx, dy = -1, 0
        elif self.dir == Direction.RIGHT:
            dx, dy = 1, 0
        elif self.dir == Direction.UP_LEFT:
            dx, dy = -1, -1
        elif self.dir == Direction.UP_RIGHT:
            dx, dy = 1, -1
        elif self.dir == Direction.DOWN_LEFT:
            dx, dy = -1, 1
        elif self.dir == Direction.DOWN_RIGHT:
            dx, dy = 1, 1
        else:
            raise ValueError(f"Unexpected direction: {self.dir}")

        nx = max(0, min(max_x, self.x + dx))
        ny = max(0, min(max_y, self.y + dy))
        return nx, ny

    def req_direction(self) -> Direction:
        turn_ring = [
            Direction.UP,  # 0
            Direction.UP_RIGHT,  # 1
            Direction.RIGHT,  # 2
            Direction.DOWN_RIGHT,  # 3
            Direction.DOWN,  # 4
            Direction.DOWN_LEFT,  # 5
            Direction.LEFT,  # 6
            Direction.UP_LEFT,  # 7
        ]

        if self.dir not in turn_ring:
            raise ValueError(f"Unexpected direction: {self.dir}")

        idx = turn_ring.index(self.dir)

        if self.req_action == Action.RIGHT:
            # rotate clockwise 45°
            new_idx = (idx + 1) % len(turn_ring)
            return turn_ring[new_idx]
        elif self.req_action == Action.LEFT:
            # rotate counter-clockwise 45°
            new_idx = (idx - 1) % len(turn_ring)
            return turn_ring[new_idx]
        else:
            # FORWARD, REVERSE, or NOOP → keep same facing
            return self.dir

class ChargingStation(Entity):
    """Represents a charging station where agents can recharge"""
    counter = 0

    def __init__(self, x: int, y: int):
        ChargingStation.counter += 1
        super().__init__(ChargingStation.counter, x, y)
        self.occupied = False
        self.charging_agent = None
class Shelf(Entity):
    counter = 0

    def __init__(self, x, y, required_capability: int = 0, current_sector: int = 0):
        Shelf.counter += 1
        super().__init__(Shelf.counter, x, y)
        self.required_capability = required_capability  # Capability required to pick this shelf
        self.in_order: Optional[Order] = None  # Track which order this shelf belongs to
        self.current_sector = current_sector
        self.sector_id = current_sector
        self.home_x = x
        self.home_y = y
        self.home_sector = current_sector
        self.priority = 1.0
        self.pos_before = (x, y)
        self.relay_hop_count=0
        self.requires_picker=False

    def age(self,cur_steps) -> int:
        return cur_steps- self.in_order.order_placed if self.in_order else 0
class StuckCounter:
    def __init__(self, position: Tuple[int, int]):
        self.position = position
        self.count = 0

    def update(self, new_position: Tuple[int, int]):
        if new_position == self.position:
            self.count += 1
        else:
            self.count = 0
            self.position = new_position

    def reset(self, position=None):
        self.count = 0
        if position:
            self.position = position

class Warehouse(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        shelf_columns: int,
        column_height: int,
        shelf_rows: int,
        num_agvs: int,
        num_pickers: int,
        request_queue_size: int,
        max_inactivity_steps: Optional[int],
        max_steps: Optional[int],
        reward_type: RewardType,
        normalised_coordinates: bool = False,
        observation_type: str = "global",
        num_charging_stations: int = 0,
        num_capabilities: int = 1,
        agv_load_capacity: int = 1,
        order_size_range: Tuple[int, int] = (1, 2),
        max_concurrent_orders: int = 5,
        num_sectors:int=1,
        n_shelves:int=196,
        num_goals: Optional[int] = None,
        num_goal_stations: Optional[int] = None,
        initial_empty_storage_fraction: float = 0.10,
        min_empty_storage_per_sector: int = 2,
    ):
        """The robotic warehouse environment

        Creates a grid world where multiple agents (robots)
        are supposed to collect shelfs, bring them to a goal
        and then return them.
        .. note:
            The grid looks like this:

            shelf
            columns
                vv
            ----------
            -XX-XX-XX-        ^
            -XX-XX-XX-  Column Height
            -XX-XX-XX-        v
            ----------
            -XX----XX-   <\
            -XX----XX-   <- Shelf Rows
            -XX----XX-   </
            ----------
            ----GG----

            G: is the goal positions where agents are rewarded if
            they bring the correct shelfs.

            The final grid size will be
            height: (column_height + 1) * shelf_rows + 2
            width: (2 + 1) * shelf_columns + 1

            The bottom-middle column will be removed to allow for
            robot queuing next to the goal locations

        :param shelf_columns: Number of columns in the warehouse
        :type shelf_columns: int
        :param column_height: Column height in the warehouse
        :type column_height: int
        :param shelf_rows: Number of columns in the warehouse
        :type shelf_rows: int
        :param num_agvs: Number of spawned and controlled agv
        :type num_agvs: int
        :param num_pickers: Number of spawned and controlled pickers
        :type num_pickers: int
        :param request_queue_size: How many shelfs are simultaneously requested
        :type request_queue_size: int
        :param max_inactivity: Number of steps without a delivered shelf until environment finishes
        :type max_inactivity: Optional[int]
        :param reward_type: Specifies if agents are rewarded individually or globally
        :type reward_type: RewardType
        :param observation_type: Specifies type of observations
        :type normalised_coordinates: str
        :param normalised_coordinates: Specifies whether absolute coordinates should be normalised
            with respect to total warehouse size
        :type normalised_coordinates: bool
        """
        self.completed_orders: List[Order] = []
        self._req_count_alpha = 0.98  # EWMA decay (higher = more inertia)
        self._req_prob_eps = 1e-6  # smoothing
        self._shelf_req_counts = None  # np.array([num_shelves], float)
        self._shelf_req_probs = None  # np.array([num_shelves], float)
        self.goals: List[Tuple[int, int]] = []
        self.n_shelves=n_shelves
        self.sector_layout=None
        self.initial_empty_storage_fraction = float(np.clip(initial_empty_storage_fraction, 0.0, 0.9))
        self.min_empty_storage_per_sector = max(0, int(min_empty_storage_per_sector))
        self._storage_coords: List[Tuple[int, int]] = []
        self._storage_location_ids: List[int] = []
        self.num_agvs = num_agvs
        self.num_pickers = num_pickers
        self.num_agents = num_agvs + num_pickers
        self.num_charging_stations = num_charging_stations
        self.num_capabilities = num_capabilities
        self.agv_load_capacity = agv_load_capacity
        self.order_size_range = order_size_range
        self.max_concurrent_orders = max_concurrent_orders
        if num_goal_stations is None:
            num_goal_stations = num_goals

        self.requested_num_goals = (
            None if num_goal_stations is None else int(num_goal_stations)
        )
        self._make_layout_from_params(shelf_columns, shelf_rows, column_height)
        if num_pickers > 0:
            self._agent_types = [AgentType.AGV for _ in range(num_agvs)] + [AgentType.PICKER for _ in
                                                                            range(num_pickers)]
        else:
            self._agent_types = [AgentType.AGENT for _ in range(self.num_agents)]

        self._agent_capabilities = self._generate_agent_capabilities()

        self.max_inactivity_steps: Optional[int] = max_inactivity_steps
        self.reward_type = reward_type
        self._cur_inactive_steps = None
        self._cur_steps = 0
        self.max_steps = max_steps
        # Add charging stations to action space
        self.action_size = len(self.action_id_to_coords_map) + 1 + self.num_charging_stations
        self.action_space = spaces.Tuple(tuple(self.num_agents * [spaces.Discrete(self.action_size)]))
        # Updated observation space
        self.observation_space_mapper = self._create_extended_observation_mapper(
            observation_type, normalised_coordinates
        )
        self.observation_space = spaces.Tuple(tuple(self.observation_space_mapper.ma_spaces))
        self.request_queue_size = request_queue_size
        self.request_queue = []
        self.rack_groups = find_sections(
            list([loc for loc in self.action_id_to_coords_map.values() if (loc[1], loc[0]) not in self.goals]))
        self.agents: List[Agent] = []
        self.stuck_counters = []
        self._mslso_pathfinder = None
        self._deliveries_this_step = []
        self.completed_requests = []
        self._pathfinding_stats = {

            'total_calls': 0,
            'avg_computation_time': 0,
            'avg_path_length': 0,
            'collision_rate': 0
        }
        # Initialize entities
        self.charging_stations: List[ChargingStation] = []
        self.orders: List[Order] = []
        # Order management
        self.order_counter = 0
        self.sectors = None  # To be set in reset
        self.goal_sectors = None
        self.agent_sectors = None
        self.sector_centers = None  # For distance calculations
        self.num_sectors = num_sectors  # Adjustable based on warehouse size
        self.points = None  # Save points for sector locs
        self.renderer = None
        self.reward_model = LocalReward(
            self,
            gamma=0.99,  # must match PPO training γ
            mean_tau_per_role={
                "RETRIEVE": 15, "RELAY": 7,
                "DELIVER": 10, "RETURN": 8, "MOVE": 5,
            },
        )
        self.rewards = np.zeros(self.num_agents)

    @property
    def targets_agvs(self):
        return [agent.target for agent in self.agents[:self.num_agvs]]

    @property
    def targets_pickers(self):
        return [agent.target for agent in self.agents[self.num_agvs:]]

    def _generate_agent_capabilities(self) -> List[Set[int]]:
        """Generate capabilities for each agent"""
        capabilities = []
        # AGVs don't need specific capabilities (they carry based on capacity)
        for i in range(self.num_agvs):
            capabilities.append(set())
        # Pickers get random capabilities
        for i in range(self.num_pickers):
            # Each picker gets 1-2 random capabilities
            num_caps = np.random.randint(0, min(3, self.num_capabilities + 1))
            picker_caps = set(np.random.choice(range(self.num_capabilities), size=num_caps, replace=False))
            capabilities.append(picker_caps)

        return capabilities

    def _create_extended_observation_mapper(self, observation_type: str,
                                            normalised_coordinates: bool):
        """Create observation mapper with extended features"""
        from rbtarware.spaces import observation_map
        base_mapper = observation_map[observation_type](
            num_agvs=self.num_agvs,
            num_pickers=self.num_pickers,
            grid_size=self.grid_size,
            shelf_locations=len(self.action_id_to_coords_map) - len(self.goals),
            normalised_coordinates=normalised_coordinates,
            num_charging_stations=self.num_charging_stations,
            num_capabilities=self.num_capabilities,
            max_concurrent_orders=self.max_concurrent_orders,
            agv_load_capacity=self.agv_load_capacity
        )
        return base_mapper

    def _make_layout_from_params(self, shelf_columns: int, shelf_rows: int,
                                 column_height: int) -> None:
        """Create warehouse layout including charging stations"""
        assert shelf_columns % 2 == 1, "Only odd number of shelf columns is supported"
        self._bottom_rows = 2
        self._highway_lanes = 1
        self.column_width = 2
        self.column_height = column_height
        self.grid_size = (
            self._highway_lanes + (self.column_height + self._highway_lanes) * shelf_rows +
            self._bottom_rows + 1,
            self._highway_lanes + (self.column_width + self._highway_lanes) * shelf_columns,
        )
        self.grid = np.zeros((len(CollisionLayers) + 1, *self.grid_size), dtype=np.int32)  # +1 for charging stations

        def get_highway_lanes_indices(axis_size, step):
            return [
                i + j
                for i in range(0, axis_size, step + self._highway_lanes)
                for j in range(self._highway_lanes)
            ]

        highway_ys = get_highway_lanes_indices(self.grid_size[0], self.column_height)
        highway_xs = get_highway_lanes_indices(self.grid_size[1], self.column_width)

        def highway_func(x, y):
            return x in highway_xs or y in highway_ys or y >= self.grid_size[0] - 1 - self._bottom_rows

        candidate_goals = [
            (x, self.grid_size[0] - 1)
            for x in range(self.grid_size[1])
            if x not in highway_xs
        ]

        requested_num_goals = getattr(self, "requested_num_goals", None)

        if requested_num_goals is None:
            selected_goals = candidate_goals
        else:
            if requested_num_goals <= 0:
                raise ValueError(
                    f"num_goal_stations must be positive; got {requested_num_goals}."
                )

            if requested_num_goals > len(candidate_goals):
                raise ValueError(
                    f"Requested {requested_num_goals} goal stations, but layout only has "
                    f"{len(candidate_goals)} feasible bottom-row goal cells."
                )

            # Deterministically spread packing stations across the available goal row.
            step = len(candidate_goals) / requested_num_goals
            indices = [
                min(len(candidate_goals) - 1, int((k + 0.5) * step))
                for k in range(requested_num_goals)
            ]

            # Defensive uniqueness check.
            if len(set(indices)) != requested_num_goals:
                raise RuntimeError(
                    f"Goal selection produced duplicate indices: {indices}. "
                    f"candidate_goals={len(candidate_goals)}, requested={requested_num_goals}"
                )

            selected_goals = [candidate_goals[i] for i in indices]

        self.goals = selected_goals
        self.num_goals = len(self.goals)

        if requested_num_goals is not None and self.num_goals != requested_num_goals:
            raise AssertionError(
                f"Goal creation failed: expected {requested_num_goals}, got {self.num_goals}."
            )

        self.highways = np.zeros(self.grid_size, dtype=np.int32)
        self.action_id_to_coords_map = {i + 1: (x, y) for i, (y, x) in enumerate(self.goals)}
        self.charging_station_action_ids = []
        charging_station_positions = self._select_charging_station_positions()
        for i, pos in enumerate(charging_station_positions):
            action_id = len(self.action_id_to_coords_map) + 1
            self.action_id_to_coords_map[action_id] = pos
            self.charging_station_action_ids.append(action_id)

        item_loc_index = len(self.action_id_to_coords_map) + 1
        for x in range(self.grid_size[1]):
            for y in range(self.grid_size[0]):
                self.highways[y, x] = highway_func(x, y)
                if not highway_func(x, y) and (x, y) not in self.goals and \
                    (y, x) not in charging_station_positions:
                    self.action_id_to_coords_map[item_loc_index] = (y, x)
                    item_loc_index += 1

    def _select_charging_station_positions(self) -> List[Tuple[int, int]]:
        """Select positions for charging stations on highways"""
        positions = []
        highway_positions = [(y, x) for x in range(self.grid_size[1])
                             for y in range(self.grid_size[0])
                             if self._is_highway(x, y) and y < self.grid_size[0] - 2]

        if len(highway_positions) >= self.num_charging_stations:
            indices = np.linspace(0, len(highway_positions) - 1,
                                  self.num_charging_stations, dtype=int)
            positions = [highway_positions[i] for i in indices]

        return positions

    def mean_dist_to_goals(self, sector_id):
        cx, cy = self.sector_centers[sector_id]
        if len(self.goals) == 0:
            return 0.0
        d = 0.0
        for gx, gy in self.goals:
            d += np.linalg.norm(np.array([cx, cy]) - np.array([gx, gy]))
        return d / len(self.goals)

    # --- helper: nearest goal ---
    def nearest_goal_dist(self, sector_id):
        cx, cy = self.sector_centers[sector_id]
        return min(np.linalg.norm(np.array([cx, cy]) - np.array([gx, gy])) for gx, gy in self.goals)

    def _is_highway(self, x: int, y: int) -> bool:
        return self.highways[y, x]

    def _update_request_probabilities(self):
        """Exponential moving average of per-shelf 'requested' indicator.
        Encourages relays/swaps to prefer shelves with low request prob."""
        alpha = self._req_count_alpha
        requested_ids = {s.id for s in self.request_queue}
        indicator = np.zeros(len(self.shelfs), dtype=np.float32)
        for s in self.shelfs:
            indicator[s.id - 1] = 1.0 if s.id in requested_ids else 0.0

        # EWMA count proxy
        self._shelf_req_counts = alpha * self._shelf_req_counts + (1.0 - alpha) * indicator

        # Normalize to probabilities with smoothing
        total = float(np.sum(self._shelf_req_counts)) + self._req_prob_eps * len(self.shelfs)
        if total <= 0:
            self._shelf_req_probs[:] = 1.0 / max(1, len(self.shelfs))
        else:
            self._shelf_req_probs = (self._shelf_req_counts + self._req_prob_eps) / total

    def get_shelf_request_probability(self, shelf_id: int) -> float:
        """Return the current request probability for a given shelf id (1-based)."""
        return float(self._shelf_req_probs[shelf_id - 1])

    def get_request_probability_map(self) -> np.ndarray:
        """Return a grid-aligned map of request probabilities for shelves (non-highway cells).
        Non-shelf cells are 0."""
        prob_map = np.zeros(self.grid_size, dtype=np.float32)
        for shelf in self.shelfs:
            prob_map[shelf.y, shelf.x] = self._shelf_req_probs[shelf.id - 1]
        return prob_map

    def _create_order_from_items(self, items: List[Shelf]) -> Order:
        """Create an order from a list of shelf items"""
        self.order_counter += 1
        order = Order(
            id=self.order_counter,
            items=items,
            goal_locations=[self.goals[i % len(self.goals)] for i in range(len(items))],
            order_placed=self._cur_steps

        )
        for item in items:
            item.in_order = order
        return order

    def _update_orders(self):
        """Update order status and create n new orders with non-repeating shelves"""
        # Check for completed orders
        n = self.max_concurrent_orders
        for order in self.orders:
            if order.items_delivered == len(order.items):
                order.status = OrderStatus.COMPLETED
                order.order_completed = self._cur_steps
                self.completed_orders.append(order)
                self.orders.remove(order)
                print(f"Completed order {order.id}")

        carried_shels = [
            shelf
            for agent in self.agents if agent.carrying_shelves
            for shelf in agent.carrying_shelves
        ]

        new_shelf_candidates = list(set(self.shelfs) - set(self.request_queue) - set(
            carried_shels))  # sort so np.random with seed is repeatable
        new_shelf_candidates.sort(key=lambda x: x.id)
        available_shelves = list(new_shelf_candidates)  # Copy of shelves to track availability
        orders_to_create = min(
            n,  # Number of orders requested
            self.max_concurrent_orders - len(self.orders),  # Space for new orders
            len(available_shelves) // self.order_size_range[0]  # Max orders based on available shelves
        )

        for _ in range(orders_to_create):
            # Stop if no shelves are available
            if not available_shelves:
                break
            order_size = min(
                np.random.randint(*self.order_size_range),
                len(available_shelves)
            )
            order_items = list(
                np.random.choice(available_shelves, size=order_size, replace=False)
            )
            available_shelves = [shelf for shelf in available_shelves if shelf not in order_items]
            new_order = self._create_order_from_items(order_items)
            self.request_queue.extend([item for item in order_items])
            self.orders.append(new_order)
            new_order.status = OrderStatus.IN_PROGRESS

    def _recalc_grid(self) -> None:
        """Recalculate grid with all entities"""
        self.grid.fill(0)

        # Track carried shelf IDs
        carried_shelf_ids = set()
        for agent in self.agents:
            for shelf in agent.carrying_shelves:
                carried_shelf_ids.add(shelf.id)

        # Place shelves
        for shelf in self.shelfs:
            if shelf.id not in carried_shelf_ids:
                self.grid[CollisionLayers.SHELVES, shelf.y, shelf.x] = shelf.id

        # Place agents
        for agent in self.agents:
            layer = CollisionLayers.PICKERS if agent.type == AgentType.PICKER else CollisionLayers.AGVS
            self.grid[layer, agent.y, agent.x] = agent.id
            # Place carried shelves — use the same FILO/top-shelf view as
            # Agent.carrying_shelf so diagnostics/rendering match logic.
            if agent.carrying_shelves:
                self.grid[CollisionLayers.CARRIED_SHELVES, agent.y, agent.x] = agent.carrying_shelf.id
        CHARGING_LAYER = len(CollisionLayers)
        for station in self.charging_stations:
            self.grid[CHARGING_LAYER, station.y, station.x] = station.id

    def _update_battery_levels(self):
        """Update battery levels for all agents"""
        for agent in self.agents:
            if agent.is_charging:
                # Charge battery
                agent.battery = min(_MAX_BATTERY, agent.battery + _CHARGING_RATE)
            else:
                # Consume battery (more if carrying shelves)
                consumption = _BATTERY_CONSUMPTION_RATE * (1 + 0.5 * agent.num_carrying)
                agent.battery = max(0, agent.battery - consumption)

    def _handle_charging_stations(self):
        """Handle agents at charging stations"""
        for station in self.charging_stations:
            station.occupied = False
            station.charging_agent = None

            # Check if any agent is at this station
            for agent in self.agents:
                if (agent.x, agent.y) == (station.x, station.y):
                    station.occupied = True
                    station.charging_agent = agent
                    agent.is_charging = True
                else:
                    agent.is_charging = False

    def find_path(self, start, goal: Tuple[int], agent: Agent, care_for_agents: bool = True) -> \
    List[Tuple[int]]:
        # self._recalc_grid()
        grid = np.zeros(self.grid_size)

        if care_for_agents:
            grid += self.grid[CollisionLayers.AGVS]
            grid += self.grid[CollisionLayers.PICKERS]
        grid[goal[0], goal[1]] = 0

        if agent.type == AgentType.PICKER:
            grid += (1 - self.highways)
            grid[goal[0], goal[1]] -= not self._is_highway(goal[1], goal[0])
            for i in range(self.grid_size[1]):
                grid[self.grid_size[0] - 1, i] = 1

        # Ban Pickers crossing through racks if adjacent target location is chosen and force them thake the long way around.
        start_fix = (0, 0)
        if agent.type == AgentType.PICKER and  ((not self._is_highway(start[1], start[0])) and goal[0] == start[0] and abs(goal[1] - start[1]) == 1):
            if self._is_highway(start[1] - 1, start[0]):
                start_fix = (0, - 1)
            if self._is_highway(start[1] + 1, start[0]):
                start_fix = (0, 1)
            grid[start[0], start[1]] = 1


        grid[start[0] + start_fix[0], start[1] + start_fix[1]] = 0
        grid = [list(map(int, l)) for l in (grid != 0)]
        grid = np.array(grid, dtype=np.float32)
        grid[np.where(grid == 1)] = np.inf
        grid[np.where(grid == 0)] = 1

        astar_path = pyastar2d.astar_path(grid, np.add(start, start_fix), goal,
                                          Heuristic.DEFAULT)  # returns None if cant find path
        # astar_path = astar_path[int(np.where(astar_path == np.add(start, start_fix))[0][0]):]
        if astar_path is not None:
            astar_path = [tuple(x) for x in list(astar_path)]  # convert back to other format
            astar_path = astar_path[1 - int(grid[start[0], start[1]] > 1):]

        if astar_path:
            # print(agent.id, agent.type, [(x, y) for y, x in astar_path])
            return [(x, y) for y, x in astar_path]
        else:
            return []

    def get_carrying_shelf_information(self):
        return [agent.carrying_shelf != None for agent in self.agents[:self.num_agvs]]

    def _non_goal_action_ids(self) -> List[int]:
        """Action ids for non-goal cells, kept in action-map order."""
        return [
            aid for aid, coords in self.action_id_to_coords_map.items()
            if (coords[1], coords[0]) not in self.goals
        ]

    def get_shelf_request_information(self) -> np.ndarray:
        """Return a storage/action-location aligned requested-shelf mask."""
        non_goal_ids = self._non_goal_action_ids()
        request_item_map = np.zeros(len(non_goal_ids), dtype=np.int32)
        requested_shelf_ids = {shelf.id for shelf in self.request_queue}
        for idx, aid in enumerate(non_goal_ids):
            y, x = self.action_id_to_coords_map[aid]
            if self._is_highway(x, y):
                continue
            shelf_id = int(self.grid[CollisionLayers.SHELVES, y, x])
            if shelf_id in requested_shelf_ids:
                request_item_map[idx] = 1
        return request_item_map

    def get_empty_shelf_information(self, sector=None) -> np.ndarray:
        """Return a storage/action-location aligned empty-placement mask."""
        non_goal_ids = self._non_goal_action_ids()
        empty_item_map = np.zeros(len(non_goal_ids), dtype=np.int32)
        for idx, aid in enumerate(non_goal_ids):
            y, x = self.action_id_to_coords_map[aid]
            pos = (x, y)

            if self._is_highway(x, y) or pos in self.goals:
                continue

            if sector is not None and self.get_sector(pos) != sector:
                continue

            shelf_empty = int(self.grid[CollisionLayers.SHELVES, y, x]) == 0
            carried_here = int(self.grid[CollisionLayers.CARRIED_SHELVES, y, x]) != 0
            agv_id = int(self.grid[CollisionLayers.AGVS, y, x])
            occupied_by_idle_loader = False
            if carried_here and agv_id > 0:
                occupied_by_idle_loader = self.agents[agv_id - 1].req_action in [Action.NOOP, Action.TOGGLE_LOAD]

            if shelf_empty and not occupied_by_idle_loader:
                empty_item_map[idx] = 1
        return empty_item_map

    def get_non_empty_shelves_in_sector_not_on_highway(self, sector_id):
        from rbtarware.definitions import CollisionLayers
        locs = []

        for flat in self.get_sector_locations(sector_id):
            x, y = flat_to_coords(flat, self.grid_size)
            shelf_id = self.grid[CollisionLayers.SHELVES, y, x]

            if shelf_id > 0 and self.highways[y, x] == 0:
                locs.append((x, y, shelf_id))

        return locs


    def attribute_macro_actions(self, macro_actions: List[int]) -> Tuple[int, int]:
        agvs_distance_travelled = 0
        pickrs_distance_travelled = 0
        # Logic for Macro Actions
        for agent, macro_action in zip(self.agents, macro_actions):
            # Initialize action for step
            agent.req_action = Action.NOOP
            # Collision avoidance logic
            if agent.fixing_clash > 0:
                agent.fixing_clash -= 1
            if not agent.busy:
                agent.target = 0
                if macro_action != 0:
                    agent.path = self.find_path((agent.y, agent.x), self.action_id_to_coords_map[macro_action], agent, care_for_agents=False)
                    if agent.path:
                        agent.busy = True
                        agent.target = macro_action
                        agent.req_action = get_next_micro_action(agent.x, agent.y, agent.dir, agent.path[0])
                        self.stuck_counters[agent.id - 1].reset((agent.x, agent.y))
            else:
                # Check if agent finished the given path, if not continue the path
                if agent.path == []:
                    if agent.type in [AgentType.AGV, AgentType.AGENT]:
                        agent.req_action = Action.TOGGLE_LOAD
                    if agent.type == AgentType.PICKER:
                        agent.busy = False
                else:
                    agent.req_action = get_next_micro_action(agent.x, agent.y, agent.dir, agent.path[0])
                    agvs_distance_travelled += int(agent.type == AgentType.AGV)
                    pickrs_distance_travelled += int(agent.type == AgentType.PICKER)
                if len(agent.path) == 1:
                    # If agent is at the end of a path and carrying a shelf and the target location is already occupied, restart agent
                    if agent.carrying_shelf and self.grid[CollisionLayers.SHELVES, agent.path[-1][1], agent.path[-1][0]]:
                        agent.req_action = Action.NOOP
                        agent.busy = False
                    # Logic for Pickers to load shelves if AGV is present at location or wait otherwise
                    if agent.type == AgentType.PICKER:
                        if (
                            self.grid[CollisionLayers.AGVS, agent.path[-1][1], agent.path[-1][0]] == 0
                            or self.agents[self.grid[CollisionLayers.AGVS, agent.path[-1][1], agent.path[-1][0]]- 1].req_action != Action.TOGGLE_LOAD
                        ):
                            agent.req_action = Action.NOOP
                        elif (
                            self.grid[CollisionLayers.AGVS, agent.path[-1][1], agent.path[-1][0]] != 0
                            and self.agents[self.grid[CollisionLayers.AGVS, agent.path[-1][1], agent.path[-1][0]] - 1].req_action == Action.TOGGLE_LOAD
                            ):
                            self.stuck_counters[agent.id - 1].reset((agent.x, agent.y))
        return agvs_distance_travelled, pickrs_distance_travelled


    def resolve_move_conflict(self, agent_list):
        commited_agents = set()
        G = nx.DiGraph()
        for agent in agent_list:
            start = agent.x, agent.y
            target = agent.req_location(self.grid_size)
            G.add_edge(start, target)
        wcomps = [G.subgraph(c).copy() for c in nx.weakly_connected_components(G)]
        for comp in wcomps:
            try:
                # if we find a cycle in this component we have to
                # commit all nodes in that cycle, and nothing else
                cycle = nx.algorithms.find_cycle(comp)
                if len(cycle) == 2:
                    # we have a situation like this: [A] <-> [B]
                    # which is physically impossible. so skip
                    continue
                for edge in cycle:
                    start_node = edge[0]
                    agent_id = self.grid[CollisionLayers.AGVS, start_node[1], start_node[0]]
                    # action = self.agents[agent_id - 1].req_action
                    # print(f"{agent_id}: C {cycle} {action}")
                    if agent_id > 0:
                        commited_agents.add(agent_id)
                        continue
                    picker_id = self.grid[CollisionLayers.PICKERS, start_node[1], start_node[0]]
                    if picker_id > 0:
                        commited_agents.add(picker_id)
                        continue
            except nx.NetworkXNoCycle:
                longest_path = nx.algorithms.dag_longest_path(comp)
                for x, y in longest_path:
                    agent_id = self.grid[CollisionLayers.AGVS, y, x]
                    if agent_id:
                        commited_agents.add(agent_id)
                        continue
                    picker_id = self.grid[CollisionLayers.PICKERS, y, x]
                    if picker_id:
                        commited_agents.add(picker_id)
        clashes = 0
        for agent in agent_list:
            for other in agent_list:
                if agent.id != other.id:
                    agent_new_x, agent_new_y = agent.req_location(self.grid_size)
                    other_new_x, other_new_y = other.req_location(self.grid_size)
                    # Clash fixing logic
                    if agent.path and ((agent_new_x, agent_new_y) in [(other.x, other.y), (other_new_x, other_new_y)]):
                        # If we are in a rack and one of the agents is a picker we ignore clashses, assumed behaviour is Picker is loading
                        if not self._is_highway(agent_new_x, agent_new_y) and (agent.type == AgentType.PICKER or other.type == AgentType.PICKER) and agent.type != other.type:
                            # Allow Pickers to step over AGVs (if no other Picker at that shelf location) or AGVs to step over Pickers (if no other AGV at that shelf location)
                            if ((agent.type == AgentType.PICKER and self.grid[CollisionLayers.PICKERS, agent_new_y, agent_new_x] in [0, agent.id])
                                or (agent.type == AgentType.AGV and self.grid[CollisionLayers.AGVS, agent_new_y, agent_new_x] in [0, agent.id])):
                                commited_agents.add(agent.id)
                                continue
                        # If the agent's next action bumps it into another agent
                        if (agent_new_x, agent_new_y) == (other.x, other.y):
                            agent.req_action = Action.NOOP # Stop the action
                            # Check if the clash is not solved naturaly by the other agent moving away
                            if (other_new_x, other_new_y) in [(agent.x, agent.y), (agent_new_x, agent_new_y)] and not other.req_action in (Action.LEFT, Action.RIGHT):
                                if other.fixing_clash == 0:# If the others are not already fixing the clash
                                    clashes+=1
                                    agent.fixing_clash = _FIXING_CLASH_TIME # Agent start time for clash fixing
                                    new_path = self.find_path((agent.y, agent.x), (agent.path[-1][1] ,agent.path[-1][0]), agent)
                                    if new_path != []: # If the agent can find an alternative path, assign it if not let the other solve the clash
                                        agent.path = new_path
                                    else:
                                        agent.fixing_clash = 0
                        elif (agent_new_x, agent_new_y) == (other_new_x, other_new_y) and (agent_new_x, agent_new_y) != (agent.x, agent.y):
                            # If the agent's next action bumps it into another agent position after they take actions simultaneously
                            if agent.fixing_clash == 0 and other.fixing_clash == 0:
                                agent.req_action = Action.NOOP # If the agent's actions leads them in the position of another STOP
                                agent.fixing_clash = _FIXING_CLASH_TIME  # Agent wait one step while the other moves into place

        commited_agents = set([self.agents[id_ - 1] for id_ in commited_agents])
        failed_agents = set(agent_list) - commited_agents
        for agent in failed_agents:
            agent.req_action = Action.NOOP
        return clashes
    def resolve_stuck_agents(self) -> int:
        overall_stucks = 0
        # PATCH 3: Fix boolean tautology in stuck detection
        moving_agents = [
            agent for agent in self.agents
            if agent.busy
               and agent.req_action not in (Action.LEFT, Action.RIGHT)
               and (agent.req_action not in (Action.TOGGLE_LOAD, Action.SWAP_SHELF)
                    or (agent.x, agent.y) in self.goals)
        ]

        for agent in moving_agents:
            agent_stuck_count = self.stuck_counters[agent.id - 1]
            agent_stuck_count.update((agent.x, agent.y))
            if _STUCK_THRESHOLD < agent_stuck_count.count < _STUCK_THRESHOLD + self.column_height + 2:  # Time to get out of aisle
                agent.req_action = Action.NOOP
                if agent.path:
                    new_path = self.find_path((agent.y, agent.x), (agent.path[-1][1], agent.path[-1][0]), agent,care_for_agents=True)
                    # Picker should wait for AGV to arrive at destination regardless of stuck count
                    if new_path:
                        agent.path = new_path
                        if len(agent.path) == 1:
                            continue
                        agent_stuck_count.reset((agent.x, agent.y))
                        continue
                else:
                    overall_stucks += 1
                    agent.busy = False
                    agent.action_completed = False
                    agent.failed_macro_action = True
                    agent.path = []
                    agent.current_path = []
                    agent_stuck_count.reset()
            if agent_stuck_count.count > _STUCK_THRESHOLD + self.column_height + 2:  # Time to get out of aisle
                overall_stucks += 1
                agent_stuck_count.reset((agent.x, agent.y))
                agent.req_action = Action.NOOP
                agent.busy = False
                agent.action_completed = False
                agent.failed_macro_action = True
                agent.path = []
                agent.current_path = []
        return overall_stucks

    def _execute_forward(self, agent: Agent) -> None:
        nx, ny = agent.req_location(self.grid_size)
        # Prevent zero-motion step (same cell)
        if (nx, ny) == (agent.x, agent.y):
            # Simply skip or mark as completed
            if agent.path:
                agent.path = agent.path[1:]
        else:
            # Normal forward move
            agent.x, agent.y = nx, ny
            # Track path history
            if agent.path and agent.path[0] not in agent.current_path:
                agent.current_path.append(agent.path[0])
            if len(agent.current_path) > 10:  # optional history limit
                agent.current_path.pop(0)
            # Advance along path
            if agent.path:
                agent.path = agent.path[1:]

        for shelf in agent.carrying_shelves:
            shelf.x, shelf.y = agent.x, agent.y
            if hasattr(self, "get_sector") and self.sector_centers is not None:
                sid = int(self.get_sector((shelf.x, shelf.y)))
                shelf.current_sector = sid
                shelf.sector_id = sid

    def _execute_rotation(self, agent: Agent) -> None:
        agent.dir = agent.req_direction()

    def _execute_unload(self, agent: Agent, rewards):
        if agent.mission_type in [MissionType.RETURNING, MissionType.RELAYING]:
            if not agent.carrying_shelf:
                agent.busy = False
                agent.action_completed = True
                return rewards

            if self._is_highway(agent.x, agent.y):
                agent.action_completed = False
                return rewards

            picker_id = self.grid[CollisionLayers.PICKERS, agent.y, agent.x]
            # AGVs/AGENTs can put down or swap shelves by themselves.  Pickers
            # are only required for shelves explicitly marked as requiring picker
            # support during pickup/servicing, not for relay/return placement.
            can_unload = agent.type in (AgentType.AGENT, AgentType.AGV)
            if not can_unload:
                # Wait for picker or skip this step
                agent.req_action = Action.NOOP
                agent.action_completed = False
                if self.reward_type == RewardType.GLOBAL:
                    rewards -= 0.001
                elif self.reward_type == RewardType.INDIVIDUAL:
                    rewards[agent.id - 1] -= 0.001
                return rewards

            # Only unload if position is empty
            existing_shelf_id = self.grid[CollisionLayers.SHELVES, agent.y, agent.x]
            if existing_shelf_id == 0:
                # Drop one shelf from carried stack
                shelf_to_place = agent.last_unrequested_shelf
                if agent.mission_type in [MissionType.RELAYING]:
                    shelf_to_place = agent.last_requested_shelf

                if shelf_to_place is None:
                    print(f"No shelf to place {agent.id}")
                    shelf_to_place = agent.last_requested_shelf

                self.grid[CollisionLayers.SHELVES, agent.y, agent.x] = shelf_to_place.id
                shelf_to_place.x, shelf_to_place.y = agent.x, agent.y
                if hasattr(self, "get_sector") and self.sector_centers is not None:
                    sid = int(self.get_sector((shelf_to_place.x, shelf_to_place.y)))
                    shelf_to_place.current_sector = sid
                    shelf_to_place.sector_id = sid
                agent.carrying_shelves.remove(shelf_to_place)
                if agent.mission_type == MissionType.RETURNING and shelf_to_place in agent.delivered_shelves:
                    # delivered_shelves is trip-local state.  Clear returned shelves
                    # so the same shelf can be requested and delivered again later.
                    agent.delivered_shelves.remove(shelf_to_place)
                # Update carried shelf grid
                if not agent.carrying_shelves:
                    self.grid[CollisionLayers.CARRIED_SHELVES, agent.y, agent.x] = 0
                else:
                    self.grid[CollisionLayers.CARRIED_SHELVES, agent.y, agent.x] = \
                        agent.carrying_shelf.id
                agent.busy = False
                agent.has_delivered = True
                agent.action_completed = True
                agent.failed_macro_action = False

                # Apply unloading reward
                if agent.mission_type == MissionType.RELAYING:
                    r_task = self.reward_model.on_relay(
                        agent,
                        shelf_to_place,
                        pos_before=shelf_to_place.pos_before,
                    )
                    r_psi = self.reward_model.end_epoch(agent, self._cur_steps)
                    # Terminal coordination: relay proximity broadcast
                    r_tc = self.reward_model.terminal_coord(is_relay=True, relay_agent=agent)
                    if self.reward_type == RewardType.GLOBAL:
                        rewards += r_task + r_psi + r_tc
                    elif self.reward_type == RewardType.INDIVIDUAL:
                        rewards[agent.id - 1] += r_task + r_psi  # agent's own credit
                        rewards += r_tc / max(self.num_agvs, 1)  # coord broadcast
                else:  # RETURNING
                    r_task = self.reward_model.on_return(agent, shelf_to_place)
                    r_psi = self.reward_model.end_epoch(agent, self._cur_steps)

                    if self.reward_type == RewardType.GLOBAL:
                        rewards += r_task + r_psi
                    elif self.reward_type == RewardType.INDIVIDUAL:
                        rewards[agent.id - 1] += r_task + r_psi

            else:
                # Strict no-swap semantics: an occupied placement target is an
                # invalid return/relay target.  Never make the cell empty by
                # deleting/moving the existing shelf, and never swap implicitly.
                # The controller will clear/reassign the failed mission once the
                # occupied target is observed.
                agent.req_action = Action.NOOP
                agent.busy = False
                agent.action_completed = False
                agent.failed_macro_action = True
                agent.path = []
                agent.current_path = []
                if self.reward_type == RewardType.GLOBAL:
                    rewards -= 0.001
                elif self.reward_type == RewardType.INDIVIDUAL:
                    rewards[agent.id - 1] -= 0.001
            return rewards

        return rewards

    def _execute_load(self, agent: Agent, rewards: np.ndarray) -> np.ndarray:
        """Execute load action with capability checking and multi-shelf support"""
        shelf_id = self.grid[CollisionLayers.SHELVES, agent.y, agent.x]
        picker_id = self.grid[CollisionLayers.PICKERS, agent.y, agent.x]

        if shelf_id:
            shelf = self.shelfs[shelf_id - 1]
            requires_picker = bool(getattr(shelf, "requires_picker", False))
            can_pick = False
            if agent.type == AgentType.AGV:
                if requires_picker:
                    if picker_id > 0:
                        picker = self.agents[picker_id - 1]
                        can_pick = agent.can_carry_more and picker.can_pick_shelf(shelf)
                else:
                    can_pick = agent.can_carry_more and agent.can_pick_shelf(shelf)
            elif agent.type == AgentType.AGENT:
                can_pick = agent.can_carry_more and agent.can_pick_shelf(shelf)
            elif agent.type == AgentType.PICKER:
                can_pick = agent.can_carry_more and agent.can_pick_shelf(shelf)

            if shelf_id and not can_pick:
                agent.req_action = Action.NOOP
                agent.busy = False
                agent.action_completed = False
                agent.failed_macro_action = True
                agent.path = []
                agent.current_path = []
                return rewards
            if can_pick:
                # Load the shelf.  Strict no-swap semantics: loading is only
                # valid when the agent has free physical capacity.
                if agent.full_capacity:
                    agent.busy = False
                    agent.action_completed = False
                    return rewards

                agent.carrying_shelves.append(shelf)
                self.grid[CollisionLayers.SHELVES, agent.y, agent.x] = 0
                shelf.pos_before = (shelf.x, shelf.y)
                shelf.x, shelf.y = agent.x, agent.y

                # Update carried shelves grid
                if len(agent.carrying_shelves) > 0:
                    self.grid[CollisionLayers.CARRIED_SHELVES, agent.y, agent.x] = agent.carrying_shelves[-1].id

                agent.busy = False
                agent.action_completed = True
                agent.failed_macro_action = False
                # Track order assignment
                if shelf.in_order:
                    agent.assigned_order = shelf.in_order
                    shelf.in_order.items_picked += 1
                # Reward
                r_task = self.reward_model.on_pick(agent, shelf)  # α/|o|  [v5]
                r_psi = self.reward_model.end_epoch(agent, self._cur_steps)

                if self.reward_type == RewardType.GLOBAL:
                    rewards += r_task + r_psi
                elif self.reward_type == RewardType.INDIVIDUAL:
                    rewards[agent.id - 1] += r_task + r_psi
        else:
            agent.req_action = Action.NOOP
            agent.busy = False
            agent.action_completed = False
            agent.failed_macro_action = True
            agent.path = []
            agent.current_path = []

        return rewards

    def _agv_can_execute_pickup(env, agent, shelf):
        if not agent.can_carry_more:
            return False
        if not getattr(shelf, "requires_picker", False):
            return True
        picker_id = int(env.grid[CollisionLayers.PICKERS, shelf.y, shelf.x])
        if picker_id <= 0:
            return False
        picker = env.agents[picker_id - 1]
        return picker.can_pick_shelf(shelf)

    def _execute_swap(self, agent: Agent, rewards: np.ndarray) -> np.ndarray:
        existing_shelf_id = self.grid[CollisionLayers.SHELVES, agent.y, agent.x]
        picker_id = self.grid[CollisionLayers.PICKERS, agent.y, agent.x]
        if existing_shelf_id == 0 or not agent.carrying_shelves:
            agent.action_completed = False
            agent.busy = False
            return rewards

        can_swap = (agent.type in [AgentType.AGENT, AgentType.AGV]) or (
            agent.type == AgentType.AGV and picker_id > 0
        )
        if not can_swap:
            agent.req_action = Action.NOOP
            agent.action_completed = False
            return rewards

        existing_shelf = self.shelfs[existing_shelf_id - 1]

        # --- 2. Prevent swap with shelf carried by another agent ---
        for other in self.agents:
            if other.id != agent.id and existing_shelf in other.carrying_shelves:
                # Target became invalid.  End the macro-action as a failed
                # terminal action rather than keeping the agent busy forever.
                agent.req_action = Action.NOOP
                agent.action_completed = False
                agent.busy = False
                return rewards

        # --- 3. Pop carried shelf (FILO: last carried shelf is swapped first) ---
        carried_shelf = agent.last_unrequested_shelf  # FILO
        carried_shelf_index = -1  # FILO
        if agent.mission_type == MissionType.RELAYING:
            carried_shelf = agent.last_requested_shelf

        if carried_shelf in agent.carrying_shelves:
            carried_shelf_index = agent.carrying_shelves.index(carried_shelf)
            agent.carrying_shelves.remove(carried_shelf)

        if carried_shelf is None:
            agent.req_action = Action.NOOP
            agent.action_completed = False
            agent.busy = False
            return rewards

        self.grid[CollisionLayers.SHELVES, agent.y, agent.x] = carried_shelf.id
        carried_shelf.x, carried_shelf.y = agent.x, agent.y

        agent.carrying_shelves.insert(carried_shelf_index, existing_shelf)  # insert back the shelf to carry
        existing_shelf.pos_before = (existing_shelf.x, existing_shelf.y)
        existing_shelf.x, existing_shelf.y = agent.x, agent.y

        # Update carried shelf visualization
        self.grid[CollisionLayers.CARRIED_SHELVES, agent.y, agent.x] = existing_shelf.id

        # --- 7. Reward shaping: prefer low-prob swaps ---
        if hasattr(self, "_shelf_req_probs"):
            p_existing = self.get_shelf_request_probability(existing_shelf.id)
        else:
            p_existing = 0.0
        shaped = 0.3 * (1.0 - p_existing)

        if self.reward_type == RewardType.GLOBAL:
            rewards += shaped
        elif self.reward_type == RewardType.INDIVIDUAL:
            rewards[agent.id - 1] += shaped

        agent.busy = False
        agent.action_completed = True
        return rewards

    def is_non_pick_mission_target_valid(self, mission):
        if mission.task_location_id not in self.action_id_to_coords_map:
            return False
        y, x = self.action_id_to_coords_map[mission.task_location_id]
        if (x, y) in self.goals or self._is_highway(x, y):
            return False
        return int(self.grid[CollisionLayers.SHELVES, y, x]) == 0

    def find_goal_for_shelf(self, agent, shelf):
        """Find appropriate goal for a shelf"""
        if hasattr(shelf, 'in_order') and shelf.in_order:
            order = shelf.in_order
            if shelf in order.items:
                item_idx = order.items.index(shelf)
                return order.goal_locations[item_idx]

        if agent:
            # Default to nearest goal
            goal_dists = [(g, np.linalg.norm(np.array([agent.x, agent.y]) - np.array(g)))
                          for g in self.goals]
            return min(goal_dists, key=lambda x: x[1])[0]
        return None

    def execute_micro_actions(self, rewards) -> np.ndarray:
        for agent in self.agents:
            if agent.req_action == Action.FORWARD:
                self._execute_forward(agent)
            elif agent.req_action in [Action.LEFT, Action.RIGHT]:
                self._execute_rotation(agent)
            elif agent.req_action == Action.TOGGLE_LOAD and agent.mission_type:
                if agent.mission_type == MissionType.PICKING and agent.can_carry_more:
                    rewards = self._execute_load(agent, rewards)
                    # agent.mission_type in [MissionType.RETURNING, agent.mission_type == MissionType.RELAYING]
                else:
                    rewards = self._execute_unload(agent, rewards)
        return rewards

    def process_shelf_deliveries(self, rewards):
        """Apply delivery accounting for AGVs at goal cells.

        A delivery macro-action should terminate as soon as it produces a
        delivery for the selected goal.  In multi-load runs an AGV can still
        carry other requested shelves after this event; those shelves require a
        fresh DELIVER mission to their own assigned goals.  If a DELIVERING AGV
        reaches a goal where no carried shelf can be served, terminate the
        macro-action as failed so the controller can clear/replan it instead of
        looping across goal stations with an empty path.
        """

        # --- CASE 1: DELIVERING to goal locations ---
        for agent in self.agents:
            if agent.type != AgentType.AGV:
                continue
            if (agent.x, agent.y) not in self.goals or agent.mission_type != MissionType.DELIVERING:
                continue

            if not agent.carrying_shelves:
                agent.busy = False
                agent.action_completed = True
                agent.failed_macro_action = False
                continue

            # Identify carried shelves that can be served at this exact goal.
            shelves_to_deliver = []
            for shelf in agent.undelivered_shelves():
                should_deliver_here = False
                order = getattr(shelf, "in_order", None)
                if order is not None:
                    if shelf in getattr(order, "items", []):
                        item_idx = order.items.index(shelf)
                        assigned_goal = order.goal_locations[item_idx]
                        should_deliver_here = (
                            not getattr(self, "enforce_assigned_goal", False)
                            or (agent.x, agent.y) == assigned_goal
                        )
                    else:
                        # Shelf has an order object but is not listed in it;
                        # keep legacy permissive behavior.
                        should_deliver_here = True
                else:
                    # Shelf not linked to an order; keep legacy permissive behavior.
                    should_deliver_here = True

                if should_deliver_here:
                    shelves_to_deliver.append(shelf)

            if not shelves_to_deliver:
                # Wrong-goal/no-op delivery attempt.  End the macro-action as
                # failed rather than letting attribute_macro_actions keep issuing
                # TOGGLE_LOAD forever with an empty path.
                agent.busy = False
                agent.action_completed = False
                agent.failed_macro_action = True
                agent.path = []
                agent.current_path = []
                if self.reward_type == RewardType.GLOBAL:
                    rewards -= 0.001
                elif self.reward_type == RewardType.INDIVIDUAL:
                    rewards[agent.id - 1] -= 0.001
                continue

            deliveries_now = sum(1 for s in shelves_to_deliver if s not in agent.delivered_shelves)
            r_tc = self.reward_model.terminal_coord(deliveries=deliveries_now)
            if self.reward_type == RewardType.GLOBAL:
                rewards += r_tc
            elif self.reward_type == RewardType.INDIVIDUAL:
                rewards += r_tc / max(self.num_agvs, 1)

            delivered_count = 0
            for shelf in shelves_to_deliver:
                if shelf in agent.delivered_shelves:
                    continue

                trip_so_far = list(agent.delivered_shelves) + [shelf]
                order = getattr(shelf, "in_order", None)
                age_steps = max(0, self._cur_steps - order.order_placed) if order else 0
                r_task = self.reward_model.on_deliver(
                    agent, shelf, trip_so_far, order_age_steps=age_steps
                )
                r_psi = self.reward_model.end_epoch(agent, self._cur_steps)

                if self.reward_type == RewardType.GLOBAL:
                    rewards += r_task + r_psi
                elif self.reward_type == RewardType.INDIVIDUAL:
                    rewards[agent.id - 1] += r_task + r_psi

                agent.delivered_shelves.append(shelf)
                delivered_count += 1

                if order is not None:
                    order.items_delivered += 1
                    order.order_excute_history.append((agent.id, shelf.id))
                    if order.items_delivered == len(order.items) and order in self.orders:
                        order.status = OrderStatus.COMPLETED
                        order.order_completed = self._cur_steps
                        self.completed_orders.append(order)
                        self.orders.remove(order)

                if shelf in self.request_queue:
                    self.request_queue.remove(shelf)

                self._deliveries_this_step.append((
                    agent.id,
                    shelf.id,
                    order.id if order is not None else None,
                ))

            if not agent.undelivered_shelves():
                self.grid[CollisionLayers.CARRIED_SHELVES, agent.y, agent.x] = 0
            else:
                self.grid[CollisionLayers.CARRIED_SHELVES, agent.y, agent.x] = agent.carrying_shelf.id

            # Critical: one successful goal service completes this macro-action.
            # Remaining carried shelves are handled by the next controller phase.
            if delivered_count > 0:
                agent.busy = False
                agent.action_completed = True
                agent.has_delivered = True
                agent.failed_macro_action = False
                agent.path = []
                agent.current_path = []

            self.reward_model.invalidate_W_cache()

        """Lightweight: consume per-step delivery log to update inactivity & stats."""
        shelf_deliveries = len(self._deliveries_this_step)

        if shelf_deliveries:
            self._cur_inactive_steps = 0
        else:
            self._cur_inactive_steps += 1

        self.completed_requests.extend(self._deliveries_this_step)
        self._deliveries_this_step.clear()

        newly_completed = [o for o in self.completed_orders if not getattr(o, "paid_bonus", False)]

        for order in newly_completed:
            if self.reward_type == RewardType.GLOBAL:
                rewards += 5.0
            elif self.reward_type == RewardType.INDIVIDUAL:
                from collections import Counter
                contrib_counts = Counter(aid for (aid, _) in order.order_excute_history)
                if not contrib_counts:
                    continue
                total_contribs = sum(contrib_counts.values())
                if total_contribs == 0:
                    continue
                for aid, count in contrib_counts.items():
                    if 1 <= aid <= len(rewards):
                        rewards[aid - 1] += 5.0 * (count / total_contribs)

            order.paid_bonus = True

        return rewards, shelf_deliveries

    def _layout_sector_id_for_xy(self, x: int, y: int) -> int:
        """Deterministic geometric sector id used before _create_sectors()."""
        num_desired = max(1, int(self.num_sectors))
        n_cols = int(np.ceil(np.sqrt(num_desired)))
        n_rows = int(np.ceil(num_desired / n_cols))
        n_cols = max(1, n_cols)
        n_rows = max(1, n_rows)
        col = min(n_cols - 1, int(x * n_cols / max(1, self.grid_size[1])))
        row = min(n_rows - 1, int(y * n_rows / max(1, self.grid_size[0])))
        sid = col * n_rows + row
        return min(sid, num_desired - 1)

    def _allocate_initial_storage_by_sector(self, candidates: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Choose initially occupied shelf cells while reserving empty cells per sector."""
        if not candidates:
            return []

        by_sector: Dict[int, List[Tuple[int, int]]] = {}
        for x, y in candidates:
            by_sector.setdefault(self._layout_sector_id_for_xy(x, y), []).append((x, y))

        frac = float(np.clip(getattr(self, "initial_empty_storage_fraction", 0.0), 0.0, 0.9))
        min_empty = max(0, int(getattr(self, "min_empty_storage_per_sector", 0)))
        target_n = getattr(self, "n_shelves", None)
        base_slots = len(candidates) if target_n is None else min(int(target_n), len(candidates))
        desired_occupied = int(np.floor(base_slots * (1.0 - frac)))

        max_by_sector: Dict[int, int] = {}
        for sid, coords in by_sector.items():
            if len(coords) == 0:
                max_by_sector[sid] = 0
                continue
            reserve = int(np.ceil(len(coords) * frac))
            if len(coords) > min_empty:
                reserve = max(reserve, min_empty)
            reserve = min(reserve, len(coords))
            max_by_sector[sid] = max(0, len(coords) - reserve)

        max_total = sum(max_by_sector.values())
        desired_occupied = min(desired_occupied, max_total)
        if desired_occupied <= 0:
            return []

        counts = {sid: 0 for sid in by_sector}
        if max_total > 0:
            raw = {sid: desired_occupied * (cap / max_total) for sid, cap in max_by_sector.items()}
            counts = {sid: min(max_by_sector[sid], int(np.floor(v))) for sid, v in raw.items()}
            remaining = desired_occupied - sum(counts.values())
            order = sorted(
                max_by_sector,
                key=lambda sid: (raw.get(sid, 0.0) - np.floor(raw.get(sid, 0.0))),
                reverse=True,
            )
            while remaining > 0:
                progressed = False
                for sid in order:
                    if remaining <= 0:
                        break
                    if counts[sid] < max_by_sector[sid]:
                        counts[sid] += 1
                        remaining -= 1
                        progressed = True
                if not progressed:
                    break

        shelf_coords: List[Tuple[int, int]] = []
        for sid, coords in by_sector.items():
            coords = list(coords)
            if coords:
                perm = np.random.permutation(len(coords))
                coords = [coords[i] for i in perm]
            shelf_coords.extend(coords[:counts.get(sid, 0)])
        return shelf_coords

    def _sync_shelf_sectors(self, initialise_home: bool = False) -> None:
        """Synchronise shelf current/home sector metadata with the sector map."""
        if self.sector_centers is None:
            return
        for shelf in self.shelfs:
            current_sid = int(self.get_sector((shelf.x, shelf.y)))
            shelf.current_sector = current_sid
            shelf.sector_id = current_sid
            if initialise_home or not hasattr(shelf, "home_sector"):
                shelf.home_x = getattr(shelf, "home_x", shelf.x)
                shelf.home_y = getattr(shelf, "home_y", shelf.y)
                shelf.home_sector = int(self.get_sector((shelf.home_x, shelf.home_y)))

    def get_empty_storage_counts_per_sector(self) -> Dict[int, int]:
        """Diagnostic helper: count currently empty storage cells per sector."""
        counts = {sid: 0 for sid in range(int(self.num_sectors))}
        if self.sector_centers is None:
            return counts
        for x, y in getattr(self, "_storage_coords", []):
            if self._is_highway(x, y) or (x, y) in self.goals:
                continue
            if int(self.grid[CollisionLayers.SHELVES, y, x]) != 0:
                continue
            sid = int(self.get_sector((x, y)))
            counts[sid] = counts.get(sid, 0) + 1
        return counts

    def get_occupied_storage_counts_per_sector(self) -> Dict[int, int]:
        """Diagnostic helper: count occupied storage cells per sector."""
        counts = {sid: 0 for sid in range(int(self.num_sectors))}
        if self.sector_centers is None:
            return counts
        for shelf in self.shelfs:
            sid = int(self.get_sector((shelf.x, shelf.y)))
            counts[sid] = counts.get(sid, 0) + 1
        return counts

    def reset(self, seed=None, options=None) -> Tuple:
        """Reset the environment"""
        # Reset counters
        Shelf.counter = 0
        Agent.counter = 0
        self.request_queue = []
        self.completed_orders: List[Order] = []
        ChargingStation.counter = 0
        self._cur_inactive_steps = 0
        self._cur_steps = 0
        self.order_counter = 0
        self.charging_stations: List[ChargingStation] = []
        self.orders: List[Order] = []
        # Order management
        self.sectors = None  # To be set in reset
        self.goal_sectors = None
        self.agent_sectors = None
        self.sector_centers = None  # For distance calculations
        # self.num_sectors = 4  # Adjustable based on warehouse size
        self.points = None  # Save points for sector locs
        self.completed_requests.clear()
        self._deliveries_this_step.clear()
        self.completed_orders.clear()
        # Set seed
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        candidates = [
            (x, y)
            for y in range(self.grid_size[0])
            for x in range(self.grid_size[1])
            if not self._is_highway(x, y) and (x, y) not in self.goals
        ]
        self._storage_coords = list(candidates)
        self._storage_location_ids = [
            aid for aid, coords in self.action_id_to_coords_map.items()
            if (coords[1], coords[0]) not in self.goals and not self._is_highway(coords[1], coords[0])
        ]

        # Strict no-swap semantics require real empty storage cells.  Therefore
        # surplus/non-selected cells remain valid empty storage locations instead
        # of being converted to highways.  Occupied cells are selected with a
        # per-sector reserve so every sector starts with placement capacity.
        shelf_coords = self._allocate_initial_storage_by_sector(candidates)

        self.shelfs = []
        for x, y in shelf_coords:
            capability = np.random.randint(0, self.num_capabilities)
            self.shelfs.append(Shelf(x, y, capability, current_sector=self._layout_sector_id_for_xy(x, y)))

        self._shelf_req_counts = np.zeros(len(self.shelfs), dtype=np.float32)
        self._shelf_req_probs = np.ones(len(self.shelfs), dtype=np.float32) / max(1, len(self.shelfs))

        # Create charging stations
        self.charging_stations = []
        for pos in self._select_charging_station_positions():
            self.charging_stations.append(ChargingStation(pos[1], pos[0]))

        # Get highway locations
        self._highway_locs = np.array([
            (y, x) for y, x in zip(
                np.indices(self.grid_size)[0].reshape(-1),
                np.indices(self.grid_size)[1].reshape(-1),
            ) if self._is_highway(x, y)
        ])

        # Spawn agents
        agent_loc_ids = np.random.choice(
            np.arange(len(self._highway_locs)),
            size=self.num_agents,
            replace=False,
        )
        agent_locs = [
            self._highway_locs[agent_loc_ids, 0],
            self._highway_locs[agent_loc_ids, 1]
        ]
        agent_dirs = np.random.choice([d for d in Direction], size=self.num_agents)

        # Create agents with capabilities and load capacity
        self.agents = []
        for i, (y, x, dir_, agent_type) in enumerate(zip(*agent_locs, agent_dirs, self._agent_types)):
            capabilities = self._agent_capabilities[i]
            load_capacity = self.agv_load_capacity if agent_type == AgentType.AGV else 0
            agent = Agent(x, y, dir_, agent_type, capabilities, load_capacity)
            # agent.bio_arbiter = bioLocalArbiter(self)
            agent.request_queue = self.request_queue
            self.agents.append(agent)

        self.stuck_counters = [StuckCounter((agent.x, agent.y)) for agent in self.agents]

        # Initialize request queue and orders.  Scenario runners set
        # skip_initial_order_generation=True so reset() does not contaminate
        # the scheduled/hotzone order stream with random default orders.
        if not getattr(self, "skip_initial_order_generation", False):
            self._update_orders()
        self._update_request_probabilities()
        self._create_sectors()
        self._sync_shelf_sectors(initialise_home=True)
        self.agent_sectors = self._assign_agents_to_sectors()

        self._recalc_grid()
        # Extract environment info for observations
        self.observation_space_mapper.extract_environment_info(self)

        # Initialize congestion tracker for the episode
        self.init_congestion_tracker()
        self.rewards = np.zeros(self.num_agents)
        return tuple([self.observation_space_mapper.observation(agent) for agent in self.agents])

    def get_reachable_path_to_goal(self, start_sid):
        from collections import deque

        visited = set()
        queue = deque([(0, start_sid)])
        reachable = []

        while queue:
            level, sid = queue.popleft()
            if sid in visited:
                continue
            visited.add(sid)
            reachable.append((level, sid))

            # Stop if this is a goal sector
            if sid in self.goal_sectors:
                continue

            for n_sid in self._neighbor_map.get(sid, []):
                if n_sid not in visited:
                    queue.append((level + 1, n_sid))

        # print(f"Reachable path: {reachable}")
        return reachable

    def _create_sectors(self):
        storage_points = list(getattr(self, "_storage_coords", []))
        if not storage_points:
            storage_points = [(s.x, s.y) for s in self.shelfs]

        self.points = np.array(
            storage_points + [(g[0], g[1]) for g in self.goals]
        )

        grid_w = self.grid_size[1]
        grid_h = self.grid_size[0]

        num_desired = max(1, int(self.num_sectors))
        print(f"The number of sectors is {num_desired}.")

        # Expected format: (number_of_rows, number_of_columns)
        sector_layout = getattr(self, "sector_layout", None)

        if sector_layout is None:
            # Automatic layout, biased toward more columns than rows.
            n_cols = int(np.ceil(np.sqrt(num_desired)))
            n_rows = int(np.ceil(num_desired / n_cols))
        else:
            if (
                not isinstance(sector_layout, (tuple, list))
                or len(sector_layout) != 2
            ):
                raise ValueError(
                    "sector_layout must be None or a (rows, columns) tuple, "
                    "for example (2, 3) or (3, 2)."
                )

            n_rows = int(sector_layout[0])
            n_cols = int(sector_layout[1])

            if n_rows < 1 or n_cols < 1:
                raise ValueError(
                    "sector_layout rows and columns must both be at least 1."
                )

            if n_rows * n_cols != num_desired:
                raise ValueError(
                    f"sector_layout {sector_layout} creates "
                    f"{n_rows * n_cols} sectors, but num_sectors is "
                    f"{num_desired}."
                )

        n_rows = max(1, n_rows)
        n_cols = max(1, n_cols)

        x_bins = np.linspace(
            0,
            grid_w,
            n_cols + 1,
            dtype=int,
        )
        y_bins = np.linspace(
            0,
            grid_h,
            n_rows + 1,
            dtype=int,
        )

        # Sector centers are the midpoints of each grid region.
        sector_centers = []

        for col in range(n_cols):
            for row in range(n_rows):
                cx = (x_bins[col] + x_bins[col + 1]) / 2
                cy = (y_bins[row] + y_bins[row + 1]) / 2
                sector_centers.append((cx, cy))

        self.sector_centers = np.asarray(
            sector_centers,
            dtype=float,
        )
        self.num_sectors = len(self.sector_centers)

        # Assign shelves and goals to the nearest sector.
        dist_matrix = cdist(
            self.points,
            self.sector_centers,
        )
        self.sectors = np.argmin(dist_matrix, axis=1)

        # Identify sectors containing goals.
        self.goal_sectors = set()

        for col in range(n_cols):
            for row in range(n_rows):
                # Must match the ordering used when sector_centers was created.
                sid = col * n_rows + row

                x0 = x_bins[col]
                x1 = x_bins[col + 1]
                y0 = y_bins[row]
                y1 = y_bins[row + 1]

                for gx, gy in self.goals:
                    if x0 <= gx < x1 and y0 <= gy < y1:
                        self.goal_sectors.add(sid)
                        break

        self._build_neighbor_map()

        print(
            f"[Sectors Created] {self.num_sectors} sectors "
            f"({n_rows}×{n_cols})"
        )
        print(f"Goal sectors: {self.goal_sectors}")

    def _build_neighbor_map(self, direction="towards_goal"):
        from scipy.spatial.distance import cdist
        import numpy as np

        n_sectors = self.num_sectors
        centers = self.sector_centers
        goal_sectors = list(self.goal_sectors)

        # Precompute pairwise distances between all sector centers
        D = cdist(centers, centers)

        # Determine the "goal direction vector" (centroid of all goals)
        if goal_sectors:
            goal_centroid = np.mean(centers[goal_sectors], axis=0)
        else:
            goal_centroid = np.array([0.0, 0.0])

        neighbor_map = {}

        for sid in range(n_sectors):
            c = centers[sid]
            candidates = set()
            dist_thresh = np.percentile(D, 25)  # top 25% closest = local adjacency
            close_sectors = np.where(D[sid] <= dist_thresh)[0]

            # --- Step 2: directional filter ---
            for nid in close_sectors:
                if nid == sid:
                    continue

                n_center = centers[nid]

                # Compute direction vectors
                to_goal = goal_centroid - c
                to_neighbor = n_center - c

                # Cosine similarity: if neighbor is generally toward/away from goal
                dot = np.dot(to_neighbor, to_goal)
                cos_sim = dot / (np.linalg.norm(to_neighbor) * np.linalg.norm(to_goal) + 1e-6)

                if direction == "towards_goal" and cos_sim > 0:
                    candidates.add(nid)
                elif direction == "away_from_goal" and cos_sim < 0:
                    candidates.add(nid)

            # --- Step 3: goal-sector connectivity ---
            if direction == "towards_goal" and sid not in goal_sectors:
                for g in goal_sectors:
                    candidates.add(g)

            neighbor_map[sid] = candidates

        self._neighbor_map = neighbor_map

        print(f"[Neighbor Map Built] Direction = {direction}")
        for s, n in neighbor_map.items():
            print(f"  Sector {s} → {sorted(list(n))}")

        return neighbor_map

    def get_neighbor_sectors(self, sid):
        """Return physically adjacent sectors (up/down/left/right only)."""
        return list(self._neighbor_map.get(sid, []))

    def is_goal_sector(self, sid):
        return sid in self.goal_sectors

    def _assign_agents_to_sectors(self):
        agent_sectors = {}
        sid = 0
        sid_p = 0
        for agent in self.agents:
            if agent.type == AgentType.AGV:
                agent.sector_id = sid % self.num_sectors
                agent_sectors[agent.id] = sid % self.num_sectors
                sid += 1
            else:
                agent.sector_id = sid_p % self.num_sectors
                agent_sectors[agent.id] = sid_p % self.num_sectors
                sid_p += 1

        return agent_sectors

    def get_sector(self, coords):
        point = np.array([[coords[0], coords[1]]])
        return np.argmin(cdist(point, self.sector_centers))

    def get_sector_locations(self, sid):
        sector_indices = np.where(self.sectors == sid)[0]
        sector_coords = self.points[sector_indices]
        return [coords_to_flat(px, py, self.grid_size) for px, py in sector_coords]

    def is_neighbor_sector(self, sid1, sid2):
        """Check adjacency using precomputed neighbor map."""
        return sid2 in self._neighbor_map.get(sid1, set())

    def is_closer_to_goal(self, sid, precise_location):
        if not self.goal_sectors:
            return False
        min_dist_to_goal = min(cdist([self.sector_centers[sid]], self.sector_centers[list(self.goal_sectors)])[0])
        current_dist = min(cdist([[precise_location[0], precise_location[1]]],
                                 self.sector_centers[list(self.goal_sectors)])[
                               0])  # Example from first agent
        return min_dist_to_goal < current_dist  # Relative closeness

    def sector_distance(self, sid1, sid2):
        return cdist([self.sector_centers[sid1]], [self.sector_centers[sid2]])[0][0]

    def get_sector_bounds(self, sector_id: int) -> tuple[int, int, int, int]:
        self.uniform_sector_size = (16, 16)
        H, W = self.grid_size
        coords = [(divmod(i, W)[1], divmod(i, W)[0]) for i, sid in enumerate(self.sectors) if sid == sector_id]

        if not coords:
            # fallback to full map if undefined
            return 0, W - 1, 0, H - 1

        xs, ys = zip(*coords)
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        # Compute actual height/width
        h_actual = y_max - y_min + 1
        w_actual = x_max - x_min + 1
        h_target, w_target = getattr(self, "uniform_sector_size", (h_actual, w_actual))

        # Add padding symmetrically to match uniform size
        pad_h = max(0, h_target - h_actual)
        pad_w = max(0, w_target - w_actual)
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left

        y_min = max(0, y_min - pad_top)
        y_max = min(H - 1, y_max + pad_bottom)
        x_min = max(0, x_min - pad_left)
        x_max = min(W - 1, x_max + pad_right)

        return x_min, x_max, y_min, y_max

    def is_requested(self, loc):
        coords = flat_to_coords(loc, self.grid_size)
        shelf_id = self.grid[CollisionLayers.SHELVES, coords[1], coords[0]]  # Note y,x
        return any(s.id == shelf_id for s in self.request_queue)

    def is_occupied(self, loc):
        coords = flat_to_coords(loc, self.grid_size)
        return self.grid[CollisionLayers.SHELVES, coords[1], coords[0]] != 0 or coords in self.goals

    def is_empty(self, loc):
        return not self.is_occupied(loc)

    def get_neighbor(self, sid: int, direction: str):
        S = self.num_sectors
        if S == 0:
            return None

        n_cols = int(math.ceil(math.sqrt(S)))
        n_rows = int(math.ceil(S / n_cols))

        # Convert sid -> (row, col)
        row = sid // n_cols
        col = sid % n_cols

        # Compute neighbor based on direction
        if direction == "up":
            n_row, n_col = row - 1, col
        elif direction == "down":
            n_row, n_col = row + 1, col
        elif direction == "left":
            n_row, n_col = row, col - 1
        elif direction == "right":
            n_row, n_col = row, col + 1
        else:
            return None

        # Check bounds
        if n_row < 0 or n_row >= n_rows or n_col < 0 or n_col >= n_cols:
            return None

        # Convert back to sector id
        n_sid = n_row * n_cols + n_col
        if n_sid >= S:  # out of actual sector range
            return None

        return n_sid

    def step(self, macro_actions: List[int]) -> Tuple[List[np.ndarray], List[float], List[bool], List[bool], Dict]:
        """Execute environment step with extended features"""
        # Update battery levels
        self._update_battery_levels()
        self._handle_charging_stations()
        agvs_distance_travelled, pickers_distance_travelled = self.attribute_macro_actions(macro_actions)
        clashes_count = self.resolve_move_conflict(self.agents)
        stucks_count = self.resolve_stuck_agents()
        rewards = np.zeros(self.num_agents)
        rewards -= 0.001
        r_coord = self.reward_model.step_coord()

        if self.reward_type == RewardType.GLOBAL:
            rewards += r_coord  # equal broadcast

        elif self.reward_type == RewardType.INDIVIDUAL:
            rewards[:self.num_agents] += (
                self.reward_model.step_coord_per_agent()
            )
        rewards = self.execute_micro_actions(rewards)
        if hasattr(self, "_sync_agent_sectors"):
            self._sync_agent_sectors()
        rewards, shelf_deliveries = self.process_shelf_deliveries(rewards)
        self.rewards+=rewards
        self._update_orders()
        self._update_request_probabilities()
        self._recalc_grid()
        self._cur_steps += 1
        # Check termination conditions
        if (self.max_inactivity_steps and
            self._cur_inactive_steps >= self.max_inactivity_steps) or \
            (self.max_steps and self._cur_steps >= self.max_steps):
            terminateds = truncateds = self.num_agents * [True]
        else:
            terminateds = truncateds = self.num_agents * [False]

        # Generate observations
        self.observation_space_mapper.extract_environment_info(self)
        new_obs = tuple([self.observation_space_mapper.observation(agent)
                         for agent in self.agents])

        # Build info dict
        info = self._build_extended_info(
            agvs_distance_travelled,
            pickers_distance_travelled,
            clashes_count,
            stucks_count,
            shelf_deliveries,
        )

        return new_obs, list(rewards), terminateds, truncateds, info

    def _build_extended_info(self, agvs_distance_travelled: int,
                             pickers_distance_travelled: int,
                             clashes_count: int, stucks_count: int,
                             shelf_deliveries: int) -> Dict:
        """Build extended info dictionary with congestion metrics."""
        info = {}

        # Basic info
        agvs_idle_time = sum([int(agent.req_action in (Action.NOOP, Action.TOGGLE_LOAD))
                              for agent in self.agents[:self.num_agvs]])
        pickers_idle_time = sum([int(agent.req_action in (Action.NOOP, Action.TOGGLE_LOAD))
                                 for agent in self.agents[self.num_agvs:]])

        info["vehicles_busy"] = [agent.busy for agent in self.agents]
        info["shelf_deliveries"] = shelf_deliveries
        info["clashes"] = clashes_count
        info["stucks"] = stucks_count
        info["agvs_distance_travelled"] = agvs_distance_travelled
        info["pickers_distance_travelled"] = pickers_distance_travelled
        info["agvs_idle_time"] = agvs_idle_time
        info["pickers_idle_time"] = pickers_idle_time

        # Extended info
        info["battery_levels"] = [agent.battery for agent in self.agents]
        info["agents_carrying"] = [agent.num_carrying for agent in self.agents]
        info["active_orders"] = len(self.orders)
        info["completed_orders"] = len(self.completed_orders)
        info["charging_stations_occupied"] = sum([s.occupied for s in self.charging_stations])
        info["order_count"] = self.order_counter
        info["empty_storage_per_sector"] = self.get_empty_storage_counts_per_sector()
        info["occupied_storage_per_sector"] = self.get_occupied_storage_counts_per_sector()

        # Order completion rates
        if self.orders:
            info["avg_order_completion"] = np.mean([o.completion_rate for o in self.orders])
        else:
            info["avg_order_completion"] = 0.0

        # ==================== CONGESTION METRICS ====================
        # Compute congestion snapshot
        congestion = self.compute_goal_congestion()

        # Update tracker if available
        if hasattr(self, 'congestion_tracker') and self.congestion_tracker is not None:
            self.congestion_tracker.add_snapshot(congestion)

        info["congestion"] = {
            # Instantaneous sector congestion mean: (1 / N_S) * sum_i zeta_i(t).
            # The episode-level CI is the time-average of this value.
            'congestion_index': self.get_congestion_index_current(),
            'sector_congestion': dict(congestion.sector_congestion),
            'sector_congestion_mean': congestion.sector_congestion_mean,

            # Goal-level diagnostics retained separately from CI.
            'agents_at_goals': congestion.total_agents_at_goals,
            'agents_in_goal_sectors': congestion.total_agents_in_goal_sectors,
            'goal_density': congestion.goal_density,
            'goal_sector_density': congestion.goal_sector_density,
            'loaded_at_goals': congestion.loaded_agents_at_goals,
            'unloaded_at_goals': congestion.unloaded_agents_at_goals,
            'goal_congestion_std': self.get_goal_congestion_std_current(),
            'per_goal_counts': dict(congestion.agents_per_goal),
        }

        # Agent positions for historical tracking
        info["agent_positions"] = [(agent.x, agent.y) for agent in self.agents]

        return info

    # =========================================================================
    #                    CONGESTION TRACKING METHODS
    # =========================================================================

    def compute_goal_congestion(self) -> CongestionSnapshot:
        agents_per_goal: Dict[Tuple[int, int], int] = {
            goal: 0 for goal in self.goals
        }
        agents_per_goal_sector: Dict[int, int] = {
            sid: 0 for sid in (self.goal_sectors or set())
        }

        loaded_at_goals = 0
        unloaded_at_goals = 0

        # Count agents at each goal location and in goal sectors
        for agent in self.agents:
            agent_pos = (agent.x, agent.y)

            # Check if at a goal location
            if agent_pos in self.goals:
                agents_per_goal[agent_pos] += 1
                if agent.carrying_shelves:
                    loaded_at_goals += 1
                else:
                    unloaded_at_goals += 1

            # Check if in a goal sector
            agent_sector = getattr(agent, 'sector_id', None)
            if agent_sector is None:
                agent_sector = self._get_agent_sector_id(agent)

            if self.goal_sectors and agent_sector in self.goal_sectors:
                agents_per_goal_sector[agent_sector] += 1

        # Compute totals
        total_at_goals = sum(agents_per_goal.values())
        total_in_goal_sectors = sum(agents_per_goal_sector.values())

        # Compute densities
        num_goals = len(self.goals) if self.goals else 1
        num_goal_sectors = len(self.goal_sectors) if self.goal_sectors else 1

        goal_density = total_at_goals / num_goals
        goal_sector_density = total_in_goal_sectors / num_goal_sectors
        sector_vec = np.asarray(self.get_congestion_per_sector(), dtype=np.float32)
        global_sector_congestion_mean = float(np.mean(sector_vec)) if sector_vec.size else 0.0

        goal_sector_ids = sorted(int(s) for s in (self.goal_sectors or set())
                                 if 0 <= int(s) < len(sector_vec))

        if goal_sector_ids:
            goal_sector_congestion_mean = float(np.mean(sector_vec[goal_sector_ids]))
        else:
            goal_sector_congestion_mean = global_sector_congestion_mean
        sector_congestion = {
            int(i): float(v)
            for i, v in enumerate(sector_vec.tolist())
        }
        gsector_congestion_mean = goal_sector_congestion_mean/100
        # sector_congestion_mean = float(np.mean(sector_vec)) if sector_vec.size else 0.0

        return CongestionSnapshot(
            timestep=self._cur_steps,
            agents_per_goal=agents_per_goal,
            agents_per_goal_sector=agents_per_goal_sector,
            total_agents_at_goals=total_at_goals,
            total_agents_in_goal_sectors=total_in_goal_sectors,
            goal_density=goal_density,
            goal_sector_density=goal_sector_density,
            sector_congestion=sector_congestion,
            sector_congestion_mean=gsector_congestion_mean,
            loaded_agents_at_goals=loaded_at_goals,
            unloaded_agents_at_goals=unloaded_at_goals
        )

    def _get_agent_sector_id(self, agent) -> int:

        if self.sector_centers is None:
            return 0

        pos = np.array([[agent.x, agent.y]])
        return int(np.argmin(np.linalg.norm(pos - self.sector_centers, axis=1)))

    def get_congestion_index_current(self) -> float:
        sector_vec = np.asarray(self.get_congestion_per_sector(), dtype=np.float32)
        return float(np.mean(sector_vec)) if sector_vec.size else 0.0

    def get_goal_congestion_std_current(self) -> float:

        if not self.goals:
            return 0.0

        agents_per_goal = []
        for goal in self.goals:
            count = sum(
                1 for agent in self.agents
                if (agent.x, agent.y) == goal
            )
            agents_per_goal.append(count)

        return float(np.std(agents_per_goal))

    def get_goal_utilization(self) -> Dict[str, Any]:

        if not self.goals:
            return {
                'per_goal_counts': {},
                'total_agents': 0,
                'utilization_ratio': 0.0,
                'max_queue': 0,
                'congestion_index': 0.0,
            }

        per_goal_counts = {}
        for goal in self.goals:
            count = sum(
                1 for agent in self.agents
                if (agent.x, agent.y) == goal
            )
            per_goal_counts[goal] = count

        counts = list(per_goal_counts.values())
        total = sum(counts)
        utilized = sum(1 for c in counts if c > 0)

        return {
            'per_goal_counts': per_goal_counts,
            'total_agents': total,
            'utilization_ratio': utilized / len(self.goals),
            'max_queue': max(counts) if counts else 0,
            'congestion_index': float(np.std(counts)) if counts else 0.0,
        }

    def get_goal_sector_load(self) -> Dict[int, Dict[str, Any]]:

        if not self.goal_sectors:
            return {}

        sector_load = {
            sid: {
                'num_agents': 0,
                'num_carrying': 0,
                'num_at_goals': 0,
                'pending_deliveries': 0,
            }
            for sid in self.goal_sectors
        }

        for agent in self.agents:
            agent_sector = self._get_agent_sector_id(agent)

            if agent_sector in self.goal_sectors:
                sector_load[agent_sector]['num_agents'] += 1

                if agent.carrying_shelves:
                    sector_load[agent_sector]['num_carrying'] += 1
                    for shelf in agent.carrying_shelves:
                        if shelf in self.request_queue:
                            sector_load[agent_sector]['pending_deliveries'] += 1

                if (agent.x, agent.y) in self.goals:
                    sector_load[agent_sector]['num_at_goals'] += 1

        return sector_load

    def init_congestion_tracker(self):

        self.congestion_tracker = CongestionTracker()

    def get_episode_congestion_stats(self) -> Dict[str, Any]:
        """
        Get congestion statistics for the entire episode.

        Returns:
            Dictionary containing:
            - CI: paper metric, mean_t mean_i zeta_i(t), lower is better
            - CI_sector_mean: alias for CI
            - CI_goal_std: legacy std over time of agents at goal cells
            - CI_goal_sector_std: legacy std over time of agents in goal sectors
            - mean_agents_at_goals: average agents at goals per timestep
            - max_agents_at_goals: peak goal-cell count
            - mean_goal_density: average normalized goal density
            - loaded_ratio_at_goals: fraction of agents at goals that are carrying
        """
        if hasattr(self, 'congestion_tracker') and self.congestion_tracker is not None:
            return self.congestion_tracker.get_statistics()
        return {'CI': 0.0, 'CI_sector_mean': 0.0}

    def get_doss_swap_location(self, env, agent, primary_shelf, current_sector, reserved_loc):

        if not primary_shelf:
            return None, None

        # --- Determine goal for this shelf ---
        if hasattr(primary_shelf, 'in_order') and primary_shelf.in_order:
            order = primary_shelf.in_order
            if primary_shelf in order.items:
                item_idx = order.items.index(primary_shelf)
                goal_pos = order.goal_locations[item_idx]
            else:
                goal_pos = env.goals[0]
        else:
            goal_pos = env.goals[0]

        # --- Build reachable hierarchy ---
        sector_hierarchy = env.get_reachable_path_to_goal(current_sector)
        sector_hierarchy.sort(key=lambda s: s[0])  # ascending level
        best_util, best_pos, best_sector = -np.inf, None, current_sector

        for level, sid in sector_hierarchy:
            # Get all candidate cells in this sector
            if sid == agent.sector_id:
                continue
            sector_locs = env.get_sector_locations(sid)
            candidates = [idx for idx in sector_locs if env.is_empty(idx)]
            relay_id_map = {v: k for k, v in env.action_id_to_coords_map.items()}
            for loc in candidates:
                x, y = flat_to_coords(loc, env.grid_size)
                if env._is_highway(x, y):
                    continue

                relay_loc_id = relay_id_map.get((y, x))
                if relay_loc_id in reserved_loc:
                    continue
                # Compute DOSS utility as before
                current_dist = np.linalg.norm(np.array([agent.x, agent.y]) - np.array(goal_pos))
                new_dist = np.linalg.norm(np.array([x, y]) - np.array(goal_pos))
                delta_d = (current_dist - new_dist) / max(current_dist, 1e-6)
                nearby_agents = sum(1 for a in env.agents if abs(a.x - x) <= 3 and abs(a.y - y) <= 3)
                congestion = nearby_agents / len(env.agents)

                p_req = 0.0
                availability = 1.0

                level_weight = 1.0 / (1 + level)

                alpha, beta, gamma, delta, eta = 0.6, 0.25, 0.2, 0.1, 0.6
                utility = level_weight * (
                    alpha * delta_d + beta * (1 - congestion) + gamma * availability + delta - eta * p_req
                )
                utility = doss_adjust(utility, best_sector)

                if utility > best_util:
                    best_util, best_pos, best_sector = utility, (x, y), sid
        return best_pos, best_sector

    def render(self, mode="human"):
        if not self.renderer:
            from rbtarware.erendering import Viewer
            self.renderer = Viewer(self.grid_size)
        return self.renderer.render(self, return_rgb_array=mode == "rgb_array")

    def close(self):
        if self.renderer:
            self.renderer.close()

    def seed(self, seed=None):
        np.random.seed(seed)
        random.seed(seed)

    def _is_rack_stepover_allowed(self, agent, nx, ny):
        """
        Keep original logic where Pickers can step over AGVs in shelf racks.
        """
        other_picker = self.grid[CollisionLayers.PICKERS, ny, nx]
        other_agv = self.grid[CollisionLayers.AGVS, ny, nx]
        if (not self._is_highway(nx, ny)) and (
            agent.type == AgentType.PICKER or agent.type == AgentType.AGV):
            if agent.type == AgentType.PICKER and other_picker in [0, agent.id]:
                return True
            if agent.type == AgentType.AGV and other_agv in [0, agent.id]:
                return True
        return False

    # -------------------------------------------------------------------------
    # Sector-level metrics needed by CTDE
    # -------------------------------------------------------------------------

    def get_tasks_per_sector(self):
        """
        Count of shelves currently requested (pending) per sector.
        """
        tasks = np.zeros(self.num_sectors, dtype=np.float32)
        for shelf in self.request_queue:
            sid = getattr(shelf, "sector_id", None)
            if sid is None:
                # fallback using env.get_sector
                sx, sy = shelf.x, shelf.y
                sid = self.get_sector((sx, sy))
            tasks[sid] += 1.0
        return tasks

    def get_free_capacity_per_sector(self):
        """
        For each sector, sum total available load capacity
        across AGVs currently in that sector.
        """
        free_cap = np.zeros(self.num_sectors, dtype=np.float32)
        for ag in self.agents:
            if ag.type not in (AgentType.AGV, AgentType.AGENT):
                continue
            sid = ag.sector_id
            cap = getattr(ag, "load_capacity", 1)
            used = len(getattr(ag, "carrying_shelves", []))
            free = max(0, cap - used)
            free_cap[sid] += float(free)
        return free_cap

    def _sync_agent_sectors(self):
        """Synchronise cached agent.sector_id with physical positions."""
        if self.sector_centers is None:
            return
        self.agent_sectors = getattr(self, "agent_sectors", {}) or {}
        for ag in self.agents:
            sid = int(self.get_sector((ag.x, ag.y)))
            ag.sector_id = sid
            self.agent_sectors[ag.id] = sid

    def get_congestion_per_sector(self):
        """Return per-sector congestion without double-counting AGVs.

        Each AGV/agent contributes exactly one unit to the sector it currently
        occupies. Pending requested shelves add a separate workload-pressure
        term of 0.5 in their sector. Therefore, for sector s:

            zeta_s(t) = n_agv_s(t) + 0.5 * n_req_s(t)

        where n_agv_s is the number of AMRs in sector s and n_req_s is the
        number of currently requested shelves assigned to sector s.
        """
        cong = np.zeros(self.num_sectors, dtype=np.float32)

        for ag in self.agents:
            if ag.type not in (AgentType.AGV, AgentType.AGENT):
                continue

            sid = getattr(ag, "sector_id", None)
            if sid is None and hasattr(self, "get_sector"):
                sid = int(self.get_sector((ag.x, ag.y)))

            if sid is not None and 0 <= int(sid) < self.num_sectors:
                cong[int(sid)] += 1.0

        for shelf in self.request_queue:
            sid = getattr(shelf, "sector_id", None)
            if sid is None:
                sid = getattr(shelf, "current_sector", None)
            if sid is None and hasattr(self, "get_sector"):
                sid = int(self.get_sector((shelf.x, shelf.y)))

            if sid is not None and 0 <= int(sid) < self.num_sectors:
                cong[int(sid)] += 0.5

        return cong

    def get_remaining_work_estimate(self):

        if len(self.request_queue) == 0:
            return 0.0

        total = 0.0
        xmax, ymax = self.grid_size

        # Precompute goals
        if hasattr(self, "goals") and self.goals:
            goals = self.goals
        else:
            goals = []

        for shelf in self.request_queue:
            x, y = shelf.x, shelf.y

            # Dist to nearest goal
            if goals:
                d_goal = min(abs(x - gx) + abs(y - gy) for (gx, gy) in goals)
            else:
                d_goal = xmax + ymax  # fallback

            # Dist to nearest AGV in same sector (optional heuristic)
            d_agv = xmax + ymax
            for ag in self.agents:
                if ag.type not in (AgentType.AGV, AgentType.AGENT):
                    continue
                if ag.sector_id != self.get_sector((shelf.x, shelf.y)):
                    continue
                d_agv = min(d_agv, abs(x - ag.x) + abs(y - ag.y))

            # Remaining work approx: min distance to pick + to goal
            total += float(min(d_agv, d_goal))

        # Normalize by an upper bound
        max_dist = xmax + ymax
        total_norm = total / (len(self.request_queue) * (max_dist + 1e-6))

        return float(np.clip(total_norm, 0.0, 1.0))

    def get_delivered_count(self):

        if hasattr(self, "completed_requests"):
            return float(len(self.completed_requests))

        # fallback: count shelves marked as delivered
        count = 0
        for shelf in self.shelfs:
            if getattr(shelf, "delivered", False):
                count += 1
        return float(count)

    def build_task_outcome(self, agv, mission, event):

        outcome = {
            "picked_items": [],
            "relay_done": False,
            "relay_filo_unblock": False,
            "relay_prob": 0.0,
            "relay_goal_far": False,
            "goal_selected": None,
            "order_final_item": False,
            "order_high_remaining": False,
            "order_close_to_complete": False,
            "delivered_items": [],
            "load_ratio_after": len(getattr(agv, "carrying_shelves", [])) / max(1, getattr(agv, "load_capacity", 1)),
            "batch_synergy": False,
        }

        # ----------- PICKUP -----------
        if event == "PICKED":
            shelf = mission.target_shelf
            prob = 0.0

            # request probability map (if exists)
            if hasattr(self, "get_request_probability_map"):
                prob_map = self.get_request_probability_map()
                prob = float(prob_map[shelf.y, shelf.x])

            # order compatibility
            compat = False
            if hasattr(shelf, "in_order") and shelf.in_order:
                order = shelf.in_order
                # if AGV carries other shelves in same order
                for s2 in getattr(agv, "carrying_shelves", []):
                    if hasattr(s2, "in_order") and s2.in_order == order:
                        compat = True
                        break
            outcome["target_shelf"] = mission.target_shelf
            outcome["cargo_after"] = agv.carrying_shelves
            outcome["picked_items"].append({
                "goal": (mission.location_x, mission.location_y),
                "prob": prob,
                "was_compatible": compat,
                "mission_completion": mission.completion_time - mission.assigned_time

            })
            outcome["batch_synergy"] = compat
        # ----------- RELAY -----------
        if event == "RELAYED":
            outcome["relay_done"] = True

            # Filo unblock check (simple version)
            if hasattr(agv, "last_unrequested_shelf") and agv.last_unrequested_shelf:
                outcome["relay_filo_unblock"] = True

            # relay priority (probability map)
            shelf = mission.target_shelf
            if hasattr(self, "get_request_probability_map"):
                prob_map = self.get_request_probability_map()
                outcome["relay_prob"] = float(prob_map[shelf.y, shelf.x])
            # check if relay cell far from goal
            dx = min(abs(gx - agv.x) + abs(gy - agv.y) for (gx, gy) in self.goals)
            outcome["relay_goal_far"] = dx > 12  # tune
            outcome["target_shelf"] = mission.target_shelf
            outcome["pos_before"] = mission.target_shelf.pos_before
            outcome["pos_after"] = (agv.x, agv.y)
            outcome["mission_completion"] = mission.completion_time - mission.assigned_time
            outcome["distance_to_goal"] = dx
        # ----------- RELAY -----------
        if event == "RETURNED":
            outcome["return_done"] = True

            # relay priority (probability map)
            shelf = mission.target_shelf
            if shelf and hasattr(self, "get_request_probability_map"):
                prob_map = self.get_request_probability_map()
                outcome["return_prob"] = float(prob_map[shelf.y, shelf.x])
                outcome["target_shelf"] = mission.target_shelf
            else:
                outcome["return_prob"] = 1
                print(
                    f"= ======There is no shelf for this return trip ======================= {agv.id, agv.carrying_shelves}")
            # check if relay cell far from goal
            dx = min(abs(gx - agv.x) + abs(gy - agv.y) for (gx, gy) in self.goals)
            outcome["return_goal_far"] = dx > 12  # tune
            outcome["mission_completion"] = mission.completion_time - mission.assigned_time
            outcome["distance_to_goal"] = dx

        # ----------- DELIVERY -----------
        if event == "DELIVERED":
            shelf = mission.target_shelf
            item_age = getattr(shelf, "age", 0)
            prio = 1.0
            if hasattr(shelf, "priority"):
                prio = shelf.priority
            if hasattr(shelf, "in_order") and shelf.in_order:
                order = shelf.in_order
                remaining = len(order.items) - getattr(order, "items_delivered", 0)
                if remaining == 0:
                    outcome["order_final_item"] = True
                    outcome["order_completed"] = True
                if remaining >= 3:
                    outcome["order_high_remaining"] = True
                if remaining == 1:
                    outcome["order_close_to_complete"] = True
                outcome["target_shelf"] = mission.target_shelf
                outcome["mission_completion"] = mission.completion_time - mission.assigned_time
                outcome["order_completion"] = (
                    order.order_completed - order.order_placed
                    if getattr(order, "order_completed", None) is not None
                    else self._cur_steps - order.order_placed
                )
                outcome["delivered_this_trip"] = agv.delivered_shelves
                item_age = max(0, self._cur_steps - order.order_placed)
            delivered_item_event = dict(priority=float(prio), age=float(item_age))
            outcome["delivered_items"].append(delivered_item_event)

        if event == "GOAL_REACHED":
            sector = agv.sector_id
            # simple stats
            low_cong = self.get_congestion_per_sector()[sector] < 2.0
            center = self.sector_centers[sector]
            closer_to_goal = False  # you can compute using manhattan distance diff
            if center is not None:
                # center = self._nearest_sector_cell(sector, center)
                closer_to_goal = self.is_goal_sector(sector)
                # dx = min(abs(gx - agv.x) + abs(gy - agv.y) for (gx, gy) in self.goals)

            outcome["changed_sector"] = True
            outcome["dest_sector"] = sector
            outcome["goal_selected"] = {
                "sector": sector,
                "low_cong": bool(low_cong),
                "closer_to_goal": closer_to_goal,
                "future_saving": 0.5,  # heuristic or compute from distance before/after
            }

        return outcome

    def _nearest_sector_cell(self, sector_id, target_xy):
        """
        Snap an arbitrary target (x,y) to the nearest cell belonging to sector_id.
        """
        flats = self.get_sector_locations(sector_id)
        if not flats:
            return target_xy
        coords = np.array([flat_to_coords(fi, self.grid_size) for fi in flats], dtype=np.int32)
        d2 = np.sum((coords - np.array(target_xy)) ** 2, axis=1)
        return tuple(coords[int(np.argmin(d2))])
    def is_done(self) -> bool:
        if self.max_steps is not None and self._cur_steps >= self.max_steps:
            return True

        # --- Condition 2: inactivity timeout ---
        if (self.max_inactivity_steps is not None
                and self._cur_inactive_steps >= self.max_inactivity_steps):
            return True
        no_pending_requests = len(self.request_queue) == 0
        no_active_orders    = len(self.orders) == 0
        if self._cur_steps > 0 and no_pending_requests and no_active_orders:
            return True

        return False
