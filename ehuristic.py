from __future__ import annotations
import os
from collections import OrderedDict, defaultdict, Counter
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Set, Tuple, Optional, Any

import numpy as np

from rbtarware.definitions import (
    AgentType, CollisionLayers, MissionType, Mission, TaskStatus,
    SectorRequest, RequestPriority, OrderStatus, Order
)

from rbtarware.warehouse import Agent, Warehouse

from candidates import HeuristicTaskSelector

class AgentRole(Enum):
    RETRIEVAL = auto()
    RELAY = auto()
    DELIVER = auto()
    REALLOCATION = auto()

    def to_mission_type(self) -> MissionType:
        """Convert role to corresponding mission type."""
        mapping = {
            AgentRole.RETRIEVAL: MissionType.PICKING,
            AgentRole.RELAY: MissionType.RELAYING,
            AgentRole.DELIVER: MissionType.DELIVERING,
            AgentRole.REALLOCATION: MissionType.RETURNING
        }
        return mapping[self]

    def to_policy_role(self) -> str:
        """Convert role to candidate-generator role name."""
        mapping = {
            AgentRole.RETRIEVAL: "pickup",
            AgentRole.RELAY: "relay",
            AgentRole.DELIVER: "goal",
            AgentRole.REALLOCATION: "return"
        }
        return mapping[self]

@dataclass
class QRSConfig:
    beta: float = 1.5
    u_min: int = 2
    pool_window: int = 4
    allow_soft_phase_choices: bool = True
    phase_entry_hysteresis: bool = True
    stimulus_floor: float = 0.05

    @property
    def lambda_(self) -> float:
        return self.beta

    @property
    def delta_min(self) -> int:
        return self.u_min

class QuorumRoleSwitching:

    def __init__(self, env: Warehouse, config: QRSConfig = None):
        self.env = env
        self.config = config or QRSConfig()
        self.current_roles: Dict[int, AgentRole] = {}  # agent_id â†’ role
        self.dwell_counters: Dict[int, int] = {}       # agent_id â†’ epochs since last switch
        self.role_occupancy: Dict[AgentRole, Set[int]] = {
            role: set() for role in AgentRole
        }
        self.last_switch_reason: Dict[int, str] = {}
        self.switch_counters: Counter = Counter()
        self.eligible_role_count_history: List[int] = []
        self.last_stimuli: Dict[int, Dict[str, float]] = {}
        self.last_gates: Dict[int, Dict[str, float]] = {}

    def initialize_roles(self, agents: List[Agent]):
        """Initialize agent roles based on starting sector."""
        goal_sectors = self.env.goal_sectors if hasattr(self.env, 'goal_sectors') else set()

        for agent in agents:
            if agent.type != AgentType.AGV:
                continue

            # Default role based on sector
            if agent.sector_id in goal_sectors:
                role = AgentRole.RETRIEVAL
            else:
                role = AgentRole.RETRIEVAL

            self.current_roles[agent.id] = role
            self.dwell_counters[agent.id] = 0
            self.role_occupancy[role].add(agent.id)
            self.last_switch_reason[agent.id] = "initial"

    def update_role(
        self,
        agent: Agent,
        task_demand_maps: Dict[AgentRole, np.ndarray],
        role_occupancy_maps: Dict[AgentRole, np.ndarray]
    ) -> AgentRole:
        agent_id = agent.id
        x, y = int(agent.x), int(agent.y)
        load = len(agent.carrying_shelves)
        carrying_requested = agent.last_requested_shelf is not None
        carrying_not_requested = agent.last_unrequested_shelf is not None
        agent_sector = int(self.env.get_sector((x, y)))
        agent.sector_id = agent_sector
        goal_sectors = self.env.goal_sectors if hasattr(self.env, "goal_sectors") else set()
        is_goal_sector = agent_sector in goal_sectors
        has_load = load > 0
        can_carry_more = bool(getattr(agent, "can_carry_more", False))

        current_role = self.current_roles.get(agent_id, AgentRole.RETRIEVAL)
        dwell = self.dwell_counters.get(agent_id, 0)

        if not getattr(self.config, "allow_soft_phase_choices", True):
            forced_role = self._forced_role_from_state(
                has_load=has_load,
                is_goal_sector=is_goal_sector,
                carrying_requested=carrying_requested,
                carrying_not_requested=carrying_not_requested,
                can_carry_more=can_carry_more,
            )
            if forced_role is not None and forced_role != current_role:
                return self.force_role(agent, forced_role, reset_dwell=True, reason="forced_phase")

        gates: Dict[AgentRole, float] = {}
        stimuli: Dict[AgentRole, float] = {}
        for role in AgentRole:
            demand = self._pool_local_density(task_demand_maps[role], x, y)
            supply = self._pool_local_density(role_occupancy_maps[role], x, y)
            gate = self._eligibility_gate(
                role,
                has_load,
                agent_sector,
                is_goal_sector,
                agent_sector,
                carrying_requested,
                carrying_not_requested,
                can_carry_more,
            )
            gates[role] = gate
            stimuli[role] = gate * demand / (1.0 + supply)

        eligible_roles = [role for role, gate in gates.items() if gate > 0.0]
        self.eligible_role_count_history.append(len(eligible_roles))
        self.last_gates[agent_id] = {role.name: float(gates[role]) for role in AgentRole}
        self.last_stimuli[agent_id] = {role.name: float(stimuli[role]) for role in AgentRole}

        if not eligible_roles:
            # Defensive fallback only.  This is not a QRS/hysteresis switch.
            fallback = self._forced_role_from_state(
                has_load=has_load,
                is_goal_sector=is_goal_sector,
                carrying_requested=carrying_requested,
                carrying_not_requested=carrying_not_requested,
                can_carry_more=can_carry_more,
            ) or AgentRole.RETRIEVAL
            return self.force_role(agent, fallback, reset_dwell=True, reason="forced_phase_fallback")

        best_role = max(eligible_roles, key=lambda role: stimuli[role])
        best_stimulus = stimuli[best_role]
        current_stimulus = stimuli.get(current_role, 0.0)
        current_is_eligible = gates.get(current_role, 0.0) > 0.0

        beta = self.config.beta
        u_min = self.config.u_min

        # If the current role is physically invalid after a load-state change,
        # there is no valid current-role stimulus to compare against.  A direct
        # ineligible recovery would bypass lambda/Delta_min completely.  For
        # ambiguous loaded states, use a phase-entry reference role and apply
        # the same hysteresis test against that reference so the sensitivity
        # grid can affect the actual first mission after pickup.
        if not current_is_eligible:
            if (
                getattr(self.config, "phase_entry_hysteresis", True)
                and len(eligible_roles) > 1
            ):
                reference_role = self._phase_entry_reference_role(
                    has_load=has_load,
                    is_goal_sector=is_goal_sector,
                    carrying_requested=carrying_requested,
                    carrying_not_requested=carrying_not_requested,
                    can_carry_more=can_carry_more,
                )
                if reference_role in eligible_roles:
                    reference_stimulus = stimuli[reference_role]
                    if best_role == reference_role:
                        return self.force_role(
                            agent, reference_role, reset_dwell=True, reason="phase_entry_reference"
                        )

                    beta_pass = best_stimulus > beta * reference_stimulus
                    dwell_pass = dwell >= u_min
                    if beta_pass and dwell_pass:
                        return self.force_role(
                            agent, best_role, reset_dwell=True, reason="phase_entry_hysteresis"
                        )

                    if not beta_pass:
                        self.switch_counters["beta_blocked"] += 1
                    if not dwell_pass:
                        self.switch_counters["umin_blocked"] += 1
                    return self.force_role(
                        agent, reference_role, reset_dwell=True, reason="phase_entry_hold"
                    )

            return self.force_role(agent, best_role, reset_dwell=True, reason="ineligible_recovery")

        beta_pass = best_stimulus > beta * current_stimulus
        dwell_pass = dwell >= u_min
        should_switch = best_role != current_role and beta_pass and dwell_pass

        if should_switch:
            return self.force_role(agent, best_role, reset_dwell=True, reason="hysteresis")

        if best_role != current_role:
            if not beta_pass:
                self.switch_counters["beta_blocked"] += 1
            if not dwell_pass:
                self.switch_counters["umin_blocked"] += 1

        self.dwell_counters[agent_id] = dwell + 1
        self.last_switch_reason[agent_id] = "none"
        return current_role

    def _forced_role_from_state(
        self,
        has_load: bool,
        is_goal_sector: bool,
        carrying_requested: bool,
        carrying_not_requested: bool,
        can_carry_more: bool = False,
    ) -> Optional[AgentRole]:
        if can_carry_more:
            return AgentRole.RETRIEVAL
        if carrying_requested:
            return AgentRole.DELIVER if is_goal_sector else AgentRole.RELAY
        if carrying_not_requested:
            return AgentRole.REALLOCATION
        if not has_load:
            return AgentRole.RETRIEVAL
        return None

    def _phase_entry_reference_role(
        self,
        has_load: bool,
        is_goal_sector: bool,
        carrying_requested: bool,
        carrying_not_requested: bool,
        can_carry_more: bool = False,
    ) -> AgentRole:
        if can_carry_more:
            return AgentRole.RETRIEVAL
        if carrying_requested:
            return AgentRole.DELIVER
        if carrying_not_requested:
            return AgentRole.REALLOCATION
        if not has_load:
            return AgentRole.RETRIEVAL
        return AgentRole.REALLOCATION

    def force_role(
        self,
        agent: Agent,
        new_role: AgentRole,
        reset_dwell: bool = True,
        reason: str = "forced",
    ) -> AgentRole:
        agent_id = agent.id
        old_role = self.current_roles.get(agent_id, AgentRole.RETRIEVAL)
        changed = old_role != new_role
        if changed:
            self._update_occupancy(agent_id, old_role, new_role)
            self.current_roles[agent_id] = new_role
            self.switch_counters[reason] += 1
            self.switch_counters["total_role_changes"] += 1
            if reset_dwell:
                self.dwell_counters[agent_id] = 0
            else:
                self.dwell_counters[agent_id] = self.dwell_counters.get(agent_id, 0) + 1
            self.last_switch_reason[agent_id] = reason
        else:
            if not reset_dwell:
                self.dwell_counters[agent_id] = self.dwell_counters.get(agent_id, 0) + 1
            self.last_switch_reason[agent_id] = "none"
        return new_role

    def _eligibility_gate(
        self,
        role: AgentRole,
        has_load: bool,
        agent_sector: int,
        is_goal_sector: bool,
        agent_Located_sector: int,
        carrying_requested: bool,
        carrying_not_requested: bool,
        can_carry_more: bool = False,
    ) -> float:
        if not getattr(self.config, "allow_soft_phase_choices", True):
            if role == AgentRole.RETRIEVAL:
                return 1.0 if can_carry_more else 0.0
            if role == AgentRole.REALLOCATION:
                return 1.0 if (has_load and carrying_not_requested and not carrying_requested) else 0.0
            if role == AgentRole.DELIVER:
                return 1.0 if (has_load and carrying_requested and is_goal_sector) else 0.0
            if role == AgentRole.RELAY:
                return 1.0 if (has_load and carrying_requested and (not is_goal_sector)) else 0.0
            return 0.0

        if role == AgentRole.RETRIEVAL:
            return 1.0 if can_carry_more else 0.0

        if role == AgentRole.REALLOCATION:
            return 1.0 if (has_load and carrying_not_requested) else 0.0

        if role == AgentRole.DELIVER:
            return 1.0 if (has_load and carrying_requested) else 0.0

        if role == AgentRole.RELAY:
            return 1.0 if (has_load and carrying_requested) else 0.0

        return 0.0

    def _pool_local_density(
        self,
        density_map: np.ndarray,
        x: int,
        y: int
    ) -> float:
        omega = self.config.pool_window
        h, w = density_map.shape

        # Compute window bounds
        x_min = max(0, x - omega)
        x_max = min(w, x + omega + 1)
        y_min = max(0, y - omega)
        y_max = min(h, y + omega + 1)

        # Extract and average local region
        local_region = density_map[y_min:y_max, x_min:x_max]
        return float(np.mean(local_region)) if local_region.size > 0 else 0.0

    def _update_occupancy(
        self,
        agent_id: int,
        old_role: AgentRole,
        new_role: AgentRole
    ):
        """Update role occupancy tracking."""
        if old_role in self.role_occupancy:
            self.role_occupancy[old_role].discard(agent_id)
        if new_role in self.role_occupancy:
            self.role_occupancy[new_role].add(agent_id)

    def get_role(self, agent: Agent) -> AgentRole:
        """Get current role for agent."""
        return self.current_roles.get(agent.id, AgentRole.RETRIEVAL)

    def get_policy_role(self, agent: Agent) -> str:
        """Get candidate-generator role name for agent."""
        role = self.get_role(agent)
        return role.to_policy_role()

    def build_task_demand_maps(self) -> Dict[AgentRole, np.ndarray]:
        env = self.env
        h, w = env.grid_size
        maps = {role: np.zeros((h, w), dtype=np.float32) for role in AgentRole}
        for shelf in env.request_queue:
            if 0 <= shelf.y < h and 0 <= shelf.x < w:
                is_carried = any(shelf in a.carrying_shelves for a in env.agents)
                if not is_carried:
                    maps[AgentRole.RETRIEVAL][shelf.y, shelf.x] += 1.0
        goal_sectors = env.goal_sectors if hasattr(env, 'goal_sectors') else set()
        d_max = max(float(h + w), 1.0)
        floor = float(getattr(self.config, "stimulus_floor", 0.05))
        for agent in env.agents:
            if not getattr(agent, "last_requested_shelf", None):
                continue
            if not (0 <= agent.y < h and 0 <= agent.x < w):
                continue
            goal_dist = self._min_goal_distance(agent.x, agent.y)
            dist_norm = float(np.clip(goal_dist / d_max, 0.0, 1.0))

            relay_pressure = max(floor, dist_norm)
            deliver_pressure = max(floor, 1.0 - dist_norm)

            agent_sector = int(env.get_sector((agent.x, agent.y)))
            agent.sector_id = agent_sector
            if agent_sector in goal_sectors:
                deliver_pressure += 0.25

            maps[AgentRole.RELAY][agent.y, agent.x] += relay_pressure
            maps[AgentRole.DELIVER][agent.y, agent.x] += deliver_pressure

        # REALLOCATION demand: agents with non-requested shelves.
        for agent in env.agents:
            if agent.last_unrequested_shelf:
                if 0 <= agent.y < h and 0 <= agent.x < w:
                    maps[AgentRole.REALLOCATION][agent.y, agent.x] += 1.0

        return maps

    def build_role_occupancy_maps(self) -> Dict[AgentRole, np.ndarray]:
        env = self.env
        h, w = env.grid_size
        maps = {role: np.zeros((h, w), dtype=np.float32) for role in AgentRole}
        for agent in env.agents:
            if agent.type != AgentType.AGV:
                continue
            role = self.current_roles.get(agent.id, AgentRole.RETRIEVAL)
            if 0 <= agent.y < h and 0 <= agent.x < w:
                maps[role][agent.y, agent.x] += 1.0
        return maps

    def _min_goal_distance(self, x: int, y: int) -> float:
        """Manhattan distance to nearest goal."""
        env = self.env
        if not env.goals:
            return 0.0
        return min(abs(x - gx) + abs(y - gy) for (gx, gy) in env.goals)

class MissionStatus(Enum):
    """Status of a mission."""
    PENDING = auto()  # Mission assigned, not started
    IN_PROGRESS = auto()  # Agent moving to target
    AT_LOCATION = auto()  # Agent arrived at target
    EXECUTING = auto()  # Agent performing action (load/unload)
    COMPLETED = auto()  # Mission successfully completed
    FAILED = auto()  # Mission failed (timeout, blocked, etc.)
    CANCELLED = auto()  # Mission cancelled

@dataclass
class MissionTracker:
    mission: 'Mission'
    status: MissionStatus = MissionStatus.PENDING
    start_timestep: int = 0
    at_location_timestep: Optional[int] = None
    completion_timestep: Optional[int] = None

    # Snapshot of agent state at mission start
    initial_carrying: List[int] = field(default_factory=list)  # shelf IDs
    initial_delivered: List[int] = field(default_factory=list)  # shelf IDs

    # Tracking flags
    action_attempted: bool = False
    max_attempts: int = 10
    attempt_count: int = 0

    def is_timed_out(self, current_timestep: int, timeout: int = 200) -> bool:
        """Check if mission has timed out."""
        return (current_timestep - self.start_timestep) > timeout

class MissionCompletionDetector:
    def __init__(self):
        self.trackers: Dict[int, MissionTracker] = {}  # agent_id -> tracker

    def start_tracking(self, agent: 'Agent', mission: 'Mission', timestep: int):
        """Start tracking a mission for an agent."""
        tracker = MissionTracker(
            mission=mission,
            status=MissionStatus.PENDING,
            start_timestep=timestep,
            initial_carrying=[s.id for s in agent.carrying_shelves],
            initial_delivered=[s.id for s in agent.delivered_shelves] if hasattr(agent, 'delivered_shelves') else []
        )
        self.trackers[agent.id] = tracker

    def stop_tracking(self, agent: 'Agent'):
        """Stop tracking mission for an agent."""
        if agent.id in self.trackers:
            del self.trackers[agent.id]

    def is_tracking(self, agent: 'Agent') -> bool:
        """Check if we're tracking a mission for this agent."""
        return agent.id in self.trackers

    def get_tracker(self, agent: 'Agent') -> Optional[MissionTracker]:
        """Get the tracker for an agent."""
        return self.trackers.get(agent.id)

    def check_completion(
        self,
        agent: 'Agent',
        env: 'Warehouse',
        timestep: int
    ) -> Tuple[MissionStatus, bool]:
        tracker = self.trackers.get(agent.id)
        if tracker is None:
            return MissionStatus.PENDING, False
        mission = tracker.mission
        if tracker.is_timed_out(timestep):
            tracker.status = MissionStatus.FAILED
            return MissionStatus.FAILED, True
        at_location = (agent.x == mission.location_x and agent.y == mission.location_y)
        if at_location and tracker.status == MissionStatus.IN_PROGRESS:
            tracker.status = MissionStatus.AT_LOCATION
            tracker.at_location_timestep = timestep
        completed = False

        if mission.mission_type.name == 'PICKING':
            completed = self._check_pickup_complete(agent, tracker)
        elif mission.mission_type.name == 'RELAYING':
            completed = self._check_relay_complete(agent, tracker)
        elif mission.mission_type.name == 'DELIVERING':
            completed = self._check_delivery_complete(agent, tracker, env)
        elif mission.mission_type.name == 'RETURNING':
            completed = self._check_return_complete(agent, tracker)

        if completed:
            tracker.status = MissionStatus.COMPLETED
            tracker.completion_timestep = timestep

        return tracker.status, completed

    def _check_pickup_complete(self, agent: 'Agent', tracker: MissionTracker) -> bool:
        mission = tracker.mission
        if not (agent.x == mission.location_x and agent.y == mission.location_y):
            return False
        if mission.target_shelf is None:
            return False

        shelf_picked = mission.target_shelf in agent.carrying_shelves
        was_already_carrying = mission.target_shelf.id in tracker.initial_carrying
        return shelf_picked and not was_already_carrying

    def _check_relay_complete(self, agent: 'Agent', tracker: MissionTracker) -> bool:
        mission = tracker.mission
        if not (agent.x == mission.location_x and agent.y == mission.location_y):
            return False

        if mission.target_shelf is None:
            return False
        shelf_dropped = mission.target_shelf not in agent.carrying_shelves
        was_carrying = mission.target_shelf.id in tracker.initial_carrying
        return shelf_dropped and was_carrying

    def _check_delivery_complete(
        self,
        agent: 'Agent',
        tracker: MissionTracker,
        env: 'Warehouse'
    ) -> bool:
        mission = tracker.mission
        if not (agent.x == mission.location_x and agent.y == mission.location_y):
            return False
        at_goal = (agent.x, agent.y) in env.goals
        if not at_goal:
            return False
        if mission.target_shelf is None:
            return False
        shelf_delivered = mission.target_shelf in agent.delivered_shelves
        shelf_not_requested = mission.target_shelf not in env.request_queue
        was_already_delivered = mission.target_shelf.id in tracker.initial_delivered
        return (shelf_delivered or shelf_not_requested) and not was_already_delivered

    def _check_return_complete(self, agent: 'Agent', tracker: MissionTracker) -> bool:
        mission = tracker.mission
        if not (agent.x == mission.location_x and agent.y == mission.location_y):
            return False
        if mission.target_shelf is None:
            return False
        shelf_dropped = mission.target_shelf not in agent.carrying_shelves
        return shelf_dropped

class SectorRequestQueueManager:
    """
    Manages local request queues for each sector.

    Tracks:
    - Per-sector request queues with priority ordering
    - Relay chains for cross-sector transport
    - Sector workload metrics
    """

    def __init__(self, num_sectors: int, goal_sectors: Set[int]):
        self.num_sectors = num_sectors
        self.goal_sectors = goal_sectors

        self.global_request_map: Dict[int, SectorRequest] = {}
        self.relay_chains: Dict[int, List[int]] = {}
        self.sector_workload: Dict[int, float] = defaultdict(float)
        self.sector_queues: Dict[int, List[SectorRequest]] = {i: [] for i in range(num_sectors)}
        self.last_update_time = 0

    def update_request_queues(
        self,
        env: Warehouse,
        request_queue: List,
        current_time: int
    ) -> Dict[int, List[SectorRequest]]:
        """Update sector request queues based on current warehouse state."""
        self.sector_queues = {i: [] for i in range(self.num_sectors)}
        self.sector_workload.clear()

        carried_shelf_ids = {
            shelf.id
            for agent in env.agents
            for shelf in agent.carrying_shelves
        }

        self.relay_chains.clear()

        for shelf in request_queue:
            shelf_pos = np.array([[shelf.x, shelf.y]])
            shelf_sector = int(np.argmin(
                np.linalg.norm(shelf_pos - env.sector_centers, axis=1)
            ))

            priority = self._calculate_priority(shelf, env)

            goal_distances = [
                np.linalg.norm(shelf_pos - np.array([[g[0], g[1]]]))
                for g in env.goals
            ]
            min_goal_distance = min(goal_distances) if goal_distances else float('inf')

            target_sector = None
            is_relay = shelf_sector not in self.goal_sectors

            if shelf.id not in carried_shelf_ids:
                sector_req = SectorRequest(
                    shelf=shelf,
                    sector_id=shelf_sector,
                    request_time=current_time,
                    priority=priority,
                    is_relay_target=is_relay,
                    target_sector=target_sector,
                    distance_to_goal=min_goal_distance,
                    order_id=shelf.in_order.id if hasattr(shelf, 'in_order') and shelf.in_order else None
                )
                self.global_request_map[shelf.id] = sector_req
                self.sector_queues[shelf_sector].append(sector_req)

        for sector_id in self.sector_queues:
            self.sector_queues[sector_id].sort(
                key=lambda r: (r.priority.value, r.distance_to_goal, r.request_time)
            )
            self.sector_workload[sector_id] = self._calculate_sector_workload(
                self.sector_queues[sector_id]
            )

        self.last_update_time = current_time
        return dict(self.sector_queues)

    def _calculate_priority(self, shelf, env: Warehouse) -> RequestPriority:
        """Calculate priority for a shelf request."""
        if hasattr(shelf, 'in_order') and shelf.in_order:
            order = shelf.in_order

            if order.completion_rate > 0.75:
                return RequestPriority.URGENT
            elif order.completion_rate > 0.5:
                return RequestPriority.HIGH

            carried_shelves = {
                s for a in env.agents
                for s in a.carrying_shelves
            }
            unpicked_items = [
                item for item in order.items
                if item not in carried_shelves
            ]
            if len(unpicked_items) == 1 and shelf in unpicked_items:
                return RequestPriority.URGENT

        return RequestPriority.NORMAL

    def _calculate_sector_workload(self, requests: List[SectorRequest]) -> float:
        """Calculate workload score for a sector based on its requests."""
        if not requests:
            return 0.0

        workload = 0.0
        for req in requests:
            priority_weight = 4.0 - req.priority.value
            workload += priority_weight
            if req.is_relay_target:
                workload += 0.5
            age_factor = min((self.last_update_time - req.request_time) / 100.0, 2.0)
            workload += age_factor * 0.2

        return workload

    def get_sector_requests(
        self,
        sector_id: int,
        filter_relay: bool = False
    ) -> List[SectorRequest]:
        """Get requests for a sector, optionally filtering relay targets."""
        requests = self.sector_queues.get(sector_id, [])
        if filter_relay:
            return [r for r in requests if r.is_relay_target]
        return requests

    def get_sector_statistics(self) -> Dict[str, Any]:
        """Get statistics about sector request distribution."""
        stats = {
            'total_requests': len(self.global_request_map),
            'sectors_with_requests': sum(1 for q in self.sector_queues.values() if q),
            'relay_requests': sum(
                1 for r in self.global_request_map.values() if r.is_relay_target
            ),
            'sector_workloads': dict(self.sector_workload),
            'requests_per_sector': {s: len(reqs) for s, reqs in self.sector_queues.items()},
            'urgent_requests': sum(
                1 for r in self.global_request_map.values()
                if r.priority == RequestPriority.URGENT
            ),
            'goal_sector_requests': sum(
                len(self.sector_queues.get(s, []))
                for s in self.goal_sectors
            )
        }
        stats['non_goal_sector_requests'] = stats['total_requests'] - stats['goal_sector_requests']
        return stats

class SectorAwareHeuristicController:
    """
    Sector-aware heuristic controller with Quorum Role Switching (QRS).

    Uses QRS to dynamically assign roles to agents based on:
    - Local task demand (requested shelves, delivery needs, etc.)
    - Local role supply (nearby agents with same role)
    - Physical eligibility (load state)
    - Hysteresis to prevent oscillation
    """

    def __init__(
        self,
        low_battery_threshold: float = 30.0,
        critical_battery_threshold: float = 15.0,
        trainer: HeuristicTaskSelector = None,
        qrs_config: QRSConfig = None,
        latency_profiler=None,
    ):
        self.low_battery_threshold = low_battery_threshold
        self.critical_battery_threshold = critical_battery_threshold
        self.trainer = trainer
        self.latency_profiler = latency_profiler

        # QRS system
        self.qrs: Optional[QuorumRoleSwitching] = None
        self.qrs_config = qrs_config or QRSConfig()

        # Assignment tracking
        self.assigned_agvs: OrderedDict[Agent, Mission] = OrderedDict()
        self.assigned_pickers: OrderedDict[Agent, Mission] = OrderedDict()
        self.assigned_items: OrderedDict[int, Agent] = OrderedDict()
        self.reserved_loc: OrderedDict[int, Agent] = OrderedDict()

        # Picker-AGV claims
        self.local_claims: Dict[int, int] = {}

        # Sector management
        self.agent_sectors: Dict[int, int] = {}
        self.goal_sectors: Set[int] = set()
        self.completion_detector = MissionCompletionDetector()

    def process_agent_by_role(
        self,
        agent: 'Agent',
        env: 'Warehouse',
        timestep: int,
        queue_manager: 'SectorRequestQueueManager'
    ):
        """
        Process agent based on their QRS-assigned role with completion tracking.

        This method dispatches to role-specific processing functions that handle
        the complete mission lifecycle including completion detection and
        transitions to the next mission phase.
        """
        role = self.get_agent_role(agent)

        # Dispatch to role-specific processing with full completion handling
        # print(agent.id,role)
        if role == AgentRole.RETRIEVAL:
            self._process_retrieval_agent(agent, env, timestep, queue_manager)
        elif role == AgentRole.RELAY:
            self._process_relay_agent(agent, env, timestep, queue_manager)
        elif role == AgentRole.DELIVER:
            self._process_delivery_agent(agent, env, timestep, queue_manager)
        elif role == AgentRole.REALLOCATION:
            self._process_reallocation_agent(agent, env, timestep, queue_manager)

        # Consume explicit environment failure signals before assigning the
        # next phase.  This covers wrong-goal delivery attempts, occupied
        # relay/return cells, and stuck-path recovery.
        if agent in self.assigned_agvs and not agent.busy and getattr(agent, "failed_macro_action", False):
            failed_mission = self.assigned_agvs[agent]
            self._clear_failed_mission(agent, failed_mission)
            agent.failed_macro_action = False

        # After a macro-action completes, immediately advance to the next
        # executable phase.  This prevents picked shelves from remaining under
        # RETRIEVAL, delivered shelves from remaining under DELIVER, and failed
        # relay/return placements from reusing stale reservations.
        if agent not in self.assigned_agvs and not agent.busy:
            self._check_role_transition_and_assign(agent, env, timestep, queue_manager)

    def _refresh_qrs_role_for_idle_agent(
        self,
        env: 'Warehouse',
        agent: 'Agent',
    ) -> None:
        """Run QRS at the exact post-macro decision epoch.

        The regular role update skips busy/assigned agents.  After a pickup or
        delivery completes, the agent becomes idle inside process_agent_by_role();
        without this refresh, the next mission would be assigned from the old
        role and hysteresis would not govern the new multi-load choice.
        """
        if self.qrs is None or agent in self.assigned_agvs or agent.busy:
            return
        if hasattr(env, "_sync_agent_sectors"):
            env._sync_agent_sectors()
        task_demand_maps = self.qrs.build_task_demand_maps()
        role_occupancy_maps = self.qrs.build_role_occupancy_maps()
        self.qrs.update_role(agent, task_demand_maps, role_occupancy_maps)

    def _check_role_transition_and_assign(
        self,
        agent: 'Agent',
        env: 'Warehouse',
        timestep: int,
        queue_manager: 'SectorRequestQueueManager'
    ):
        """
        Assign a mission after QRS role selection.

        The current QRS role is tried first, so beta/u_min can affect the
        actual trajectory.  If that selected role cannot generate a concrete
        macro-action, fall back to a deterministic safe phase.
        """
        if hasattr(env, "_sync_agent_sectors"):
            env._sync_agent_sectors()

        # Refresh QRS after the just-completed macro-action so partial-load
        # agents can choose between staying in RETRIEVAL and switching to
        # RELAY/DELIVER/REALLOCATION using beta/u_min.
        self._refresh_qrs_role_for_idle_agent(env, agent)

        has_requested_shelf = agent.last_requested_shelf is not None
        has_unrequested_shelf = agent.last_unrequested_shelf is not None
        can_carry = agent.can_carry_more
        in_goal_sector = agent.sector_id in self.goal_sectors

        def try_role(role: AgentRole, reason: str) -> bool:
            assigned = False
            should_sync_role = reason != "qrs_selected"
            if role == AgentRole.RETRIEVAL and can_carry:
                if should_sync_role:
                    self._force_qrs_role(agent, role, reason=reason)
                assigned = self._assign_pickup_mission(agent, queue_manager, timestep)
            elif role == AgentRole.RELAY and has_requested_shelf:
                if should_sync_role:
                    self._force_qrs_role(agent, role, reason=reason)
                assigned = self._assign_relay_placement(agent, env, timestep)
            elif role == AgentRole.DELIVER and has_requested_shelf:
                if should_sync_role:
                    self._force_qrs_role(agent, role, reason=reason)
                assigned = self._assign_goal_mission(agent, env, timestep)
            elif role == AgentRole.REALLOCATION and has_unrequested_shelf:
                if should_sync_role:
                    self._force_qrs_role(agent, role, reason=reason)
                assigned = self._assign_return_mission(agent, env, queue_manager, timestep)

            if assigned and agent in self.assigned_agvs:
                self._start_tracking_if_needed(agent, timestep)
                return True
            return False

        selected_role = self.get_agent_role(agent)
        if try_role(selected_role, reason="qrs_selected"):
            return

        # Safe fallback order.  Requested shelves remain the priority, but when
        # near a goal we try delivery first; otherwise relay first.  This keeps
        # the environment executable without hiding which choices came from QRS.
        fallback_roles: List[AgentRole] = []
        if has_requested_shelf:
            if in_goal_sector:
                fallback_roles.extend([AgentRole.DELIVER, AgentRole.RELAY])
            else:
                fallback_roles.extend([AgentRole.RELAY, AgentRole.DELIVER])
        if has_unrequested_shelf:
            fallback_roles.append(AgentRole.REALLOCATION)
        if can_carry:
            fallback_roles.append(AgentRole.RETRIEVAL)

        seen: Set[AgentRole] = set()
        for role in fallback_roles:
            if role in seen or role == selected_role:
                continue
            seen.add(role)
            if try_role(role, reason="controller_phase_fallback"):
                return

    def _try_assign_mission(
        self,
        agent: 'Agent',
        role: 'AgentRole',
        env: 'Warehouse',
        timestep: int,
        queue_manager: 'SectorRequestQueueManager'
    ):
        """Try to assign a new mission based on agent's role and state."""

        # Check readiness conditions
        if agent.busy:
            return  # Still executing previous action

        if role.name == 'RETRIEVAL':
            if agent.can_carry_more:
                self._assign_pickup_mission(agent, queue_manager, timestep)

        elif role.name == 'RELAY':
            if agent.last_requested_shelf:
                self._assign_relay_placement(agent, env, timestep)

        elif role.name == 'DELIVER':
            if agent.last_requested_shelf:
                self._assign_goal_mission(agent, env, timestep)

        elif role.name == 'REALLOCATION':
            if agent.last_unrequested_shelf:
                self._assign_return_mission(agent, env, queue_manager, timestep)

    def _assign_mission_with_tracking(
        self,
        agent: 'Agent',
        mission: 'Mission',
        timestep: int
    ):
        """Assign a mission and start tracking it."""
        self.assigned_agvs[agent] = mission
        agent.mission_type = mission.mission_type
        self.completion_detector.start_tracking(agent, mission, timestep)

    def _build_outcome(
        self,
        agent: 'Agent',
        mission: 'Mission',
        status: MissionStatus
    ) -> dict:
        """Build outcome dictionary for reward computation."""
        return {
            'mission_type': mission.mission_type.name,
            'target_shelf': mission.target_shelf,
            'status': status.name,
            'success': status == MissionStatus.COMPLETED,
            'agent_x': agent.x,
            'agent_y': agent.y,
            'carrying_count': len(agent.carrying_shelves),
            'delivered_count': len(agent.delivered_shelves) if hasattr(agent, 'delivered_shelves') else 0
        }

    def _force_qrs_role(self, agent: Agent, role: AgentRole, reason: str = "controller_phase"):
        """Synchronize controller-side phase decisions with QRS state."""
        if self.qrs is not None:
            self.qrs.force_role(agent, role, reset_dwell=True, reason=reason)

    def _start_tracking_if_needed(self, agent: Agent, timestep: int):
        """Start completion tracking for a freshly assigned mission."""
        if agent in self.assigned_agvs and not self.completion_detector.is_tracking(agent):
            self.completion_detector.start_tracking(agent, self.assigned_agvs[agent], timestep)

    def initialize_sector_assignments(self, env: Warehouse, agents: List[Agent]):
        """Initialize agent sector and role assignments using QRS."""
        self.goal_sectors = env.goal_sectors if hasattr(env, 'goal_sectors') else set()
        self.reserved_loc = {
            mission.task_location_id: agent
            for agent, mission in self.assigned_agvs.items()
            if mission.task_location_id is not None
        }

        if hasattr(env, "_sync_agent_sectors"):
            env._sync_agent_sectors()

        # Initialize QRS system
        self.qrs = QuorumRoleSwitching(env, self.qrs_config)
        self.qrs.initialize_roles(agents)

        for agent in agents:
            self.agent_sectors[agent.id] = agent.sector_id


    def update_agent_roles(self, env: Warehouse, agents: List[Agent]):
        """Update all agent roles using QRS algorithm, optionally timed."""
        if self.qrs is None:
            return

        prof = getattr(self, "latency_profiler", None)

        if hasattr(env, "_sync_agent_sectors"):
            if prof is not None:
                prof.timed("qrs_sync_agent_sectors_inner", env._sync_agent_sectors)
            else:
                env._sync_agent_sectors()

        # Build density maps
        if prof is not None:
            task_demand_maps = prof.timed("qrs_build_task_demand_maps", self.qrs.build_task_demand_maps)
            role_occupancy_maps = prof.timed("qrs_build_role_occupancy_maps", self.qrs.build_role_occupancy_maps)
        else:
            task_demand_maps = self.qrs.build_task_demand_maps()
            role_occupancy_maps = self.qrs.build_role_occupancy_maps()

        # Update each idle AGV's role
        for agent in agents:
            if agent.type != AgentType.AGV:
                continue

            if agent not in self.assigned_agvs and not agent.busy:
                if prof is not None:
                    prof.timed("qrs_update_role_per_agent", self.qrs.update_role, agent, task_demand_maps, role_occupancy_maps)
                else:
                    self.qrs.update_role(agent, task_demand_maps, role_occupancy_maps)

    def get_agent_role(self, agent: Agent) -> AgentRole:
        """Get current QRS role for agent."""
        # if self.qrs is None:
        #     # Default based on sector
        #     if agent.sector_id in self.goal_sectors:
        #         return AgentRole.DELIVER
        #     return AgentRole.RETRIEVAL
        return self.qrs.get_role(agent)

    def get_policy_role_name(self, agent: Agent) -> str:
        """Get candidate-generator role name for agent."""
        role = self.get_agent_role(agent)
        return role.to_policy_role()

    # ==================== Mission Processing by Role ====================
    def _process_retrieval_agent(
        self,
        agent: 'Agent',
        env: 'Warehouse',
        timestep: int,
        queue_manager: 'SectorRequestQueueManager'
    ):
        """
        Process RETRIEVAL role with proper completion tracking.

        After completing pickup, the agent should transition to DELIVER or RELAY
        based on their location (goal sector vs non-goal sector).
        """
        # Case 1: No mission assigned - try to assign one
        if agent not in self.assigned_agvs:
            if not agent.busy and agent.can_carry_more:
                success = self._assign_pickup_mission(agent, queue_manager, timestep)
                if success:
                    # Start tracking the new mission
                    mission = self.assigned_agvs[agent]
                    self.completion_detector.start_tracking(agent, mission, timestep)
            return

        # Case 2: Has mission - check completion
        mission = self.assigned_agvs[agent]

        # Update at_location flag
        if agent.x == mission.location_x and agent.y == mission.location_y:
            mission.at_location = True

        # Check if pickup is complete
        if mission.mission_type.name == 'PICKING':
            pickup_done = (
                mission.at_location and
                mission.target_shelf in agent.carrying_shelves and
                not agent.busy  # Agent finished the action
            )

            if pickup_done:
                # Notify the selector that the macro-action terminated
                outcome = env.build_task_outcome(agent, mission, "PICKED")
                self.trainer.record_outcome(agent, outcome, done=env.is_done())

                # Clear current mission
                self._clear_mission(agent, mission)
                self.completion_detector.stop_tracking(agent)
                # print(f"The agent with ID: {agent.id}: {mission}")
                # IMPORTANT: After picking, transition to next phase
                # Don't just try more pickups - let _check_role_transition_and_assign handle it
                # This allows the agent to move to DELIVER or RELAY as needed
                return

    def _process_relay_agent(
        self,
        agent: 'Agent',
        env: 'Warehouse',
        timestep: int,
        queue_manager: 'SectorRequestQueueManager'
    ):
        """
        Process RELAY role with proper completion tracking.

        After completing relay, the agent should continue relaying if still
        has requested shelves, or transition based on state.
        """
        if agent not in self.assigned_agvs:
            if not agent.busy and agent.last_requested_shelf:
                success = self._assign_relay_placement(agent, env, timestep)
                if success and agent in self.assigned_agvs:
                    mission = self.assigned_agvs[agent]
                    self.completion_detector.start_tracking(agent, mission, timestep)
            return

        mission = self.assigned_agvs[agent]

        if self._mission_target_blocked(env, agent, mission):
            self._clear_failed_mission(agent, mission)
            return

        if agent.x == mission.location_x and agent.y == mission.location_y:
            mission.at_location = True

        if mission.mission_type.name == 'RELOCATING':
            relocation_done = (
                mission.at_location and
                not agent.busy
            )

            if relocation_done:
                outcome = env.build_task_outcome(agent, mission, "RELOCATED")
                outcome["changed_sector"] = True
                outcome["target_sector"] = getattr(mission, "target_sector", None)
                self.trainer.record_outcome(agent, outcome, done=env.is_done())
                self._clear_mission(agent, mission)
                self.completion_detector.stop_tracking(agent)
                return

        if mission.mission_type.name == 'RELAYING':
            relay_done = (
                mission.at_location and
                mission.target_shelf not in agent.carrying_shelves and
                not agent.busy
            )

            if relay_done:
                outcome = env.build_task_outcome(agent, mission, "RELAYED")
                self.trainer.record_outcome(agent, outcome, done=env.is_done())
                self._clear_mission(agent, mission)
                self.completion_detector.stop_tracking(agent)

                # After relay, let _check_role_transition_and_assign handle next phase
                return

    def _process_delivery_agent(
        self,
        agent: 'Agent',
        env: 'Warehouse',
        timestep: int,
        queue_manager: 'SectorRequestQueueManager'
    ):
        """
        Process DELIVER role with proper completion tracking.

        After completing delivery, check for remaining shelves to deliver
        or transition to return/pickup based on state.
        """
        if agent not in self.assigned_agvs:
            if not agent.busy and agent.last_requested_shelf:
                success = self._assign_goal_mission(agent, env, timestep)
                if success and agent in self.assigned_agvs:
                    mission = self.assigned_agvs[agent]
                    self.completion_detector.start_tracking(agent, mission, timestep)
            return

        mission = self.assigned_agvs[agent]

        if agent.x == mission.location_x and agent.y == mission.location_y:
            mission.at_location = True

        if mission.mission_type.name == 'DELIVERING':
            # Delivery completion: at goal AND shelf in delivered list
            delivery_done = (
                mission.at_location and
                (agent.x, agent.y) in env.goals and
                mission.target_shelf in agent.delivered_shelves
            )

            if delivery_done:
                outcome = env.build_task_outcome(agent, mission, "DELIVERED")
                self.trainer.record_outcome(agent, outcome, done=env.is_done())
                self._clear_mission(agent, mission)
                self.completion_detector.stop_tracking(agent)

                # After delivery, let _check_role_transition_and_assign handle next phase
                # This allows proper handling of remaining shelves or return to pickup
                return

    def _process_reallocation_agent(
        self,
        agent: 'Agent',
        env: 'Warehouse',
        timestep: int,
        queue_manager: 'SectorRequestQueueManager'
    ):
        """
        Process REALLOCATION role with proper completion tracking.

        After completing return, check for more shelves to return
        or transition to pickup based on state.
        """
        if agent not in self.assigned_agvs:
            if not agent.busy and agent.last_unrequested_shelf:
                success = self._assign_return_mission(agent, env, queue_manager, timestep)
                if success and agent in self.assigned_agvs:
                    mission = self.assigned_agvs[agent]
                    self.completion_detector.start_tracking(agent, mission, timestep)
            return

        mission = self.assigned_agvs[agent]

        if self._mission_target_blocked(env, agent, mission):
            self._clear_failed_mission(agent, mission)
            return

        if agent.x == mission.location_x and agent.y == mission.location_y:
            mission.at_location = True

        if mission.mission_type.name == 'RETURNING':
            return_done = (
                mission.at_location and
                mission.target_shelf not in agent.carrying_shelves and
                not agent.busy
            )

            if return_done:
                outcome = env.build_task_outcome(agent, mission, "RETURNED")
                self.trainer.record_outcome(agent, outcome, done=env.is_done())
                self._clear_mission(agent, mission)
                self.completion_detector.stop_tracking(agent)

                # After return, let _check_role_transition_and_assign handle next phase
                return

    def _process_relay_agent_with_swap_detection(
        self,
        agent: 'Agent',
        env: 'Warehouse',
        timestep: int,
        queue_manager: 'SectorRequestQueueManager'
    ):
        """Process RELAY with swap detection."""
        if agent not in self.assigned_agvs:
            if not agent.busy and agent.last_requested_shelf:
                self._assign_relay_placement(agent, env, timestep)
            return

        mission = self.assigned_agvs[agent]

        if (agent.x == mission.location_x) and (agent.y == mission.location_y):
            mission.at_location = True

        if mission.mission_type == MissionType.RELAYING:
            # Check if mission target shelf was dropped
            shelf_dropped = mission.target_shelf not in agent.carrying_shelves
            action_finished = not agent.busy

            if mission.at_location and shelf_dropped and action_finished:
                # Detect if a swap occurred (agent picked up a different shelf)
                # Compare current carrying to what we expected
                swap_occurred = False
                new_shelf = None

                for shelf in agent.carrying_shelves:
                    if shelf != mission.target_shelf:
                        # Agent is carrying a shelf that wasn't the mission target
                        # This means a swap happened
                        swap_occurred = True
                        new_shelf = shelf
                        break

                # Build outcome with swap info
                outcome = env.build_task_outcome(agent, mission, "RELAYED")
                outcome['swap_occurred'] = swap_occurred
                outcome['swapped_shelf'] = new_shelf

                self.trainer.record_outcome(agent, outcome, done=env.is_done())

                # Continue with next mission
                if agent.last_requested_shelf:
                    self._assign_relay_placement(agent, env, timestep)
                    return

                self._clear_mission(agent, mission)

    # ==================== Mission Assignment ====================

    def _assign_pickup_mission(
        self,
        agent: Agent,
        queue_manager: SectorRequestQueueManager,
        timestep: int
    ) -> bool:


        action_type, action_data = self.trainer.request_decision(
            role="pickup",
            agent=agent,
            controller=self,
            allow_sector_change=False
        )

        if action_type is None:
            return False

        env = self.trainer.env

        if action_type == "candidate":
            x, y, shelf = action_data
            if shelf is None:
                return False

            loc_id = self._get_location_id(env, x, y)
            if loc_id is None:
                return False

            mission = Mission(
                mission_type=MissionType.PICKING,
                task_location_id=loc_id,
                location_x=x,
                location_y=y,
                target_shelf=shelf,
                assigned_order=shelf.in_order if hasattr(shelf, 'in_order') else None
            )

            agent.mission_type = MissionType.PICKING
            self.assigned_agvs[agent] = mission
            self.assigned_items[shelf.id] = agent
            self._release_reserved_location(loc_id, agent)
            self.reserved_loc[loc_id] = agent

            sector_id = agent.sector_id
            if sector_id in queue_manager.sector_queues:
                queue_manager.sector_queues[sector_id] = [
                    r for r in queue_manager.sector_queues[sector_id]
                    if r.shelf != shelf
                ]

            return True

        elif action_type == "sector":
            direction, target_sector = action_data
            if target_sector is None:
                return False

            self._assign_relocation_mission(agent, env, target_sector, timestep)
            return True

        return False

    def _assign_relay_placement(
        self,
        agent: Agent,
        env: Warehouse,
        timestep: int
    ) -> bool:
        """Assign relay placement mission via heuristic candidate selection."""
        action_type, action_data = self.trainer.request_decision(
            role="relay",
            agent=agent,
            controller=self,
            allow_sector_change=True
        )

        if action_type is None:
            return False

        if action_type == "candidate":
            x, y, _ = action_data

            loc_id = self._get_location_id(env, x, y)
            if loc_id is None:
                return False

            target_shelf = agent.last_requested_shelf
            if target_shelf is None:
                return False
            if not self._is_placement_cell_available(env, x, y, loc_id, agent):
                return False

            mission = Mission(
                mission_type=MissionType.RELAYING,
                task_location_id=loc_id,
                location_x=x,
                location_y=y,
                target_shelf=target_shelf
            )

            agent.mission_type = MissionType.RELAYING
            self._release_agent_reservations(agent)
            self.assigned_agvs[agent] = mission
            self.reserved_loc[loc_id] = agent
            return True

        elif action_type == "sector":
            direction, target_sector = action_data
            if target_sector is None:
                return False

            self._assign_relocation_mission(agent, env, target_sector, timestep)
            return True

        return False

    def _assign_goal_mission(
        self,
        agent: Agent,
        env: Warehouse,
        timestep: int
    ) -> bool:
        """Assign goal selection mission via heuristic candidate selection."""
        action_type, action_data = self.trainer.request_decision(
            role="goal",
            agent=agent,
            controller=self,
            allow_sector_change=False
        )

        if action_type is None:
            return False

        if action_type == "candidate":
            x, y, _ = action_data

            loc_id = self._get_location_id(env, x, y)
            if loc_id is None:
                return False
            if not self._goal_matches_target_shelf(env, agent, x, y):
                return False

            mission = Mission(
                mission_type=MissionType.DELIVERING,
                task_location_id=loc_id,
                location_x=x,
                location_y=y,
                target_shelf=agent.last_requested_shelf
            )

            agent.mission_type = MissionType.DELIVERING
            self.assigned_agvs[agent] = mission
            return True

        return False

    def _assign_return_mission(
        self,
        agent: Agent,
        env: Warehouse,
        queue_manager: SectorRequestQueueManager,
        timestep: int
    ) -> bool:
        """Assign return mission via heuristic candidate selection."""
        action_type, action_data = self.trainer.request_decision(
            role="return",
            agent=agent,
            controller=self,
            allow_sector_change=False
        )

        if action_type is None:
            return False

        if action_type == "candidate":
            x, y, _ = action_data

            loc_id = self._get_location_id(env, x, y)
            if loc_id is None:
                return False

            target_shelf = agent.last_unrequested_shelf
            if target_shelf is None:
                return False
            if not self._is_placement_cell_available(env, x, y, loc_id, agent):
                return False

            mission = Mission(
                mission_type=MissionType.RETURNING,
                task_location_id=loc_id,
                location_x=x,
                location_y=y,
                target_shelf=target_shelf
            )

            agent.mission_type = MissionType.RETURNING
            self._release_agent_reservations(agent)
            self.assigned_agvs[agent] = mission
            self.reserved_loc[loc_id] = agent
            return True

        return False

    def _assign_relocation_mission(
        self,
        agent: Agent,
        env: Warehouse,
        target_sector: int,
        timestep: int
    ):
        """Assign sector relocation mission."""
        center = env.sector_centers[target_sector]
        tx, ty = int(center[0]), int(center[1])
        if hasattr(env, "_nearest_sector_cell"):
            tx, ty = env._nearest_sector_cell(target_sector, (tx, ty))

        loc_id = self._get_location_id(env, tx, ty)
        if loc_id is None:
            return False

        mission = Mission(
            mission_type=MissionType.RELOCATING,
            task_location_id=loc_id,
            location_x=tx,
            location_y=ty,
            target_shelf=None,
            target_sector=target_sector
        )

        # Do not update agent.sector_id here; it reflects physical location
        # and is synchronized from env._sync_agent_sectors().
        agent.mission_type = MissionType.RELOCATING
        self._release_agent_reservations(agent)
        self.assigned_agvs[agent] = mission
        return True

    # ==================== Helper Methods ====================

    def _goal_matches_target_shelf(
        self,
        env: Warehouse,
        agent: Agent,
        x: int,
        y: int,
    ) -> bool:
        """True when (x, y) can serve the AGV's current requested shelf."""
        target_shelf = agent.last_requested_shelf
        if target_shelf is None:
            return False
        if (x, y) not in env.goals:
            return False
        if not getattr(env, "enforce_assigned_goal", False):
            return True
        order = getattr(target_shelf, "in_order", None)
        if order is None or target_shelf not in getattr(order, "items", []):
            return True
        idx = order.items.index(target_shelf)
        return (x, y) == order.goal_locations[idx]

    def _is_placement_cell_available(
        self,
        env: Warehouse,
        x: int,
        y: int,
        loc_id: Optional[int],
        agent: Agent,
    ) -> bool:
        """True when relay/return can place a shelf at (x, y) without swap."""
        if loc_id is None:
            return False
        if not (0 <= y < env.grid.shape[1] and 0 <= x < env.grid.shape[2]):
            return False
        if env._is_highway(x, y):
            return False
        if int(env.grid[CollisionLayers.SHELVES, y, x]) != 0:
            return False
        agv_id = int(env.grid[CollisionLayers.AGVS, y, x])
        picker_id = int(env.grid[CollisionLayers.PICKERS, y, x])
        if agv_id > 0 and agv_id != agent.id:
            return False
        if picker_id > 0 and picker_id != agent.id:
            return False
        holder = self.reserved_loc.get(loc_id)
        if holder is not None and holder != agent:
            return False
        return True

    def _mission_target_blocked(
        self,
        env: Warehouse,
        agent: Agent,
        mission: Mission,
    ) -> bool:
        """Detect stale relay/return placement missions under no-swap rules."""
        if mission.mission_type not in (MissionType.RELAYING, MissionType.RETURNING):
            return False
        target_shelf = mission.target_shelf
        if target_shelf is None or target_shelf not in agent.carrying_shelves:
            return False
        loc_id = mission.task_location_id
        return not self._is_placement_cell_available(
            env,
            int(mission.location_x),
            int(mission.location_y),
            loc_id,
            agent,
        )

    def _clear_failed_mission(self, agent: Agent, mission: Mission):
        """Clear a failed/stale mission and release tracking state."""
        self._clear_mission(agent, mission)
        self.completion_detector.stop_tracking(agent)
        agent.busy = False
        agent.action_completed = False
        agent.failed_macro_action = False
        agent.path = []
        agent.current_path = []
        agent.target = 0

    def _release_agent_reservations(self, agent: Agent):
        """Remove all location reservations held by this agent."""
        for loc_id, holder in list(self.reserved_loc.items()):
            if holder == agent:
                del self.reserved_loc[loc_id]

    def _clear_mission(self, agent: Agent, mission: Mission):
        """Clear agent's current mission."""
        if agent in self.assigned_agvs:
            del self.assigned_agvs[agent]

        if mission.target_shelf and mission.target_shelf.id in self.assigned_items:
            del self.assigned_items[mission.target_shelf.id]

        if mission.task_location_id in self.reserved_loc:
            if self.reserved_loc[mission.task_location_id] == agent:
                del self.reserved_loc[mission.task_location_id]
        self._release_agent_reservations(agent)

        agent.mission_type = None

    def _get_location_id(self, env: Warehouse, x: int, y: int) -> Optional[int]:
        """Get location ID from coordinates."""
        coords_to_id = {v: k for k, v in env.action_id_to_coords_map.items()}
        return coords_to_id.get((y, x))

    def _release_reserved_location(self, loc_id: int, agent: Agent):
        """Release previously reserved location if held by this agent."""
        if loc_id in self.reserved_loc:
            if self.reserved_loc[loc_id] == agent:
                del self.reserved_loc[loc_id]

    def _is_return_target_valid(self, env: Warehouse, mission: Mission) -> bool:
        """Backward-compatible wrapper for return/relay placement validity."""
        loc_id = mission.task_location_id
        return self._is_placement_cell_available(
            env,
            int(mission.location_x),
            int(mission.location_y),
            loc_id,
            self.reserved_loc.get(loc_id),
        )

    def get_agent_action(self, agent: Agent) -> int:
        if agent not in self.assigned_agvs:
            return 0

        mission = self.assigned_agvs[agent]

        # If agent is already busy, let it continue its path
        if agent.busy:
            return 0

        # Return the task location ID to trigger pathfinding
        task_loc_id = mission.task_location_id
        if task_loc_id is None or task_loc_id == 0:
            return 0

        return task_loc_id

    def assign_local_sector_pickers(
        self,
        env: Warehouse,
        pickers: List[Agent],
        agvs: List[Agent],
        timestep: int
    ) -> Dict[Agent, int]:
        """Assign pickers to assist AGVs within their sectors."""
        picker_actions = {}

        for picker in pickers:
            if picker.type != AgentType.PICKER:
                continue

            picker_sector = picker.sector_id

            # Find AGVs in same sector needing assistance
            for agv in agvs:
                if agv.sector_id != picker_sector:
                    continue
                if agv not in self.assigned_agvs:
                    continue

                mission = self.assigned_agvs[agv]
                if mission.mission_type == MissionType.PICKING:
                    # Check if picker can assist
                    if abs(picker.x - agv.x) <= 1 and abs(picker.y - agv.y) <= 1:
                        picker_actions[picker] = 0  # Assist action
                        break

        return picker_actions

    def update_picker_missions(self, env: Warehouse):
        """Update picker mission states."""
        pass  # Placeholder for picker mission management


    def detect_action_outcome(
        agent: 'Agent',
        mission: 'Mission',
        prev_carrying_ids: set,  # Set of shelf IDs before action
        prev_delivered_ids: set  # Set of shelf IDs before action
    ) -> dict:
        """
        Detect what action occurred by comparing before/after state.

        Call this after action execution to determine:
        - Was a shelf picked up?
        - Was a shelf dropped?
        - Was a swap performed?
        - Was a delivery made?

        Usage:
            # Before action
            prev_carrying = {s.id for s in agent.carrying_shelves}
            prev_delivered = {s.id for s in agent.delivered_shelves}

            # ... action executes ...

            # After action
            outcome = detect_action_outcome(agent, mission, prev_carrying, prev_delivered)
        """
        current_carrying = {s.id for s in agent.carrying_shelves}
        current_delivered = {s.id for s in agent.delivered_shelves}

        # Shelves picked up (now carrying but weren't before)
        picked_up = current_carrying - prev_carrying_ids

        # Shelves dropped (were carrying but not anymore)
        dropped = prev_carrying_ids - current_carrying

        # Shelves delivered (now in delivered but weren't before)
        delivered = current_delivered - prev_delivered_ids

        # Determine action type
        action_type = "NONE"
        if picked_up and not dropped:
            action_type = "LOAD"
        elif dropped and not picked_up:
            action_type = "UNLOAD"
        elif dropped and picked_up:
            action_type = "SWAP"
        elif delivered:
            action_type = "DELIVERY"

        return {
            'action_type': action_type,
            'picked_up': list(picked_up),
            'dropped': list(dropped),
            'delivered': list(delivered),
            'success': action_type != "NONE",
            'agent_busy': agent.busy,
            'action_completed': agent.action_completed
        }


@dataclass
class EvaluationMetrics:
    """
    Evaluation metrics for comparing methods.
    Metrics:
    - OCR: Order Completion Rate (%)
    - ACT: Average Completion Time (timesteps)
    - TPT: Throughput (items per 100 timesteps)
    - CI: Episode-mean sector congestion, mean_t mean_i zeta_i(t). Lower is better.
    """
    order_completion_rate: float
    average_completion_time: float
    throughput: float
    congestion_index: float

    # Raw counts
    total_orders: int = 0
    completed_orders: int = 0
    total_items: int = 0
    completed_items: int = 0
    episode_length: int = 0

    # Additional tracking
    total_return: float = 0.0
    per_agent_returns: np.ndarray = field(default_factory=lambda: np.array([]))

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            'OCR': self.order_completion_rate,
            'ACT': self.average_completion_time,
            'TPT': self.throughput,
            'CI': self.congestion_index,
            'total_orders': self.total_orders,
            'completed_orders': self.completed_orders,
            'total_items': self.total_items,
            'completed_items': self.completed_items,
            'episode_length': self.episode_length,
            'total_return': self.total_return,
        }

@dataclass
class EpisodeResult:
    """
    Complete results from a single episode.

    Contains raw rewards, metrics, and training information.
    """
    # Core results
    metrics: EvaluationMetrics
    all_infos: List[Dict]

    # Raw reward tracking
    step_rewards: List[np.ndarray]  # Per-step rewards for all agents
    cumulative_rewards: np.ndarray  # Cumulative per-agent rewards
    global_return: float  # Total episode return

    # Role distribution over time
    role_distribution_history: List[Dict[str, int]] = field(default_factory=list)

    # Training info (if available)
    loss_info: Optional[Dict] = None

    def get_raw_rewards(self) -> Dict[str, Any]:
        """Get raw reward values for analysis."""
        step_rewards_array = np.array(self.step_rewards) if self.step_rewards else np.array([])
        return {
            'step_rewards': step_rewards_array,  # Shape: (timesteps, num_agents)
            'cumulative_rewards': self.cumulative_rewards,
            'global_return': self.global_return,
            'mean_reward_per_step': np.mean(step_rewards_array) if len(step_rewards_array) > 0 else 0.0,
            'std_reward_per_step': np.std(step_rewards_array) if len(step_rewards_array) > 0 else 0.0,
            'max_agent_return': np.max(self.cumulative_rewards) if len(self.cumulative_rewards) > 0 else 0.0,
            'min_agent_return': np.min(self.cumulative_rewards) if len(self.cumulative_rewards) > 0 else 0.0,
        }

def compute_evaluation_metrics(
    env: Warehouse,
    infos: List[Dict],
    episode_length: int,
    step_rewards: List[np.ndarray] = None,
    cumulative_rewards: np.ndarray = None,
    global_return: float = 0.0
) -> EvaluationMetrics:
    """
    Compute evaluation metrics from episode data.

    Args:
        env: Warehouse environment
        infos: List of info dicts from episode
        episode_length: Number of timesteps
        step_rewards: Optional list of per-step rewards
        cumulative_rewards: Optional cumulative per-agent rewards
        global_return: Optional total episode return

    Returns:
        EvaluationMetrics dataclass with computed values
    """
    # ==================== Order Completion Rate (OCR) ====================
    # Ratio of completed orders to total orders generated.  Prefer the
    # authoritative counter because active orders can legitimately be empty.
    active_orders = list(getattr(env, 'orders', []) or [])
    completed_orders = list(getattr(env, 'completed_orders', []) or [])

    num_completed = len(completed_orders)
    total_orders = int(getattr(env, 'order_counter', len(active_orders) + num_completed))
    if total_orders <= 0:
        total_orders = len(active_orders) + num_completed
    ocr = (num_completed / total_orders) * 100 if total_orders > 0 else 0.0

    # ==================== Average Completion Time (ACT) ====================
    # Mean latency from order creation to completion
    completion_times = []
    for order in completed_orders:
        completion_times.append(order.order_completed - order.order_placed)

    act = float(np.mean(completion_times)) if completion_times else 0.0

    # ==================== Throughput (TPT) ====================
    # Items completed per 100 timesteps.
    total_items_completed = sum(len(getattr(o, 'items', []) or []) for o in completed_orders)
    tpt = (total_items_completed / episode_length) * 100 if episode_length > 0 else 0.0
    # tpt_items = (total_items_completed / episode_length) * 100 if episode_length > 0 else 0.0
    # ==================== Congestion Index (CI) ====================
    # Paper metric: episode-mean sector congestion, mean_t mean_i zeta_i(t).
    # Lower is better.  Goal-location imbalance is reported separately by
    # env.get_episode_congestion_stats() as CI_goal_std / CI_goal_sector_std.
    episode_stats=env.get_episode_congestion_stats()
    ci = episode_stats['CI']

    # ==================== Count total items ====================
    total_items = 0
    for order in getattr(env, 'orders', [])+getattr(env, 'completed_orders', []):
        items = getattr(order, 'items', [])
        total_items += len(items) if items else 1

    return EvaluationMetrics(
        order_completion_rate=ocr,
        average_completion_time=act,
        throughput=tpt,
        congestion_index=ci,
        total_orders=total_orders,
        completed_orders=num_completed,
        total_items=total_items,
        completed_items=total_items_completed,
        episode_length=episode_length,
        total_return=global_return,
        per_agent_returns=cumulative_rewards if cumulative_rewards is not None else np.array([])
    )


def aggregate_metrics(metrics_list: List[EvaluationMetrics]) -> Dict[str, Any]:

    if not metrics_list:
        return {}

    return {
        'OCR_mean': np.mean([m.order_completion_rate for m in metrics_list]),
        'OCR_std': np.std([m.order_completion_rate for m in metrics_list]),
        'ACT_mean': np.mean([m.average_completion_time for m in metrics_list]),
        'ACT_std': np.std([m.average_completion_time for m in metrics_list]),
        'TPT_mean': np.mean([m.throughput for m in metrics_list]),
        'TPT_std': np.std([m.throughput for m in metrics_list]),
        'CI_mean': np.mean([m.congestion_index for m in metrics_list]),
        'CI_std': np.std([m.congestion_index for m in metrics_list]),
        'return_mean': np.mean([m.total_return for m in metrics_list]),
        'return_std': np.std([m.total_return for m in metrics_list]),
        'completed_orders_mean': np.mean([m.completed_orders for m in metrics_list]),
        'completed_orders_std': np.std([m.completed_orders for m in metrics_list]),
        'completed_items_mean': np.mean([m.completed_items for m in metrics_list]),
        'completed_items_std': np.std([m.completed_items for m in metrics_list]),
        'num_episodes': len(metrics_list),
    }
