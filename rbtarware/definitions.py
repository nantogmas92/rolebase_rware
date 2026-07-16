import time
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import List, Tuple, Optional

import numpy as np


class AgentType(Enum):
    AGV = 0
    PICKER = 1
    AGENT = 2

class Action(Enum):
    NOOP = 0
    LEFT = 1
    RIGHT = 2
    FORWARD = 3
    TOGGLE_LOAD = 4
    SWAP_SHELF = -1


class Direction(Enum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    UP_LEFT = 4
    UP_RIGHT = 5
    DOWN_LEFT = 6
    DOWN_RIGHT = 7

# Δx, Δy → Direction
direction_to_enum = {
    (0, -1):  Direction.UP,
    (0, 1):   Direction.DOWN,
    (-1, 0):  Direction.LEFT,
    (1, 0):   Direction.RIGHT,
    (-1, -1): Direction.UP_LEFT,
    (1, -1):  Direction.UP_RIGHT,
    (-1, 1):  Direction.DOWN_LEFT,
    (1, 1):   Direction.DOWN_RIGHT,
}

# Reverse mapping for convenience
enum_to_direction = {v: k for k, v in direction_to_enum.items()}


class RewardType(Enum):
    GLOBAL = 0
    INDIVIDUAL = 1
    TWO_STAGE = 2

class CollisionLayers(IntEnum):
    AGVS = 0
    PICKERS = 1
    SHELVES = 2
    CARRIED_SHELVES = 3

class OrderStatus(Enum):
    PENDING = 0
    IN_PROGRESS = 1
    COMPLETED = 2

class MissionType(Enum):
    PICKING = 1
    RETURNING = 2
    DELIVERING = 3
    CHARGING = 4
    RELAYING = 5
    RELOCATING = 6

class TaskStatus(Enum):
    ASSIGNED=1
    PICKED=2
    DELIVERED= 3
    RELAYED=4
    COMPLETED=5

class RequestPriority(Enum):
    """Priority levels for requests"""
    URGENT = 1  # Orders near completion or critical
    HIGH = 2  # High-priority orders
    NORMAL = 3  # Standard requests
    LOW = 4  # Can be delayed

@dataclass
class _EpochState:
    V_pot_start: float = 0.0
    t_start:     int   = 0
    role:        str   = ""

@dataclass
class Order:
    """Represents an order with items and their goal locations"""
    id: int
    items: List['Shelf']  # List of shelf items in the order
    goal_locations: List[Tuple[int, int]]  # Assigned goal locations for each item
    order_excute_history: List[Tuple[int, int]] = field(default_factory=list)  # (agentid, item_id)
    status: OrderStatus = OrderStatus.PENDING
    items_picked: int = 0
    items_delivered: int = 0
    paid_bonus=False
    order_placed: int = 0
    order_completed: int =0

    @property
    def items_remaining(self) -> int:
        return len(self.items) - self.items_delivered

    @property
    def completion_rate(self) -> float:
        if len(self.items) == 0:
            return 1.0
        return self.items_delivered / len(self.items)

@dataclass
class Mission:
    mission_type: MissionType
    task_location_id: int
    location_x: int
    location_y: int
    at_location: bool = False
    target_shelf: Optional['Shelf'] = None
    assigned_order: Optional['Order'] = None
    target_sector: Optional[int] = None
    assigned_time = time.time()
    completion_time = time.time()


@dataclass
class TaskAssignment:
    task_id: int
    agv_idx: int
    picker_idx: Optional[int]
    task_location_id: Optional[int]
    task_goal_location_id: Optional[int]
    target_shelf: Optional['Shelf']
    assigned_step: int
    status: Enum
    order_id: Optional[int]
    required_capability: int
    goal_location: Tuple[int, int]
    location_x: Optional[int]
    location_y: Optional[int]
    priority: float = 1.0
    completion_time: Optional[int] = None
    battery_consumed: float = 0.0
    mission_type: MissionType = MissionType.PICKING
    source_sector: int = 0
    target_sector: int = 0
    at_location=False
SECTOR_H, SECTOR_W = 16, 16
@dataclass
class Experience:
    state: np.ndarray           # (C,H,W)
    mask: np.ndarray            # (H*W,)  1=valid,0 invalid
    action: int
    reward: float
    done: int                   # 0 or 1
    log_prob: float
    value: float

@dataclass
class CTDEExperience:
    actor_name: str                 # which local actor was used ("pickup","relay","goal"...)
    state_local: np.ndarray         # (C,H,W)
    mask_local: np.ndarray          # (H*W,)
    node_features: np.ndarray       # (N,F)
    adj: np.ndarray                 # (N,N)
    action: int
    reward: float
    done: int                       # 0 or 1
    log_prob: float
    value: float
    border_feats: np.ndarray
    # V(global_state) at selection time

@dataclass
class TempGoal:
    x: int
    y: int

@dataclass
class SectorRequest:
    """Represents a shelf request with sector-specific metadata"""
    shelf: 'Shelf'
    sector_id: int
    request_time: int
    priority: RequestPriority = RequestPriority.NORMAL
    assigned_agent: Optional['Agent'] = None
    is_relay_target: bool = False  # True if this needs to be relayed to another sector
    target_sector: Optional[int] = None  # Target sector for relay
    distance_to_goal: float = 0.0
    order_id: Optional[int] = None

    def __hash__(self):
        return hash(self.shelf.id)

    def __eq__(self, other):
        if isinstance(other, SectorRequest):
            return self.shelf.id == other.shelf.id
        return False


@dataclass
class RewardConfig:
    # top-level weights
    w_local: float = 1.0
    w_global: float = 0.7
    w_order: float = 2.0
    w_multiload: float = 1.5
    w_adv: float = 0.5

    # motion/idle aren’t charged here (path planner handles micro-steps)

    # local (actor-specific)
    r_pick_req: float = 1.0
    r_pick_prob: float = 0.5
    r_pick_incap: float = -1.0  # picking when full or invalid
    r_relay_filo: float = 1.0
    r_relay_prob: float = 1.2
    r_relay_far_goal: float = -0.5
    r_goal_low_cong: float = 1.0
    r_goal_goal_closer: float = 1.2
    r_goal_future_saving: float = 0.5

    # order progress
    r_order_final_item: float = 3.0
    r_order_high_remaining: float = 2.0
    r_order_close_to_complete: float = 1.0
    c_lateness: float = 0.02  # per-step age penalty at delivery accounting

    # multi-load
    r_load_ratio: float = 1.0
    r_batch_synergy: float = 1.0
    cap_decay_beta: float = 2.0

    # critic-shaping (potential)
    gamma: float = 0.99
    wD: float = 1.0
    wW: float = 0.1
    wB: float = 1.0
    wC: float = 1.0

    # pickup
    r_pick_compat_bonus   = 0.1     # + if was_compatible=True
    r_pick_fast_bonus     = 0.2     # scales with _inv_time_bonus(mission_completion, t_ref_pick)
    t_ref_pick            = 30.0    # seconds or steps
     # relay
    r_relay_done       = 0.1     # small base bonus if relay done
    r_relay_fast_bonus    = 0.15
    r_relay_goal_close    = 0.1     # reward for being closer to goal (uses distance_to_goal)
    t_ref_relay           = 20.0

    # returned
    r_return_done         = 0.1
    r_return_prob         = 0.05
    r_return_far_goal     = -0.05   # likely a penalty if returning far from goals
    r_return_fast_bonus   = 0.15
    r_return_goal_close   = 0.1
    t_ref_return          = 20.0
    r_delivery_base       = 1.0   # base delivery reward
    w_delivery_priority   = 1.0   # scales by item priority
    w_order_speed         = 0.25  # scales with _inv_time_bonus(order_completion, t_ref_order)
    t_ref_order           = 120.0

