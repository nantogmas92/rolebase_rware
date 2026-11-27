
from __future__ import annotations

import math
import random
import os
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from typing import Dict, List, Optional, Set, Tuple, Any
import numpy as np


try:
    from rbtarware.definitions import (
        AgentType, Order, OrderStatus, RewardType
    )
    from rbtarware.warehouse import Warehouse, Agent
    _TARWARE_AVAILABLE = True
except ImportError:           # allow standalone inspection
    _TARWARE_AVAILABLE = False


# =============================================================================
#  ENUMERATIONS
# =============================================================================

class ArrivalPattern(Enum):
    """Order arrival scheduling policy."""
    FRONT_LOADED = auto()   # 75 % in first 60 % of episode (paper default)
    UNIFORM      = auto()   # spread evenly throughout
    BURSTY       = auto()   # arrival waves with shifting hotzones


class HotzoneMode(Enum):
    """Demand hotzone dynamics."""
    STATIC   = auto()       # hotzones fixed for the full episode
    SHIFTING = auto()       # hotzones migrate at regular intervals


class CarryMode(Enum):
    """Agent load capacity strategy."""
    SINGLE = auto()         # each AGV carries exactly 1 shelf
    MULTI  = auto()         # each AGV may carry up to load_capacity shelves

ORDER_SIZE_WEIGHTS: Dict[int, float] = {
    # Paper/default distribution: 70/15/10/3/2 % for 1--5 items.
    1: 0.70,
    2: 0.15,
    3: 0.10,
    4: 0.03,
    5: 0.02,
}

_ORDER_SIZE_POPULATION = []
_ORDER_SIZE_CUMPROB    = []
for _n, _w in ORDER_SIZE_WEIGHTS.items():
    _ORDER_SIZE_POPULATION.append(_n)
    _ORDER_SIZE_CUMPROB.append(_w)


def sample_order_size(rng: np.random.Generator) -> int:
    """Draw an order-item count from the paper's distribution."""
    return int(rng.choice(_ORDER_SIZE_POPULATION, p=_ORDER_SIZE_CUMPROB))


# =============================================================================
#  WAREHOUSE LAYOUT CONSTANTS
# =============================================================================

@dataclass(frozen=True)
class WarehouseLayout:
    """
    Physical layout descriptor for one of the three standard RMFS configurations.

    Attributes map directly to the Warehouse constructor kwargs that the
    rbtarware environment exposes (or can be extended to expose).
    """
    name              : str
    n_shelves         : int          # total shelf slots in the grid
    grid_rows         : int          # rows in the shelf grid
    grid_cols         : int          # cols in the shelf grid
    n_goal_stations   : int          # packing stations (goal cells)
    n_sectors         : int          # spatial partition count
    n_goal_sectors    : int          # sectors containing goal stations
    n_relay_sectors   : int          # sectors used purely for relay
    default_agv_count : int          # recommended fleet size (paper midpoint)
    episode_length    : int          # timesteps per episode
    n_pickers_per_sector : int = 3   # paper: 3 pickers per sector

WH_S = WarehouseLayout(
    name="WH-S",
    n_shelves=192,
    grid_rows=20,      # actual height
    grid_cols=24,      # actual width
    n_goal_stations=4,
    n_sectors=4,
    n_goal_sectors=1,
    n_relay_sectors=2,
    default_agv_count=40,
    episode_length=500,
)

# ── WH-M: 288 shelves, 28×24 grid (exact) ──
WH_M = WarehouseLayout(
    name="WH-M",
    n_shelves=288,
    grid_rows=24,
    grid_cols=30,
    n_goal_stations=4,
    n_sectors=6,
    n_goal_sectors=2,
    n_relay_sectors=4,
    default_agv_count=60,
    episode_length=750,
)

WH_L = WarehouseLayout(
    name="WH-L",
    n_shelves=528,
    grid_rows=32,
    grid_cols=40,
    n_goal_stations=6,
    n_sectors=9,
    n_goal_sectors=3,
    n_relay_sectors=6,
    default_agv_count=80,
    episode_length=1000,
)


@dataclass
class ScenarioConfig:
    scenario_id   : str                    # "A", "B", or "C"
    description   : str = ""

    # ── Warehouse layout ──────────────────────────────────────────────────
    layout        : WarehouseLayout = field(default_factory=lambda: WH_S)

    # ── Fleet ─────────────────────────────────────────────────────────────
    n_agvs        : int = 40               # number of AGVs
    carry_mode    : CarryMode = CarryMode.MULTI
    load_capacity : int = 2                # shelves per AGV (MULTI mode)

    # ── Orders ────────────────────────────────────────────────────────────
    total_orders  : int = 60
    total_items   : int = 90
    arrival       : ArrivalPattern = ArrivalPattern.FRONT_LOADED
    front_load_fraction  : float = 0.75
    front_load_window    : float = 0.60
    # ── Demand hotzones ───────────────────────────────────────────────────
    hotzone_mode          : HotzoneMode = HotzoneMode.STATIC
    hotzone_fraction      : float = 0.20
    hotzone_request_share : float = 0.80
    hotzone_shift_interval: int   = 200
    picker_collab_fraction: float = 0.10
    episode_length: int = 500
    n_eval_episodes: int = 30
    high_priority_deadline : int = 100

    order_table: Optional[Dict[str, Dict[str, int]]] = None

    def __post_init__(self):
        if self.episode_length == 0:
            self.episode_length = self.layout.episode_length

    @property
    def n_pickers(self) -> int:
        return self.layout.n_pickers_per_sector * self.layout.n_sectors

    @property
    def early_window_steps(self) -> int:
        return int(self.episode_length * self.front_load_window)

    @property
    def n_front_loaded_orders(self) -> int:
        return int(self.total_orders * self.front_load_fraction)

    @property
    def n_tail_orders(self) -> int:
        return self.total_orders - self.n_front_loaded_orders

    def get_warehouse_kwargs(self) -> Dict[str, Any]:
        cap = 1 if self.carry_mode == CarryMode.SINGLE else self.load_capacity
        return dict(
            grid_rows         = self.layout.grid_rows,
            grid_cols         = self.layout.grid_cols,
            n_agvs            = self.n_agvs,
            n_pickers         = self.n_pickers,
            n_goals           = self.layout.n_goal_stations,
            n_shelves         = self.layout.n_shelves,
            max_steps         = self.episode_length,
            agv_load_capacity = cap,
        )


SCENARIO_A = ScenarioConfig(
    scenario_id  = "A",
    description  = (
        "Small warehouse (WH-S), 192 shelves, 4 goals, 4 sectors. "
        "Static hotzones. 60 orders / 90 items. 500 timesteps."
    ),
    layout        = WH_S,
    n_agvs        = 30,
    carry_mode    = CarryMode.SINGLE,
    load_capacity = 2,
    total_orders  = 60,
    total_items   = 90,
    arrival       = ArrivalPattern.FRONT_LOADED,
    hotzone_mode  = HotzoneMode.STATIC,
    episode_length= 500,
    order_table   = {
        # (Table 2, Scenario A)
        "goal_SIO" : {"n_orders": 26, "n_items": 26},
        "goal_MIO" : {"n_orders":  9, "n_items": 22},
        "relay_SIO": {"n_orders": 18, "n_items": 18},
        "relay_MIO": {"n_orders":  7, "n_items": 24},
    },
)

SCENARIO_B = ScenarioConfig(
    scenario_id  = "B",
    description  = (
        "Medium warehouse (WH-M), 288 shelves, 6 goals, 6 sectors. "
        "Static hotzones. 100 orders / 150 items. 750 timesteps. "
        "3 pickers per sector, 10 % picker-collaboration items."
    ),
    layout         = WH_M,
    n_agvs         = 30,
    carry_mode     = CarryMode.MULTI,
    load_capacity  = 2,
    total_orders   = 100,
    total_items    = 150,
    arrival        = ArrivalPattern.FRONT_LOADED,
    hotzone_mode   = HotzoneMode.STATIC,
    episode_length = 750,
    picker_collab_fraction = 0.10,
    order_table    = {
        "goal_SIO" : {"n_orders": 46, "n_items": 46},
        "goal_MIO" : {"n_orders": 14, "n_items": 38},
        "relay_SIO": {"n_orders": 32, "n_items": 32},
        "relay_MIO": {"n_orders":  8, "n_items": 34},
    },
)

SCENARIO_C = ScenarioConfig(
    scenario_id  = "C",
    description  = (
        "Large warehouse (WH-L), 528 shelves, 8 goals, 8 sectors. "
        "Static hotzones. 160 orders / 240 items. 1000 timesteps."
    ),
    layout         = WH_L,
    n_agvs         = 90,
    carry_mode     = CarryMode.MULTI,
    load_capacity  = 3,
    total_orders   = 160,
    total_items    = 240,
    arrival        = ArrivalPattern.FRONT_LOADED,
    hotzone_mode   = HotzoneMode.STATIC,
    episode_length = 1000,
    picker_collab_fraction = 0.10,
    order_table    = {
        "goal_SIO" : {"n_orders": 70, "n_items":  70},
        "goal_MIO" : {"n_orders": 22, "n_items":  62},
        "relay_SIO": {"n_orders": 52, "n_items":  52},
        "relay_MIO": {"n_orders": 16, "n_items":  56},
    },
)

# Convenience mapping
SCENARIOS: Dict[str, ScenarioConfig] = {
    "A": SCENARIO_A,
    "B": SCENARIO_B,
    "C": SCENARIO_C,
}


class DemandHotzoneManager:
    def __init__(
        self,
        env,
        cfg: ScenarioConfig,
        rng: np.random.Generator,
    ):
        self.env          = env
        self.cfg          = cfg
        self.rng          = rng
        self.hotzone_ids  : Set[int] = set()      # shelf/location IDs that are hot
        self._last_shift  : int = 0

        self._initialize_hotzones()

    def _initialize_hotzones(self):
        """Designate the initial set of hot shelf locations."""
        all_shelf_ids = self._get_all_shelf_ids()
        n_hot = max(1, int(len(all_shelf_ids) * self.cfg.hotzone_fraction))
        hot = self.rng.choice(all_shelf_ids, size=n_hot, replace=False)
        self.hotzone_ids = set(hot.tolist())

    def _get_all_shelf_ids(self) -> List[int]:
        env = self.env
        ids = []
        for aid, coords in env.action_id_to_coords_map.items():
            x, y = coords[1], coords[0]
            if (x, y) not in env.goals and not env.highways[y, x]:
                ids.append(aid)
        return ids

    # ------------------------------------------------------------------
    def maybe_shift(self, timestep: int):
        if self.cfg.hotzone_mode != HotzoneMode.SHIFTING:
            return
        if (timestep - self._last_shift) >= self.cfg.hotzone_shift_interval:
            # Migrate 30-50 % of hot shelves to new locations
            all_ids   = self._get_all_shelf_ids()
            stay_n    = int(len(self.hotzone_ids) * self.rng.uniform(0.5, 0.7))
            stay      = set(self.rng.choice(list(self.hotzone_ids),
                                            size=stay_n, replace=False).tolist())
            new_n     = len(self.hotzone_ids) - stay_n
            cold_ids  = [i for i in all_ids if i not in self.hotzone_ids]
            if cold_ids and new_n > 0:
                new_hot = set(self.rng.choice(cold_ids,
                                              size=min(new_n, len(cold_ids)),
                                              replace=False).tolist())
            else:
                new_hot = set()
            self.hotzone_ids = stay | new_hot
            self._last_shift = timestep

    def is_hot(self, shelf_or_location_id: int) -> bool:
        return shelf_or_location_id in self.hotzone_ids

    def weighted_shelf_sample(
        self,
        available_shelf_ids: List[int],
        n: int,
    ) -> List[int]:
        if not available_shelf_ids:
            return []

        hot   = [i for i in available_shelf_ids if i in self.hotzone_ids]
        cold  = [i for i in available_shelf_ids if i not in self.hotzone_ids]

        n     = min(n, len(available_shelf_ids))
        probs = np.empty(len(available_shelf_ids), dtype=np.float64)

        p_hot  = self.cfg.hotzone_request_share / max(len(hot), 1)
        p_cold = (1.0 - self.cfg.hotzone_request_share) / max(len(cold), 1)

        for idx, sid in enumerate(available_shelf_ids):
            probs[idx] = p_hot if sid in self.hotzone_ids else p_cold

        # renormalize
        probs /= probs.sum()
        chosen = self.rng.choice(available_shelf_ids, size=n,
                                 replace=False, p=probs)
        return chosen.tolist()

class OrderArrivalScheduler:
    def __init__(
        self,
        cfg: ScenarioConfig,
        rng: np.random.Generator,
    ):
        self.cfg      = cfg
        self.rng      = rng
        self.schedule : Dict[int, int] = {}   # timestep -> n_orders_to_release
        self._build_schedule()


    def _build_schedule(self):
        """Populate self.schedule."""
        cfg = self.cfg
        pat = cfg.arrival

        if pat == ArrivalPattern.FRONT_LOADED:
            self.schedule = self._front_loaded_schedule()

        elif pat == ArrivalPattern.UNIFORM:
            self.schedule = self._uniform_schedule()

        elif pat == ArrivalPattern.BURSTY:
            self.schedule = self._bursty_schedule()

        else:
            raise ValueError(f"Unknown arrival pattern: {pat}")

    # ------------------------------------------------------------------
    def _front_loaded_schedule(self) -> Dict[int, int]:
        T          = self.cfg.episode_length
        n_front    = self.cfg.n_front_loaded_orders
        n_tail     = self.cfg.n_tail_orders
        early_end  = self.cfg.early_window_steps

        # Draw release timesteps for front and tail separately
        front_ts = sorted(self.rng.integers(0, early_end, size=n_front).tolist())
        tail_ts  = sorted(self.rng.integers(early_end, T, size=n_tail).tolist())

        schedule: Dict[int, int] = {}
        for t in front_ts + tail_ts:
            schedule[t] = schedule.get(t, 0) + 1
        return schedule

    # ------------------------------------------------------------------
    def _uniform_schedule(self) -> Dict[int, int]:
        T = self.cfg.episode_length
        ts = sorted(self.rng.integers(0, T,
                    size=self.cfg.total_orders).tolist())
        schedule: Dict[int, int] = {}
        for t in ts:
            schedule[t] = schedule.get(t, 0) + 1
        return schedule

    # ------------------------------------------------------------------
    def _bursty_schedule(self) -> Dict[int, int]:
        T        = self.cfg.episode_length
        n_waves  = self.rng.integers(3, 5)        # 3 or 4 waves
        orders   = self.cfg.total_orders
        schedule : Dict[int, int] = {}

        wave_centers = sorted(self.rng.uniform(0.1, 0.9, size=n_waves) * T)
        wave_width   = max(10, int(0.05 * T))

        base_n = orders // n_waves
        extras = orders - base_n * n_waves        # distribute remainder

        for i, wc in enumerate(wave_centers):
            n_wave = base_n + (1 if i < extras else 0)
            t_low  = max(0,  int(wc - wave_width // 2))
            t_high = min(T - 1, int(wc + wave_width // 2))
            if t_low >= t_high:
                t_high = t_low + 1
            for t in self.rng.integers(t_low, t_high, size=n_wave).tolist():
                schedule[t] = schedule.get(t, 0) + 1

        return schedule

    # ------------------------------------------------------------------
    def orders_at(self, timestep: int) -> int:
        """Number of new orders to release at this timestep."""
        return self.schedule.get(timestep, 0)


class ExperimentalOrderManager:
    """
    Scenario-controlled order generation with pre-decision release.
    """

    def __init__(
        self,
        env,
        cfg: ScenarioConfig,
        seed: Optional[int] = None,
    ):
        self.env = env
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.hotzone_mgr = DemandHotzoneManager(env, cfg, self.rng)
        self.scheduler = OrderArrivalScheduler(cfg, self.rng)
        self.released_orders: int = 0
        self.released_items: int = 0
        self._current_timestep: int = 0
        self._last_release_timestep: Optional[int] = None
        self._original_update_orders = env._update_orders.__func__
        self._install_patch()

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.hotzone_mgr = DemandHotzoneManager(self.env, self.cfg, self.rng)
        self.scheduler = OrderArrivalScheduler(self.cfg, self.rng)
        self.released_orders = 0
        self.released_items = 0
        self._current_timestep = 0
        self._last_release_timestep = None
        self._install_patch()

    def step(self, timestep: int):
        """Advance the scenario clock.  Does not create orders by itself."""
        self._current_timestep = timestep
        self.hotzone_mgr.maybe_shift(timestep)

    def complete_finished_orders(self):
        """Move finished active orders to completed_orders exactly once."""
        env = self.env
        for order in list(env.orders):
            if order.items_delivered == len(order.items):
                order.status = OrderStatus.COMPLETED
                order.order_completed = env._cur_steps
                env.completed_orders.append(order)
                env.orders.remove(order)

    def release_due_orders(self, timestep: int) -> int:
        if self._last_release_timestep == timestep:
            return 0
        self._last_release_timestep = timestep
        self._current_timestep = timestep
        self.hotzone_mgr.maybe_shift(timestep)

        env = self.env
        n_scheduled = self.scheduler.orders_at(timestep)
        n_slots = max(0, env.max_concurrent_orders - len(env.orders))
        n_to_create = min(n_scheduled, n_slots)
        if n_to_create <= 0:
            return 0

        carried = [
            shelf
            for agent in env.agents
            if agent.carrying_shelves
            for shelf in agent.carrying_shelves
        ]
        candidates = list(set(env.shelfs) - set(env.request_queue) - set(carried))
        candidates.sort(key=lambda s: s.id)
        if not candidates:
            return 0

        created = 0
        for _ in range(n_to_create):
            if not candidates:
                break
            n_items = min(sample_order_size(self.rng), len(candidates))
            if n_items <= 0:
                break

            cand_ids = [s.id for s in candidates]
            chosen_ids = self.hotzone_mgr.weighted_shelf_sample(cand_ids, n=n_items)
            id_to_shelf = {s.id: s for s in candidates}
            order_items = [id_to_shelf[sid] for sid in chosen_ids if sid in id_to_shelf]
            if not order_items:
                break

            for shelf in order_items:
                shelf.requires_picker = self.rng.random() < self.cfg.picker_collab_fraction

            remaining = self.cfg.episode_length - timestep
            if remaining <= self.cfg.high_priority_deadline:
                prio = 3.0   # urgent
            elif remaining <= self.cfg.high_priority_deadline * 2:
                prio = 2.0   # high
            else:
                prio = 1.0   # normal

            for shelf in order_items:
                shelf.priority = prio
                if hasattr(env, "get_sector"):
                    shelf.current_sector = int(env.get_sector((shelf.x, shelf.y)))
                    shelf.sector_id = shelf.current_sector

            new_order = env._create_order_from_items(order_items)
            new_order.status = OrderStatus.IN_PROGRESS
            new_order.order_placed = timestep
            env.request_queue.extend([item for item in order_items if item not in env.request_queue])
            env.orders.append(new_order)

            chosen = set(chosen_ids)
            candidates = [s for s in candidates if s.id not in chosen]
            self.released_orders += 1
            self.released_items += len(order_items)
            created += 1

        if created and hasattr(env, "reward_model"):
            env.reward_model.invalidate_W_cache()
        return created

    def _install_patch(self):
        manager = self
        env = self.env

        def _experimental_update_orders(_env_self):
            manager.complete_finished_orders()
            manager.release_due_orders(manager._current_timestep)

        import types
        env._update_orders = types.MethodType(_experimental_update_orders, env)

    def is_hot(self, shelf) -> bool:
        return self.hotzone_mgr.is_hot(shelf.id)


def solve_layout(n_shelves: int, target_width: int, target_height: int):

    best = None
    best_score = float('inf')

    for sc in range(1, min(100, n_shelves * 2), 2):
        width = 1 + 3 * sc
        for sh in range(1, min(100, n_shelves * 2)):
            for ch in range(1, min(100, n_shelves * 2)):
                actual_shelves = 2 * sc * sh * ch
                height = 4 + (ch + 1) * sh
                w_err = abs(width - target_width) / max(target_width, 1)
                h_err = abs(height - target_height) / max(target_height, 1)
                n_err = max(0, actual_shelves - n_shelves) / max(n_shelves, 1)
                if actual_shelves < n_shelves:
                    n_err *= 3.0

                score = 2.0 * (w_err + h_err) + n_err
                if score < best_score:
                    best_score = score
                    surplus = max(0, actual_shelves - n_shelves)
                    best = (sc, ch, sh, width, height, actual_shelves, surplus)

    return best

def patch_warehouse_env(env, cfg: ScenarioConfig):
    expected_goals = int(cfg.layout.n_goal_stations)
    actual_goals = len(getattr(env, "goals", []))

    if actual_goals != expected_goals:
        raise AssertionError(
            f"{cfg.layout.name} goal-station mismatch: "
            f"expected {expected_goals}, got {actual_goals}. "
            f"Make sure Warehouse was constructed with "
            f"num_goals=cfg.layout.n_goal_stations."
        )

    env.num_goals = actual_goals

    env.scenario_cfg = cfg
    env.num_sectors = cfg.layout.n_sectors
    env.episode_length = cfg.episode_length
    env.picker_collab_frac = cfg.picker_collab_fraction
    env.hotzone_fraction = cfg.hotzone_fraction

    # ── Sync max_steps ─────────────────────────────────────────────────
    if hasattr(env, 'max_steps'):
        env.max_steps = cfg.episode_length
        print('max_steps: ', env.max_steps)

    if hasattr(env, 'max_concurrent_orders'):
        env.max_concurrent_orders = max(
            getattr(env, 'max_concurrent_orders', 10),
            cfg.total_orders
        )
    if hasattr(env, 'request_queue_size'):
        env.request_queue_size = max(
            getattr(env, 'request_queue_size', 10),
            cfg.total_items
        )

    env.order_size_range = (1, 5)

    cap = 1 if cfg.carry_mode == CarryMode.SINGLE else cfg.load_capacity
    env.agv_load_capacity = cap
    if _TARWARE_AVAILABLE:
        for agent in env.agents:
            if agent.type == AgentType.AGV:
                agent.load_capacity = cap

    if not hasattr(env, 'goal_sectors') or not env.goal_sectors:
        env.goal_sectors = _derive_goal_sectors(env)

    def _sync_agent_sectors():
        if not hasattr(env, "get_sector"):
            return
        for ag in env.agents:
            ag.sector_id = int(env.get_sector((ag.x, ag.y)))
    env._sync_agent_sectors = _sync_agent_sectors

    def _nearest_sector_cell(sector_id: int, preferred_xy=None):
        """Return a valid action-cell coordinate (x, y) inside/near a sector."""
        if preferred_xy is None:
            cx, cy = env.sector_centers[sector_id]
            preferred_xy = (int(cx), int(cy))
        best = None
        best_d = float("inf")
        for _aid, (y, x) in env.action_id_to_coords_map.items():
            if (x, y) in env.goals:
                continue
            try:
                if int(env.get_sector((x, y))) != int(sector_id):
                    continue
            except Exception:
                pass
            d = abs(x - preferred_xy[0]) + abs(y - preferred_xy[1])
            if d < best_d:
                best = (x, y)
                best_d = d
        return best if best is not None else preferred_xy
    env._nearest_sector_cell = _nearest_sector_cell
    env._sync_agent_sectors()

    if not hasattr(env, 'get_episode_congestion_stats'):
        def _congestion_stats():
            """CI = std-dev of agent headcount at each goal cell."""
            counts = [
                sum(1 for a in env.agents if (a.x, a.y) == g)
                for g in env.goals
            ]
            return {
                'CI'         : float(np.std(counts)) if counts else 0.0,
                'goal_counts': counts,
            }
        env.get_episode_congestion_stats = _congestion_stats

    if not hasattr(env, 'build_task_outcome'):
        def _build_task_outcome(agent, mission, event_type: str) -> dict:
            shelf = getattr(mission, 'target_shelf', None)
            order = getattr(shelf, 'in_order', None) if shelf else None

            order_completed = (
                order is not None and
                getattr(order, 'items_delivered', 0) == len(getattr(order, 'items', []))
            )
            return {
                'mission_type': getattr(mission.mission_type, 'name', ''),
                'event_type': event_type,
                'target_shelf': shelf,
                'agent_x' : agent.x,
                'agent_y': agent.y,
                'cargo_after': list(agent.carrying_shelves),
                'pos_before': (agent.x, agent.y),
                'pos_after' : (agent.x, agent.y),
                'delivered_this_trip' : list(getattr(agent, 'delivered_shelves', [])),
                'order_completed' : order_completed,
                'order_completion': getattr(order, 'order_completed', None),
                'request_probability' : 0.0,
                'load_ratio_after' : (
                    len(agent.carrying_shelves) /
                    max(1, getattr(agent, 'load_capacity', 1))
                ),
                'batch_synergy'       : len(agent.carrying_shelves) > 1,
                # Expose order-level info for reward shaping
                'order_final_item'    : order_completed,
                'order_close_to_complete': (
                    order is not None and
                    len(getattr(order, 'items', [])) > 0 and
                    (getattr(order, 'items_delivered', 0) /
                     len(order.items)) >= 0.75
                ),
                'delivered_items'     : [
                    {'priority': getattr(s, 'priority', 1.0),
                     'age'     : (env._cur_steps - s.in_order.order_placed if getattr(s, 'in_order', None) else 0)}
                    for s in getattr(agent, 'delivered_shelves', [])
                ],
            }
        env.build_task_outcome = _build_task_outcome


def _derive_goal_sectors(env) -> Set[int]:
    """
    Infer which sectors contain goal stations.
    """
    if hasattr(env, 'get_sector'):
        return {env.get_sector(g) for g in env.goals}
    goal_sectors: Set[int] = set()
    for (gx, gy) in env.goals:
        goal_pos = np.array([gx, gy])
        dists    = np.linalg.norm(env.sector_centers - goal_pos, axis=1)
        goal_sectors.add(int(np.argmin(dists)))
    return goal_sectors

def get_fleet_configs(
    layout: WarehouseLayout,
    agv_counts: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:

    if agv_counts is None:
        agv_counts = list(range(20, 91, 10))

    configs = []
    for n in agv_counts:
        configs.append({
            'n_agvs'    : n,
            'n_pickers' : layout.n_pickers_per_sector * layout.n_sectors,
            'layout'    : layout,
        })
    return configs

def make_env_for_scenario(
    scenario: ScenarioConfig,
    seed: Optional[int] = None,
) -> Tuple[Any, "ExperimentalOrderManager"]:
    if not _TARWARE_AVAILABLE:
        raise RuntimeError("rbtarware must be installed to construct environments.")

    layout = scenario.layout
    cap = 1 if scenario.carry_mode == CarryMode.SINGLE else scenario.load_capacity
    sc, ch, sh, aw, ah, actual_n, surplus = solve_layout(
        layout.n_shelves, layout.grid_cols, layout.grid_rows
    )
    print(f"[Layout] {layout.name}: target={layout.n_shelves} shelves @ "
          f"{layout.grid_cols}×{layout.grid_rows}, "
          f"actual={actual_n} shelves @ {aw}×{ah}, surplus={surplus}")

    env = Warehouse(
        shelf_columns=sc,
        column_height=ch,
        shelf_rows=sh,
        num_agvs=scenario.n_agvs,

        num_pickers=scenario.n_pickers,
        request_queue_size=scenario.total_orders,
        max_concurrent_orders=max(10, scenario.total_orders),
        max_inactivity_steps=None,
        max_steps=scenario.episode_length,
        reward_type=RewardType.INDIVIDUAL,
        num_charging_stations=1,
        agv_load_capacity=cap,
        num_capabilities=1,
        n_shelves=layout.n_shelves,   # forwarded for surplus trimming
    )
    env.skip_initial_order_generation = True
    env.num_sectors = scenario.layout.n_sectors
    _ = env.reset(seed=seed)
    patch_warehouse_env(env, scenario)

    order_mgr = ExperimentalOrderManager(env, scenario, seed=seed)
    order_mgr.reset(seed=seed)
    order_mgr.release_due_orders(0)
    if hasattr(env, "_update_request_probabilities"):
        env._update_request_probabilities()
    if hasattr(env, "_recalc_grid"):
        env._recalc_grid()

    return env, order_mgr
