
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from rbtarware.utils.utils import _compute_cohesion


@dataclass
class RewardParams:
    alpha: float = 0.6
    beta: float = 2.0
    tau_max: float = 100.0
    T_max: float = 100.0
    eta: float = 0.05
    urgency_max: float = 2.0
    epsilon: float = 1e-6


class LocalReward:
    _DEFAULT_MEAN_TAU: Dict[str, float] = {
        "RETRIEVE": 15.0,
        "RELAY": 7.0,
        "DELIVER": 10.0,
        "RETURN": 8.0,
        "MOVE": 5.0,
        "DEFAULT": 10.0,
    }

    def __init__(
        self,
        env,
        gamma: float = 0.99,
        mean_tau_per_role: Optional[Dict[str, float]] = None,
        params: Optional[RewardParams] = None,
    ):
        self.env = env
        self.gamma = gamma  # retained for caller compatibility; not used by paper reward.
        self.p = params or RewardParams()
        self._mean_tau = dict(self._DEFAULT_MEAN_TAU)
        if mean_tau_per_role:
            self._mean_tau.update(mean_tau_per_role)
        self._epochs: Dict[int, Tuple[int, str]] = {}
        self._p_req: Dict[int, float] = {}

    def begin_epoch(self, agent, current_step: int, role: str = "DEFAULT") -> None:
        """Record the start of an SMDP macro-action."""
        self._epochs[agent.id] = (int(current_step), str(role))

    def end_epoch(self, agent, current_step: int) -> float:
        state = self._epochs.pop(agent.id, None)
        if state is None:
            return 0.0
        t_start, _role = state
        tau = max(int(current_step) - int(t_start), 1)
        return float(-tau / (self.p.tau_max + self.p.epsilon))

    def decision_reward(self, task_reward: float, tau: int) -> float:
        """Convenience helper for Eq. r_bar = R_task - tau / tau_max."""
        return float(task_reward - max(int(tau), 1) / (self.p.tau_max + self.p.epsilon))

    def on_pick(self, agent, shelf) -> float:
        p = self.p
        n = self._order_size(shelf)
        gamma = self._cohesion_with_current_load(agent, shelf)
        return float((p.alpha / n) * (1.0 + p.beta * gamma))

    def on_relay(self, agent, shelf, pos_before: Tuple[int, int]) -> float:
        d_before = self._min_goal_dist(*pos_before)
        d_after = self._min_goal_dist(agent.x, agent.y)
        d_max = self._d_max()
        progress = (d_before - d_after) / (d_max + self.p.epsilon)
        return float(np.clip(progress, 0.0, 1.0))

    def on_deliver(
        self,
        agent,
        shelf,
        delivered_this_trip: Sequence,
        order_age_steps: int = 0,
        urgency: Optional[float] = None,
    ) -> float:
        p = self.p
        n = self._order_size(shelf)
        delivered = self._ensure_contains(list(delivered_this_trip or []), shelf)
        gamma = self._safe_cohesion(delivered)
        u_tilde = self._normalised_urgency(shelf, urgency)
        age_term = float(order_age_steps) / (p.T_max + p.epsilon)
        return float(((1.0 - p.alpha) / n) * (1.0 + gamma + u_tilde + age_term))

    def on_return(self, agent, shelf) -> float:
        p_req = self._get_request_probability(shelf)
        return float(1.0 - p_req)

    def on_move(self, agent) -> float:
        env = self.env
        dest_sid = int(getattr(agent, "sector_id", 0))
        cong = np.asarray(env.get_congestion_per_sector(), dtype=np.float32)
        if cong.size == 0:
            return 1.0
        zeta_max = float(np.max(cong))
        if zeta_max <= self.p.epsilon:
            return 1.0
        zeta_dest = float(cong[dest_sid]) if 0 <= dest_sid < len(cong) else zeta_max
        return float(1.0 - zeta_dest / (zeta_max + self.p.epsilon))

    # =========================================================================
    #  Request-probability EWMA for p_req(xi)
    # =========================================================================

    def update_request_probabilities(self, requested_shelf_ids: Iterable[int]) -> None:
        requested: Set[int] = {int(sid) for sid in requested_shelf_ids}
        shelf_ids = self._all_shelf_ids() | set(self._p_req.keys()) | requested
        eta = self.p.eta
        for sid in shelf_ids:
            r_t = 1.0 if sid in requested else 0.0
            old = self._p_req.get(sid, 0.0)
            self._p_req[sid] = float(eta * r_t + (1.0 - eta) * old)
    observe_requests = update_request_probabilities

    def step_coord(self) -> float:
        """Compatibility no-op: the paper reward does not include R_coord."""
        return 0.0

    def terminal_coord(self, deliveries: int = 0, is_relay: bool = False, relay_agent=None) -> float:
        """Compatibility no-op: the paper reward does not include terminal coordination."""
        return 0.0

    def step_coord_per_agent(self) -> np.ndarray:
        """Compatibility no-op for individual reward mode."""
        n = len(getattr(self.env, "agents", []))
        return np.zeros(n, dtype=np.float32)

    def invalidate_W_cache(self) -> None:
        """Compatibility no-op: no potential-work cache is used in the paper reward."""
        return None

    def _order_size(self, shelf) -> int:
        order = getattr(shelf, "in_order", None)
        if order is None:
            return 1
        items = getattr(order, "items", None)
        if items is None:
            return 1
        try:
            return max(len(items), 1)
        except TypeError:
            return 1

    def _cohesion_with_current_load(self, agent, shelf) -> float:
        load = self._agent_load(agent)
        if len(load) == 0:
            return 0.0
        return self._safe_cohesion(load + [shelf])

    def _agent_load(self, agent) -> List:
        for attr in (
            "carried_shelves",
            "carrying_shelves",
            "loaded_shelves",
            "delivered_shelves",
            "load",
            "carried",
        ):
            value = getattr(agent, attr, None)
            if value is None:
                continue
            if isinstance(value, (list, tuple, set)):
                return list(value)
            return [value]
        return []

    def _safe_cohesion(self, shelves: Sequence) -> float:
        if not shelves:
            return 0.0
        try:
            return float(np.clip(_compute_cohesion(list(shelves)), 0.0, 1.0))
        except Exception:
            return 0.0

    def _normalised_urgency(self, shelf, explicit_urgency: Optional[float] = None) -> float:
        raw = explicit_urgency
        order = getattr(shelf, "in_order", None)
        if raw is None:
            for obj in (shelf, order):
                if obj is None:
                    continue
                for attr in ("urgency", "u_tilde", "rho", "priority"):
                    if hasattr(obj, attr):
                        raw = getattr(obj, attr)
                        break
                if raw is not None:
                    break
        if raw is None:
            return 0.0
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return 0.0
        if 0.0 <= value <= 1.0:
            return value
        return float(np.clip(value / (self.p.urgency_max + self.p.epsilon), 0.0, 1.0))

    def _get_request_probability(self, shelf) -> float:
        sid = int(getattr(shelf, "id", shelf))
        if hasattr(self.env, "get_shelf_request_probability"):
            try:
                return float(np.clip(self.env.get_shelf_request_probability(sid), 0.0, 1.0))
            except Exception:
                pass
        return float(np.clip(self._p_req.get(sid, 0.0), 0.0, 1.0))

    def _all_shelf_ids(self) -> Set[int]:
        ids: Set[int] = set()
        for attr in ("shelves", "request_queue"):
            shelves = getattr(self.env, attr, None)
            if shelves is None:
                continue
            try:
                iterator = shelves.values() if isinstance(shelves, dict) else shelves
                for shelf in iterator:
                    if hasattr(shelf, "id"):
                        ids.add(int(shelf.id))
                    else:
                        ids.add(int(shelf))
            except Exception:
                continue
        return ids

    def _ensure_contains(self, shelves: List, shelf) -> List:
        shelf_id = getattr(shelf, "id", None)
        for existing in shelves:
            if existing is shelf:
                return shelves
            if shelf_id is not None and getattr(existing, "id", None) == shelf_id:
                return shelves
        shelves.append(shelf)
        return shelves

    def _d_max(self) -> float:
        return float(self.env.grid_size[0] + self.env.grid_size[1])

    def _min_goal_dist(self, x: int, y: int) -> float:
        goals = getattr(self.env, "goals", None)
        if not goals:
            return 0.0
        return float(min(abs(int(x) - gx) + abs(int(y) - gy) for gx, gy in goals))
