import math
from collections import defaultdict
from typing import Dict, List

import numpy as np

from rbtarware.definitions import Action, Direction, direction_to_enum, CollisionLayers
from collections import Counter
latency_metrics: Dict[int, Dict[str, float]] = defaultdict(lambda: {'off': 0.0, 'swap': 0.0, 'enc': 0.0})
latency_alpha: float = 0.12
omega_tau: float = 0.6  # DOSS penalty weight
recruit_kappa: float = 2.0  # bee recruitment sharpness
mask_quantile: float = 0.90
def flatten_list(l):
    '''
    Flattens a list of lists
    '''
    return [item for sublist in l for item in sublist]

def split_list(lst, n_groups, verbose=False):
    '''
    Splits a list `lst` into `n_groups` groups of approximately equal lengths. 
    This function guarantees that the chunks will be the same length, or differing in length by 1 element at most.
    '''
    # If you divide n elements into roughly k chunks you can make n % k chunks 1 element bigger than the other chunks to distribute the extra elements.
    # https://stackoverflow.com/questions/2130016/splitting-a-list-into-n-parts-of-approximately-equal-length
    k, m = divmod(len(lst), n_groups)
    output = list(lst[i*k+min(i, m):(i+1)*k+min(i+1, m)] for i in range(n_groups))

    if verbose:
        group_lengths = [len(group) for group in output]
        min_group_length = min(group_lengths)
        max_group_length = max(group_lengths)
        num_groups_with_min_group_length = len([i for i in group_lengths if i == min_group_length])
        num_groups_with_max_group_length = len([i for i in group_lengths if i == max_group_length])

        print(f"Splitting {len(lst)} items into {n_groups} groups")

        if min_group_length == max_group_length:
            print("Even split achieved")
            print(f"Group size = {min_group_length} ({num_groups_with_min_group_length} groups total)")
        else:
            print("Non-even split achieved")
            print(f"Minimum group size = {min_group_length} ({num_groups_with_min_group_length} groups total)")
            print(f"Maximum group size = {max_group_length} ({num_groups_with_max_group_length} groups total)")
    return output
def get_turn_action(source_dir, target_dir):
    """
    Decide the best turning action (LEFT, RIGHT, or FORWARD)
    when moving from source_dir to target_dir in 8-connected space.
    """
    turn_order = [
        Direction.UP,
        Direction.UP_RIGHT,
        Direction.RIGHT,
        Direction.DOWN_RIGHT,
        Direction.DOWN,
        Direction.DOWN_LEFT,
        Direction.LEFT,
        Direction.UP_LEFT,
    ]

    source_index = turn_order.index(source_dir)
    target_index = turn_order.index(target_dir)

    # Positive value = how many 45° steps clockwise you need
    clockwise_steps = (target_index - source_index) % len(turn_order)
    counter_steps = (source_index - target_index) % len(turn_order)

    if clockwise_steps == 0:
        return Action.FORWARD
    elif clockwise_steps <= counter_steps:
        # turn right side is shorter
        return Action.RIGHT
    else:
        # left turn is shorter
        return Action.LEFT

def get_next_micro_action(agent_x, agent_y, agent_direction, target):

    target_x, target_y = target
    dx = target_x - agent_x
    dy = target_y - agent_y
    # --- normalize to single-cell move ---
    if abs(dx) > 1 or abs(dy) > 1:
        step_x = agent_x + (1 if dx > 0 else -1 if dx < 0 else 0)
        step_y = agent_y + (1 if dy > 0 else -1 if dy < 0 else 0)
        target_x, target_y = step_x, step_y

    target_direction =  direction_to_enum[(target_x - agent_x, target_y - agent_y)]
    return  get_turn_action(agent_direction,target_direction)

def flat_to_coords(loc_id, grid_size):
    height, width = grid_size
    y = loc_id // width
    x = loc_id % width
    return x, y
def coords_to_flat(x, y, grid_size):
    height, width = grid_size
    return y * width + x
def find_sections(pairs, aisle_per_sections=1):
    groups = []

    for pair in pairs:
        added = False

        for group in groups:
            if any(abs(pair[0] - gp[0]) + abs(pair[1] - gp[1]) == 1 for gp in group):
                group.append(pair)
                added = True
                break

        if not added:
            groups.append([pair])

    if aisle_per_sections > 1:
        groups.sort(key=lambda x: x[0][1])
        assert len(groups) % aisle_per_sections == 0
        groups = split_list(groups, len(groups) // aisle_per_sections)
        groups = [flatten_list(group) for group in groups]

    return groups
def info_statistics(infos, global_episode_return, episode_returns):
    _total_deliveries = 0
    _total_clashes = 0
    _total_stuck = 0
    for info in infos:
        _total_deliveries += info["shelf_deliveries"]
        _total_clashes += info["clashes"]
        _total_stuck += info["stucks"]
        info["total_deliveries"] = _total_deliveries
        info["total_orders"] = info["order_count"]
        info["completed_orders"] = info["completed_orders"]
        info["total_clashes"] = _total_clashes
        info["total_stuck"] = _total_stuck
    last_info = infos[-1]
    last_info["episode_length"] = len(infos)
    last_info["global_episode_return"] = global_episode_return
    last_info["episode_returns"] = episode_returns
    return last_info

def ewma(prev: float, x: float, alpha: float = 0.1) -> float:
    """Exponential moving average update."""
    if prev is None or np.isnan(prev):
        return float(x)
    return float((1.0 - alpha) * prev + alpha * x)

def normalize_latency(lat: Dict[str, float], eps: float = 1e-6) -> float:
    """
    Combine per-sector latencies into a single normalized scalar in [0,1].
    Keys: 'off', 'swap', 'enc' (optional).
    """
    vals = []
    for k in ('off', 'swap', 'enc'):
        v = lat.get(k, 0.0)
        vals.append(v / (v + 1.0 + eps))  # soft normalization
    return float(np.clip(np.mean(vals), 0.0, 1.0))

# ---- DOSS latency adjustment ----
def doss_adjust( base_U: float, sector_id: int) -> float:
    tau = normalize_latency(latency_metrics[sector_id])
    return float(base_U - omega_tau * tau)

def get_doss_swap_location(env, agent, primary_shelf, current_sector,reserved_loc):
        """
        Hierarchical DOSS swap selection:
        - Explore only reachable sectors from current to goal (hierarchical tree).
        - Within each sector, evaluate DOSS utility.
        - Prefer sectors closer to goal in the tree.
        """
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
            candidates = []
            # Strict no-swap semantics: only empty cells are valid placement
            # targets for relay/return.  Occupied cells are not made empty and
            # are not used as implicit swap points.
            empties = [idx for idx in sector_locs if env.is_empty(idx)]
            candidates.extend(empties)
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
                utility = doss_adjust(utility,best_sector)

                if utility > best_util:
                    best_util, best_pos, best_sector = utility, (x, y), sid
        return best_pos, best_sector
def get_doss_swap_locations(env, agent, primary_shelf, current_sector,reserved_loc):
        """
        Hierarchical DOSS swap selection:
        - Explore only reachable sectors from current to goal (hierarchical tree).
        - Within each sector, evaluate DOSS utility.
        - Prefer sectors closer to goal in the tree.
        """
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

        best_util, best_pos, best_sector = -np.inf, [], current_sector


        # Get all candidate cells in this sector
        sid = agent.sector_id
        sector_locs = env.get_sector_locations(sid)
        candidates = []
        # Strict no-swap semantics: choose only empty placement cells.
        empties = [idx for idx in sector_locs if env.is_empty(idx)]
        candidates.extend(empties)
        relay_id_map = {v: k for k, v in env.action_id_to_coords_map.items()}
        for loc in candidates:
            x, y = flat_to_coords(loc, env.grid_size)
            if env._is_highway(x, y):
                continue

            relay_loc_id = relay_id_map.get((y, x))
            if relay_loc_id in reserved_loc:
                continue
            best_pos.append((y,x))

        return best_pos

def get_agent_at_coordinates(env, x, y):
    agv_id = env.grid[CollisionLayers.AGVS, y, x]
    if agv_id > 0:
        return env.agents[agv_id - 1]
    picker_id = env.grid[CollisionLayers.PICKERS, y, x]
    if picker_id > 0:
        return env.agents[picker_id - 1]
    return None

def _clip01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))

def _inv_time_bonus(t: float, t_ref: float) -> float:
    """
    Larger when t << t_ref, ~0 when t ~ t_ref, negative when t >> t_ref (if you want).
    Safe for t<=0.
    """
    if t is None or t <= 0.0:
        return 0.0
    # Smooth, bounded in (0,1):  bonus = t_ref / (t + t_ref)
    return float(t_ref / (t + t_ref))

def compute_cohesion(cargo: List) -> float:
    """
    Compute order cohesion of cargo set.

    C(L) = (# same-order pairs) / (total pairs)

    Returns 1.0 for single item or empty cargo.
    """
    if len(cargo) <= 1:
        return 1.0

    # Count order frequencies
    order_ids = []
    for shelf in cargo:
        if hasattr(shelf, 'in_order') and shelf.in_order:
            order_ids.append(shelf.in_order.id)
        else:
            order_ids.append(None)

    # Count same-order pairs
    n = len(order_ids)
    total_pairs = n * (n - 1) // 2
    same_order_pairs = 0

    for i in range(n):
        for j in range(i + 1, n):
            if order_ids[i] is not None and order_ids[i] == order_ids[j]:
                same_order_pairs += 1

    return same_order_pairs / max(1, total_pairs)
def _compute_cohesion(cargo: List) -> float:
    """
    Γ = fraction of carried items belonging to the dominant order.
    Applied only when |ℓ_i| ≥ 2; returns 0 for single-item or empty cargo.

    Cargo items are expected to have an `.in_order` attribute (may be None).
    """

    if len(cargo) < 2:
        return 0.0

    keys = [id(getattr(s, "in_order", None)) for s in cargo]
    dominant_count = Counter(keys).most_common(1)[0][1]
    return dominant_count / len(cargo)

def _sigmoid(x: float, centre: float, slope: float) -> float:
    """Logistic sigmoid centred at `centre` with steepness `slope`."""
    return 1.0 / (1.0 + math.exp(-slope * (x - centre)))
def compute_cohesion_entropy( cargo: List) -> float:
    """
    Alternative: Compute cohesion via normalized entropy.

    C = 1 - H(L) / H_max

    Low entropy = high cohesion.
    """
    if len(cargo) <= 1:
        return 1.0

    # Count order frequencies
    order_counts = Counter()
    for shelf in cargo:
        if hasattr(shelf, 'in_order') and shelf.in_order:
            order_counts[shelf.in_order.id] += 1
        else:
            order_counts[None] += 1

    # Compute entropy
    n = len(cargo)
    entropy = 0.0
    for count in order_counts.values():
        if count > 0:
            p = count / n
            entropy -= p * np.log(p + 1e-6)

    # Normalize by max entropy
    H_max = np.log(n) if n > 1 else 1.0
    normalized_entropy = entropy / (H_max + 1e-6)

    return 1.0 - normalized_entropy
