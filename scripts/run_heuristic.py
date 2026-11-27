"""Run the QRS heuristic controller on the RMFS warehouse benchmark.

Builds the warehouse environment for each requested scenario and fleet size,
runs the sector-aware heuristic controller with Quorum Role Switching (QRS)
role assignment and heuristic candidate selection (argmax_a h(a)), and reports
OCR, throughput, average completion time and congestion index.

Run from the repository root:

    python -m scripts.run_heuristic --scenarios B --robot_counts 60 --num_episodes 10
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import asdict, replace
from typing import Any, Dict, List, Optional

import numpy as np

from ehuristic import (
    QRSConfig,
    SectorAwareHeuristicController,
    SectorRequestQueueManager,
    aggregate_metrics,
    compute_evaluation_metrics,
)
from candidates import HeuristicTaskSelector
from experiment_config import (
    SCENARIOS,
    CarryMode,
    ExperimentalOrderManager,
    ScenarioConfig,
    patch_warehouse_env,
    solve_layout,
)
from rbtarware.definitions import AgentType, RewardType
from rbtarware.warehouse import Warehouse


# ---------------------------------------------------------------------------
# Environment setup
# ---------------------------------------------------------------------------

def make_env(cfg: ScenarioConfig) -> Warehouse:
    """Construct the warehouse environment for one scenario configuration."""
    layout = cfg.layout
    cap = 1 if cfg.carry_mode == CarryMode.SINGLE else cfg.load_capacity
    sc, ch, sh, aw, ah, actual_n, surplus = solve_layout(
        layout.n_shelves, layout.grid_cols, layout.grid_rows
    )
    print(
        f"[Layout] {layout.name}: sc={sc}, ch={ch}, sh={sh} -> "
        f"{aw}x{ah} grid, {actual_n} shelf slots (surplus={surplus})"
    )
    return Warehouse(
        shelf_columns=sc,
        column_height=ch,
        shelf_rows=sh,
        num_agvs=cfg.n_agvs,
        num_pickers=cfg.n_pickers,
        request_queue_size=cfg.total_items,
        max_concurrent_orders=max(10, cfg.total_orders),
        max_inactivity_steps=None,
        max_steps=cfg.episode_length,
        reward_type=RewardType.INDIVIDUAL,
        num_charging_stations=max(1, cfg.n_agvs // 20),
        agv_load_capacity=cap,
        num_capabilities=1,
        num_goals=cfg.layout.n_goal_stations,
        num_sectors=cfg.layout.n_sectors,
        n_shelves=layout.n_shelves,
    )


def reset_env(env: Warehouse, cfg: ScenarioConfig, seed: int,
              max_steps: Optional[int] = None) -> ExperimentalOrderManager:
    """Reset the environment and attach the scenario's order-arrival process."""
    env.skip_initial_order_generation = True
    env.num_sectors = cfg.layout.n_sectors
    env.reset(seed=seed)
    patch_warehouse_env(env, cfg)
    if max_steps is not None:
        env.max_steps = min(int(max_steps), int(cfg.episode_length))

    order_mgr = ExperimentalOrderManager(env, cfg, seed=seed)
    order_mgr.release_due_orders(0)
    if hasattr(env, "_update_request_probabilities"):
        env._update_request_probabilities()
    if hasattr(env, "_recalc_grid"):
        env._recalc_grid()
    return order_mgr


# ---------------------------------------------------------------------------
# Heuristic episode
# ---------------------------------------------------------------------------

def run_episode(cfg: ScenarioConfig, seed: int, qrs_config: QRSConfig,
                render: bool = False, max_steps: Optional[int] = None,
                verbose_interval: int = 0):
    """Run one episode of the QRS heuristic and return its EvaluationMetrics."""
    env = make_env(cfg)
    order_mgr = reset_env(env, cfg, seed, max_steps)

    selector = HeuristicTaskSelector(env)
    controller = SectorAwareHeuristicController(trainer=selector, qrs_config=qrs_config)
    queue_mgr = SectorRequestQueueManager(
        num_sectors=env.num_sectors,
        goal_sectors=env.goal_sectors,
    )
    selector.sector_node = queue_mgr

    agents = env.agents
    agvs = [a for a in agents if a.type == AgentType.AGV]
    pickers = [a for a in agents if a.type == AgentType.PICKER]
    controller.initialize_sector_assignments(env, agents)

    infos: List[Dict[str, Any]] = []
    step_rewards: List[np.ndarray] = []
    returns = np.zeros(env.num_agents, dtype=np.float64)

    timestep = 0
    done = False
    while not done:
        order_mgr.step(timestep)
        order_mgr.release_due_orders(timestep)
        if hasattr(env, "_sync_agent_sectors"):
            env._sync_agent_sectors()

        queue_mgr.update_request_queues(env, env.request_queue, timestep)
        controller.update_agent_roles(env, agents)
        for agv in agvs:
            controller.process_agent_by_role(agv, env, timestep, queue_mgr)
        controller.assign_local_sector_pickers(env, pickers, agvs, timestep)
        controller.update_picker_missions(env)

        actions = [controller.get_agent_action(a) for a in agents]
        if render:
            env.render(mode="human")

        _, rewards, terminated, truncated, info = env.step(actions)
        rewards_arr = np.asarray(rewards, dtype=np.float64)
        step_rewards.append(rewards_arr.copy())
        returns += rewards_arr
        infos.append(info)

        done = all(terminated) or all(truncated)
        timestep += 1
        if verbose_interval and timestep % verbose_interval == 0:
            print(
                f"[{cfg.scenario_id} seed={seed}] t={timestep} "
                f"orders={len(env.completed_orders)}/{env.order_counter}"
            )

    if render:
        env.close()

    return compute_evaluation_metrics(
        env=env,
        infos=infos,
        episode_length=timestep,
        step_rewards=step_rewards,
        cumulative_rewards=returns,
        global_return=float(np.sum(returns)),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_ints(raw: str) -> List[int]:
    values = [int(tok) for tok in raw.split(",") if tok.strip()]
    if not values or any(v <= 0 for v in values):
        raise ValueError(f"Expected comma-separated positive integers, got {raw!r}.")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the QRS heuristic controller on the RMFS warehouse benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--scenarios", type=str, default="B",
                        help="Comma-separated scenario IDs: A (WH-S), B (WH-M), C (WH-L)")
    parser.add_argument("--robot_counts", type=str, default="30,60,90",
                        help="Comma-separated AMR fleet sizes to run for each scenario")
    parser.add_argument("--num_episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42, help="Seed of the first episode")
    parser.add_argument("--max_steps", type=int, default=None,
                        help="Optional cap below the scenario episode length")
    parser.add_argument("--qrs_lambda", type=float, default=1.5, help="QRS switching margin (lambda)")
    parser.add_argument("--qrs_dwell", type=int, default=2, help="QRS minimum dwell in epochs (Delta_min)")
    parser.add_argument("--qrs_pool_window", type=int, default=8, help="QRS local pooling window")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--verbose_interval", type=int, default=0,
                        help="Print progress every N steps (0 = off)")
    parser.add_argument("--save_path", type=str, default="results")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    scenario_ids = [s.strip().upper() for s in args.scenarios.split(",") if s.strip()]
    unknown = [s for s in scenario_ids if s not in SCENARIOS]
    if unknown:
        raise ValueError(f"Unknown scenario(s) {unknown}; valid options: {list(SCENARIOS)}")
    qrs_config = QRSConfig(beta=args.qrs_lambda, u_min=args.qrs_dwell, pool_window=args.qrs_pool_window)

    rows: List[Dict[str, Any]] = []
    for sid in scenario_ids:
        for n_agvs in _parse_ints(args.robot_counts):
            cfg = replace(SCENARIOS[sid], n_agvs=n_agvs)
            print(f"\n=== Scenario {sid} [{cfg.layout.name}] | {n_agvs} AMRs | {args.num_episodes} episodes ===")
            metrics = []
            for ep in range(args.num_episodes):
                m = run_episode(cfg, seed=args.seed + ep, qrs_config=qrs_config, render=args.render,
                                max_steps=args.max_steps, verbose_interval=args.verbose_interval)
                metrics.append(m)
                print(
                    f"  episode {ep + 1}/{args.num_episodes}: OCR={m.order_completion_rate:.1f}% "
                    f"TPT={m.throughput:.2f} ACT={m.average_completion_time:.1f} "
                    f"CI={m.congestion_index:.3f} orders={m.completed_orders}/{m.total_orders}"
                )
            agg = aggregate_metrics(metrics)
            rows.append({"scenario": sid, "warehouse": cfg.layout.name, "n_agvs": n_agvs,
                         **{k: float(v) for k, v in agg.items()}})

    print("\n" + "=" * 92)
    print(f"{'Scenario':>8} {'Warehouse':>9} {'AMRs':>5} {'OCR (%)':>16} {'TPT':>14} {'ACT':>16} {'CI':>16}")
    print("-" * 92)
    for r in rows:
        print(
            f"{r['scenario']:>8} {r['warehouse']:>9} {r['n_agvs']:>5} "
            f"{r['OCR_mean']:>8.2f} ± {r['OCR_std']:<5.2f} {r['TPT_mean']:>6.2f} ± {r['TPT_std']:<5.2f} "
            f"{r['ACT_mean']:>7.1f} ± {r['ACT_std']:<6.1f} {r['CI_mean']:>7.3f} ± {r['CI_std']:<6.3f}"
        )
    print("=" * 92)

    os.makedirs(args.save_path, exist_ok=True)
    json_path = os.path.join(args.save_path, "qrs_heuristic_results.json")
    csv_path = os.path.join(args.save_path, "qrs_heuristic_results.csv")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "qrs_config": asdict(qrs_config), "results": rows}, f, indent=2)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Results written to {json_path} and {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
