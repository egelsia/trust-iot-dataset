import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple
import pandas as pd

from src.config import SimConfig
from src.simulator import run_simulation


DEFAULT_SCENARIOS = [
    "mixed",
    "sabotage",
    "opportunistic",
    "camouflage",
    "collaborative",
    "on_off",
]


def _run_job(job: Tuple[int, str, int, int, float, float, str, float, int]) -> Tuple[int, str, int, int, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    run_id, scenario, rep, nodes, duration, mal_ratio, sel_mode, eps, run_seed = job
    cfg = SimConfig(
        num_nodes=nodes,
        sim_duration=duration,
        malicious_ratio=mal_ratio,
        attack_scenario=scenario,
        selection_mode=sel_mode,
        selection_epsilon=eps,
        seed=run_seed,
    )
    t0 = time.perf_counter()
    inter_df, node_df, summary = run_simulation(cfg, run_id=run_id)
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return run_id, scenario, rep, run_seed, inter_df, node_df, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate DT+IT+TT IoT/IoV trust interaction dataset."
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=DEFAULT_SCENARIOS,
        help="Scenarios to simulate (default: mixed + 5 individual attack types).",
    )
    parser.add_argument("--runs-per-scenario", type=int, default=2, help="Independent seeds per scenario.")
    parser.add_argument("--nodes", type=int, default=100, help="Number of IoT/IoV nodes per run.")
    parser.add_argument("--duration", type=float, default=1000.0, help="Simulation duration in seconds.")
    parser.add_argument("--malicious-ratio", type=float, default=0.30, help="Fraction of malicious nodes.")
    parser.add_argument(
        "--selection-mode",
        choices=["epsilon_greedy", "softmax", "uniform"],
        default="epsilon_greedy",
        help="Provider selection mode during simulation.",
    )
    parser.add_argument("--epsilon", type=float, default=0.30, help="Exploration probability for epsilon_greedy.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1), help="Parallel worker processes.")
    parser.add_argument("--output-dir", type=str, default="data", help="Directory to write dataset files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    run_id = 0
    for scenario in args.scenarios:
        for rep in range(args.runs_per_scenario):
            run_seed = args.seed + run_id * 101
            jobs.append((
                run_id,
                scenario,
                rep,
                args.nodes,
                args.duration,
                args.malicious_ratio,
                args.selection_mode,
                args.epsilon,
                run_seed,
            ))
            run_id += 1

    t_start = time.perf_counter()
    results_by_id: Dict[int, Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]] = {}

    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(_run_job, j) for j in jobs]
            for fut in as_completed(futures):
                rid, scenario, rep, run_seed, inter_df, node_df, summary = fut.result()
                results_by_id[rid] = (inter_df, node_df, summary)
                print(
                    f"[run {rid:02d}] scenario={scenario:<13s} rep={rep} seed={run_seed} "
                    f"rows={len(inter_df):,} attacking={summary['attacking_interactions']:,} "
                    f"({summary['elapsed_sec']:.2f}s)",
                    flush=True,
                )
    else:
        for j in jobs:
            rid, scenario, rep, run_seed, inter_df, node_df, summary = _run_job(j)
            results_by_id[rid] = (inter_df, node_df, summary)
            print(
                f"[run {rid:02d}] scenario={scenario:<13s} rep={rep} seed={run_seed} "
                f"rows={len(inter_df):,} attacking={summary['attacking_interactions']:,} "
                f"({summary['elapsed_sec']:.2f}s)",
                flush=True,
            )

    ordered_ids = sorted(results_by_id.keys())
    interactions_df = pd.concat([results_by_id[i][0] for i in ordered_ids], ignore_index=True)
    nodes_df = pd.concat([results_by_id[i][1] for i in ordered_ids], ignore_index=True)
    summaries = [results_by_id[i][2] for i in ordered_ids]

    inter_path = out_dir / "interactions.csv"
    nodes_path = out_dir / "nodes.csv"
    meta_path = out_dir / "metadata.json"

    interactions_df.to_csv(inter_path, index=False)
    nodes_df.to_csv(nodes_path, index=False)

    meta = {
        "total_interactions": int(len(interactions_df)),
        "total_runs": len(ordered_ids),
        "total_elapsed_sec": round(time.perf_counter() - t_start, 3),
        "args": vars(args),
        "runs": summaries,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"\nSaved {len(interactions_df):,} interactions to {inter_path} "
        f"and {len(nodes_df):,} node records to {nodes_path} "
        f"in {meta['total_elapsed_sec']:.2f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
