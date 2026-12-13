"""Ant Colony Optimization for k new AS-to-DNS links, CAIDA variant A.

Reads the existing model (including a memory-mapped distance matrix) without
modifying the graph, delays or demand. Reports live progress and persists a
per-iteration CSV *during* the search, plus a final summary and figures.

Example, from project root:
    python -m src.aco --model data/variant_a --out out/aco_k3_monitored \
        --k 3 --ants 30 --iterations 80 --seed 42 --log-every 5
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Callable

import numpy as np

from src.build_aco_variant_a import asn_index, evaluate_solution, load_model


# Stable CSV schema. The original columns remain for compatibility.
HISTORY_FIELDS = [
    "iteration",
    "iteration_best_rtt_ms",
    "global_best_rtt_ms",
    "improvement_pct",
    "unique_solutions_evaluated",
    "iteration_mean_rtt_ms",
    "iteration_median_rtt_ms",
    "iteration_std_rtt_ms",
    "iteration_worst_rtt_ms",
    "iteration_improvement_ms",
    "best_iteration",
    "stagnation_iterations",
    "iteration_unique_solutions",
    "unique_solution_fraction",
    "distinct_selected_candidates",
    "candidate_diversity_fraction",
    "cache_hits_iteration",
    "new_evaluations_iteration",
    "cache_hit_ratio_cumulative",
    "sampling_entropy_normalized",
    "pheromone_entropy_normalized",
    "pheromone_max_to_mean",
    "iteration_time_s",
    "search_elapsed_s",
    "total_elapsed_s",
    "unique_evaluations_per_second",
]


def _reference_gains(model: dict, batch: int) -> tuple[np.ndarray, float]:
    """Compute exact k=1 gain per candidate for the fixed static heuristic."""
    matrix = model["distances"]
    if matrix is None:
        raise ValueError("ACO requires precomputed source_to_candidate_ms.npy")
    src = model["objective_source_indices"]
    cand = model["candidate_indices"]
    if matrix.shape != (len(src), len(cand)):
        raise ValueError("Matrix shape does not match model sources and candidates")
    weights = model["requests"][src].astype(np.float64)
    total = weights.sum()
    base = model["baseline"][src].astype(np.float64)
    if total <= 0 or np.any(weights <= 0) or not np.all(np.isfinite(base)):
        raise ValueError("Invalid fixed sources, traffic or baseline RTT")
    dns_idx = asn_index(model["asns"], int(model["metadata"]["dns_asn"]))
    if dns_idx is None:
        raise ValueError("DNS ASN missing from model")
    source_ms = model["node_ms"][src, None]
    dns_ms = float(model["node_ms"][dns_idx])
    gains = np.empty(len(cand), dtype=np.float64)
    for first in range(0, len(cand), batch):
        last = min(len(cand), first + batch)
        distances = np.asarray(matrix[:, first:last], dtype=np.float64)
        via = source_ms + distances + dns_ms
        improvements = np.maximum(base[:, None] - via, 0.0)
        gains[first:last] = np.dot(weights, improvements) / total
    return gains, float(np.average(base, weights=weights))


def _candidate_pool(gains: np.ndarray, candidate_asns: np.ndarray,
                    k: int, max_pool: int) -> np.ndarray:
    if k < 1 or k > len(gains):
        raise ValueError(f"k must be in [1, {len(gains)}]")
    if max_pool < 0:
        raise ValueError("--pool must be >= 0; 0 means no cap")
    # With min(base, via_1, ..., via_k), a zero-gain singleton cannot lower
    # any source's RTT in any combination. Include them only if needed for k.
    positive = np.flatnonzero(gains > 1e-9)
    pool = positive if len(positive) >= k else np.arange(len(gains))
    ranking = np.lexsort((candidate_asns[pool], -gains[pool]))
    pool = pool[ranking].astype(np.int32)
    if max_pool:
        if max_pool < k:
            raise ValueError("--pool cannot be smaller than --k")
        pool = pool[:max_pool]
    return pool


def _mean_rtt(model: dict, selected_matrix_columns: np.ndarray) -> float:
    """Canonical min-of-paths RTT objective, evaluated for all selected links."""
    src = model["objective_source_indices"]
    weighted_base = model["baseline"][src].astype(np.float64)
    if len(selected_matrix_columns):
        via = np.asarray(model["distances"][:, selected_matrix_columns], dtype=np.float64)
        nearest = np.min(via, axis=1)
        dns_idx = asn_index(model["asns"], int(model["metadata"]["dns_asn"]))
        if dns_idx is None:
            raise ValueError("DNS ASN missing")
        alternative = model["node_ms"][src] + nearest + model["node_ms"][dns_idx]
        weighted_base = np.minimum(weighted_base, alternative)
    return float(np.average(weighted_base, weights=model["requests"][src]))


def _ant_solution(rng: np.random.Generator, probabilities: np.ndarray,
                  k: int) -> tuple[int, ...]:
    return tuple(sorted(int(x) for x in rng.choice(
        len(probabilities), size=k, replace=False, p=probabilities
    )))


def _normalized_entropy(probabilities: np.ndarray) -> float:
    """Shannon entropy divided by log(pool_size), in [0,1] if pool>1."""
    if len(probabilities) < 2:
        return 0.0
    nonzero = probabilities[probabilities > 0]
    return float(-np.sum(nonzero * np.log(nonzero)) / np.log(len(probabilities)))


def run_aco(model: dict, *, k: int = 3, ants: int = 30, iterations: int = 80,
            alpha: float = 1.0, beta: float = 2.0, evaporation: float = 0.15,
            deposit: float = 1.0, elite_fraction: float = 0.2,
            best_weight: float = 2.0, exploration: float = 0.03,
            pool_size: int = 0, batch: int = 256, seed: int = 42,
            log_every: int = 5,
            on_iteration: Callable[[dict], None] | None = None,
            ) -> tuple[dict, list[dict]]:
    """Run elitist Ant System, collecting exact per-iteration metrics.

    ``on_iteration`` receives each complete history row as soon as it is
    available, allowing real-time CSV persistence without waiting for finish.
    """
    if min(k, ants, iterations, batch, log_every) < 1:
        raise ValueError("k, ants, iterations, batch, log-every must be positive")
    if seed < 0 or min(alpha, beta, best_weight) < 0 or deposit <= 0:
        raise ValueError("Invalid seed/alpha/beta/deposit/best-weight")
    if not (0 < evaporation < 1 and 0 < elite_fraction <= 1):
        raise ValueError("evaporation must be (0,1); elite_fraction must be (0,1]")
    if not 0 <= exploration <= 1:
        raise ValueError("exploration must be [0,1]")
    if not np.all(np.isfinite([
        alpha, beta, evaporation, deposit, elite_fraction, best_weight, exploration
    ])):
        raise ValueError("ACO hyperparameters must be finite")
    if model["distances"] is None:
        raise ValueError("A precomputed source-to-candidate matrix is required")

    begin = perf_counter()
    print("ACO: computing single-candidate gains and preparing candidate pool...",
          file=sys.stderr, flush=True)
    gains, baseline = _reference_gains(model, batch)
    cand = model["candidate_indices"]
    candidate_asns = model["asns"][cand]
    pool = _candidate_pool(gains, candidate_asns, k, pool_size)
    pool_asns = candidate_asns[pool]
    pool_gains = gains[pool]
    scale = float(gains.max())
    heuristic = 1e-3 + pool_gains / scale if scale > 0 else np.ones(len(pool))
    pheromone = np.ones(len(pool), dtype=np.float64)
    rng = np.random.default_rng(seed)
    elite_count = max(1, int(np.ceil(ants * elite_fraction)))
    setup_s = perf_counter() - begin
    search_start = perf_counter()
    print(f"ACO: {len(pool):,} candidates in pool; preparation {setup_s:.2f}s; "
          f"{ants} ants x {iterations} iterations; k={k}",
          file=sys.stderr, flush=True)

    cache: dict[tuple[int, ...], float] = {}
    overall_best: tuple[int, ...] | None = None
    overall_score = baseline
    best_iteration = 0
    time_to_best_s = 0.0
    cache_hits_total = 0
    history: list[dict] = []

    for iteration in range(1, iterations + 1):
        iteration_start = perf_counter()
        desirability = pheromone ** alpha * heuristic ** beta
        if not np.all(np.isfinite(desirability)) or desirability.sum() <= 0:
            raise ValueError("Invalid probabilities; adjust alpha/beta/deposit")
        probabilities = desirability / desirability.sum()
        probabilities = (1 - exploration) * probabilities + exploration / len(pool)
        probabilities /= probabilities.sum()
        sampling_entropy = _normalized_entropy(probabilities)

        solutions: list[tuple[float, tuple[int, ...]]] = []
        hits = 0
        for _ in range(ants):
            sol = _ant_solution(rng, probabilities, k)
            if sol in cache:
                hits += 1
            else:
                columns = pool[np.asarray(sol, dtype=np.int32)]
                cache[sol] = _mean_rtt(model, columns)
            solutions.append((cache[sol], sol))
        cache_hits_total += hits

        scores = np.asarray([score for score, _ in solutions], dtype=np.float64)
        unique_sol = len({sol for _, sol in solutions})
        selected = np.fromiter((c for _, sol in solutions for c in sol), dtype=np.int32)
        distinct_cand = int(len(np.unique(selected)))
        solutions.sort(key=lambda x: (
            x[0], tuple(sorted(map(int, pool_asns[list(x[1])])))
        ))
        current_score, current_solution = solutions[0]
        previous_best = overall_score
        if overall_best is None or current_score < overall_score - 1e-10:
            overall_score = current_score
            overall_best = current_solution
            best_iteration = iteration
            time_to_best_s = perf_counter() - begin

        # Same pheromone-update procedure as the initial implementation.
        pheromone *= 1 - evaporation
        for score, sol in solutions[:elite_count]:
            quality = max(0.0, baseline - score) / max(scale, 1e-12)
            pheromone[list(sol)] += deposit * quality / elite_count
        if overall_best is not None:
            quality = max(0.0, baseline - overall_score) / max(scale, 1e-12)
            pheromone[list(overall_best)] += deposit * best_weight * quality
        np.clip(pheromone, 0.02, 100.0, out=pheromone)

        pheromone_entropy = _normalized_entropy(pheromone / pheromone.sum())
        iteration_s = perf_counter() - iteration_start
        search_s = perf_counter() - search_start
        elapsed_s = perf_counter() - begin
        new_evaluations = ants - hits
        row = {
            "iteration": iteration,
            "iteration_best_rtt_ms": float(current_score),
            "global_best_rtt_ms": float(overall_score),
            "improvement_pct": float(100 * (baseline - overall_score) / baseline),
            "unique_solutions_evaluated": len(cache),
            "iteration_mean_rtt_ms": float(np.mean(scores)),
            "iteration_median_rtt_ms": float(np.median(scores)),
            "iteration_std_rtt_ms": float(np.std(scores)),
            "iteration_worst_rtt_ms": float(np.max(scores)),
            "iteration_improvement_ms": float(max(0.0, previous_best - overall_score)),
            "best_iteration": best_iteration,
            "stagnation_iterations": iteration - best_iteration,
            "iteration_unique_solutions": unique_sol,
            "unique_solution_fraction": float(unique_sol / ants),
            "distinct_selected_candidates": distinct_cand,
            "candidate_diversity_fraction": float(distinct_cand / min(len(pool), ants * k)),
            "cache_hits_iteration": hits,
            "new_evaluations_iteration": new_evaluations,
            "cache_hit_ratio_cumulative": float(cache_hits_total / (ants * iteration)),
            "sampling_entropy_normalized": sampling_entropy,
            "pheromone_entropy_normalized": pheromone_entropy,
            "pheromone_max_to_mean": float(pheromone.max() / pheromone.mean()),
            "iteration_time_s": iteration_s,
            "search_elapsed_s": search_s,
            "total_elapsed_s": elapsed_s,
            "unique_evaluations_per_second": float(len(cache) / search_s) if search_s > 0 else 0.0,
        }
        history.append(row)
        if on_iteration is not None:
            on_iteration(row)
        if iteration == 1 or iteration == iterations or iteration % log_every == 0:
            print(
                f"ACO {iteration:>4}/{iterations} | {elapsed_s:7.2f}s elapsed "
                f"({iteration_s:.2f}s/iter) | "
                f"best {overall_score:.6f} ms ({row['improvement_pct']:.4f}%) | "
                f"mean {row['iteration_mean_rtt_ms']:.6f} | "
                f"diversity {row['unique_solution_fraction']:.1%} | "
                f"stagnation {row['stagnation_iterations']} | "
                f"evaluated {len(cache)} unique",
                file=sys.stderr, flush=True,
            )

    assert overall_best is not None
    selected_asns = sorted(map(int, pool_asns[list(overall_best)]))
    canonical = evaluate_solution(model, selected_asns)
    if abs(canonical["objective_mean_rtt_ms"] - overall_score) > 1e-6:
        raise AssertionError("ACO fitness disagrees with variant A evaluator")

    best_by_k1 = int(np.lexsort((candidate_asns, -gains))[0])
    # Removing a selected AS quantifies its unique marginal contribution to
    # the complete k-link solution, which need not equal its standalone gain.
    candidate_contributions = []
    for asn in selected_asns:
        without = [x for x in selected_asns if x != asn]
        removed_score = float(evaluate_solution(model, without)["objective_mean_rtt_ms"])
        candidate_col = int(np.searchsorted(candidate_asns, asn))
        candidate_contributions.append({
            "asn": asn,
            "standalone_gain_ms": float(gains[candidate_col]),
            "marginal_gain_in_best_set_ms": float(max(0.0, removed_score - overall_score)),
        })

    search_s = perf_counter() - search_start
    total_s = perf_counter() - begin
    summary = {
        "algorithm": "rank_based_elitist_ant_system",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_dir": str(model["path"]),
        "dns_asn": int(model["metadata"]["dns_asn"]),
        "k": k,
        "selected_asns": selected_asns,
        "candidate_contributions": candidate_contributions,
        "n_added_connections": len(selected_asns),
        "baseline_mean_rtt_ms": float(baseline),
        "best_mean_rtt_ms": float(canonical["objective_mean_rtt_ms"]),
        "improvement_ms": float(canonical["improvement_ms"]),
        "improvement_pct": float(canonical["improvement_pct"]),
        "objective_sources": int(model["metadata"]["objective_source_count"]),
        "objective_requests_per_day": int(model["metadata"]["objective_requests_per_day"]),
        "excluded_unreachable_sources": int(model["metadata"]["excluded_unreachable_source_count"]),
        "all_candidates": int(len(cand)),
        "candidates_with_positive_k1_gain": int(np.count_nonzero(gains > 1e-9)),
        "aco_pool_size": int(len(pool)),
        "k1_best_reference_asn": int(candidate_asns[best_by_k1]),
        "k1_best_reference_rtt_ms": float(baseline - gains[best_by_k1]),
        "number_of_unique_evaluations": len(cache),
        "number_of_cache_hits": cache_hits_total,
        "best_iteration": best_iteration,
        "timing": {
            "preprocessing_s": setup_s,
            "search_s": search_s,
            "total_run_s": total_s,
            "time_to_best_s": time_to_best_s,
            "average_iteration_s": float(np.mean([r["iteration_time_s"] for r in history])),
            "unique_evaluations_per_search_second": float(len(cache) / search_s) if search_s else 0.0,
        },
        "final_population": {
            "mean_rtt_ms": history[-1]["iteration_mean_rtt_ms"],
            "std_rtt_ms": history[-1]["iteration_std_rtt_ms"],
            "unique_solution_fraction": history[-1]["unique_solution_fraction"],
            "pheromone_entropy_normalized": history[-1]["pheromone_entropy_normalized"],
        },
        "parameters": {
            "ants": ants, "iterations": iterations, "alpha": alpha,
            "beta": beta, "evaporation": evaporation, "deposit": deposit,
            "elite_fraction": elite_fraction, "best_weight": best_weight,
            "exploration": exploration, "pool": pool_size,
            "batch": batch, "seed": seed, "log_every": log_every,
        },
        "objective": "Fixed demand-weighted mean synthetic RTT for baseline-reachable sources only; no penalty",
        "is_proven_global_optimum": False,
        "note": "k>1 result is heuristic, not proven optimal. RTT values are synthetic; BGP path policies are not modeled. Runtime uses perf_counter wall time and depends on hardware/cache.",
    }
    return summary, history


def _save_source_impact(model: dict, selected_asns: list[int], out_dir: Path) -> dict:
    """Save per-source before/after modeled RTT for later analysis."""
    src = model["objective_source_indices"]
    asns = model["asns"]
    candidate_ids = model["candidate_indices"]
    chosen_columns = []
    for asn in selected_asns:
        idx = asn_index(asns, asn)
        if idx is None:
            raise ValueError(f"Selected AS{asn} absent")
        col = int(np.searchsorted(candidate_ids, idx))
        if col >= len(candidate_ids) or candidate_ids[col] != idx:
            raise ValueError(f"Selected AS{asn} not in candidate set")
        chosen_columns.append(col)
    baseline = model["baseline"][src].astype(np.float64)
    after = baseline.copy()
    if chosen_columns:
        nearest = np.min(np.asarray(model["distances"][:, chosen_columns], dtype=np.float64), axis=1)
        dns_idx = asn_index(asns, int(model["metadata"]["dns_asn"]))
        after = np.minimum(after, model["node_ms"][src] + nearest + model["node_ms"][dns_idx])
    delta = np.maximum(0.0, baseline - after)
    affected = delta > 1e-9
    requests = model["requests"][src]
    with (out_dir / "source_impact.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("asn", "requests_per_day", "baseline_rtt_ms",
                         "best_rtt_ms", "improvement_ms", "improved"))
        for idx, base, result, gain, hit, req in zip(
            src, baseline, after, delta, affected, requests
        ):
            writer.writerow((int(asns[idx]), int(req), f"{base:.12f}",
                             f"{result:.12f}", f"{gain:.12f}", int(hit)))
    total_req = int(requests.sum())
    improved_req = int(requests[affected].sum())
    return {
        "improved_source_count": int(affected.sum()),
        "improved_requests_per_day": improved_req,
        "improved_request_fraction_pct": float(100 * improved_req / total_req) if total_req else 0.0,
        "max_individual_rtt_improvement_ms": float(delta.max(initial=0.0)),
    }


def _plot_history(out_dir: Path, summary: dict, history: list[dict]) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipped PNG charts", file=sys.stderr)
        return []

    x = np.asarray([r["iteration"] for r in history])
    xs = np.asarray([r["total_elapsed_s"] for r in history])
    best = [r["global_best_rtt_ms"] for r in history]
    iter_best = [r["iteration_best_rtt_ms"] for r in history]
    mean = [r["iteration_mean_rtt_ms"] for r in history]
    files = []

    fig, ax = plt.subplots(figsize=(8.5, 4.7))
    ax.plot(x, best, label="Global best", linewidth=2)
    ax.plot(x, iter_best, label="Iteration best", alpha=0.65)
    ax.plot(x, mean, label="Iteration mean", alpha=0.65)
    ax.axhline(summary["baseline_mean_rtt_ms"], linestyle="--", linewidth=1,
               label="Baseline")
    ax.set(xlabel="Iteration", ylabel="Weighted synthetic RTT, ms",
           title=f"ACO convergence, k={summary['k']}")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "convergence.png", dpi=160)
    plt.close(fig)
    files.append("convergence.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.7))
    ax.plot(xs, best, linewidth=2)
    ax.set(xlabel="Elapsed run time, s (including preparation)",
           ylabel="Best synthetic RTT, ms", title="ACO: time to quality")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "time_to_quality.png", dpi=160)
    plt.close(fig)
    files.append("time_to_quality.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.7))
    ax.plot(x, [r["unique_solution_fraction"] for r in history],
            label="Unique solutions / ants")
    ax.plot(x, [r["candidate_diversity_fraction"] for r in history],
            label="Distinct AS / min(pool, ant choices)")
    ax.plot(x, [r["sampling_entropy_normalized"] for r in history],
            label="Normalized sampling entropy", alpha=0.8)
    ax.set(xlabel="Iteration", ylabel="Fraction / normalized entropy",
           title="ACO exploration and population diversity", ylim=(-0.03, 1.03))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "diversity.png", dpi=160)
    plt.close(fig)
    files.append("diversity.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.7))
    ax.plot(x, [r["iteration_time_s"] for r in history],
            label="Iteration time")
    ax.set(xlabel="Iteration", ylabel="Elapsed time, s",
           title="ACO per-iteration runtime")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "iteration_time.png", dpi=160)
    plt.close(fig)
    files.append("iteration_time.png")
    return files


def save_results(out_dir: Path, summary: dict, history: list[dict],
                 model: dict, *, history_already_saved: bool = False) -> None:
    """Write completed result, source impact, diagnostics and PNG figures."""
    export_begin = perf_counter()
    out_dir = Path(out_dir)
    if out_dir.exists():
        existing = {p.name for p in out_dir.iterdir()}
        allowed = {"history.csv"} if history_already_saved else set()
        if existing - allowed:
            raise FileExistsError(f"Output directory is not empty: {out_dir}")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    if not history_already_saved:
        with (out_dir / "history.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
            writer.writeheader()
            writer.writerows(history)

    source_stats = _save_source_impact(model, summary["selected_asns"], out_dir)
    summary["impact"] = source_stats
    summary["result_files"] = ["summary.json", "history.csv", "source_impact.csv"]
    images = _plot_history(out_dir, summary, history)
    summary["result_files"].extend(images)
    summary["timing"]["result_export_s"] = float(perf_counter() - export_begin)
    summary["timing"]["total_with_export_s"] = (
        summary["timing"]["total_run_s"] + summary["timing"]["result_export_s"]
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="ACO for k AS-to-DNS links with live runtime/convergence metrics")
    parser.add_argument("--model", type=Path, default=Path("data/variant_a"))
    parser.add_argument("--out", type=Path, default=Path("out/aco_k3"))
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--ants", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--evaporation", type=float, default=0.15)
    parser.add_argument("--deposit", type=float, default=1.0)
    parser.add_argument("--elite-fraction", type=float, default=0.2)
    parser.add_argument("--best-weight", type=float, default=2.0)
    parser.add_argument("--exploration", type=float, default=0.03)
    parser.add_argument("--pool", type=int, default=0, help="0=all positive-gain candidates")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=5,
                        help="Print live metrics every N iterations (history.csv updates every iteration)")
    args = parser.parse_args()

    output = args.out.resolve()
    model = args.model.resolve()
    if output == model or model in output.parents or output in model.parents:
        parser.error("--out must be separate from --model")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"Output directory is not empty: {args.out}; choose a new --out")

    loaded = load_model(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        f.flush()

        def persist_row(row: dict) -> None:
            writer.writerow(row)
            f.flush()  # Useful for tail -f and incremental plotting.

        summary, history = run_aco(
            loaded, k=args.k, ants=args.ants, iterations=args.iterations,
            alpha=args.alpha, beta=args.beta, evaporation=args.evaporation,
            deposit=args.deposit, elite_fraction=args.elite_fraction,
            best_weight=args.best_weight, exploration=args.exploration,
            pool_size=args.pool, batch=args.batch, seed=args.seed,
            log_every=args.log_every, on_iteration=persist_row,
        )
    save_results(args.out, summary, history, loaded, history_already_saved=True)
    print("\nAnt Colony Optimization — variant A")
    print(f"DNS AS: AS{summary['dns_asn']}; k={summary['k']}")
    print("Selected ASNs:", ", ".join(f"AS{x}" for x in summary["selected_asns"]))
    print(f"Baseline RTT: {summary['baseline_mean_rtt_ms']:.6f} ms")
    print(f"Best RTT:     {summary['best_mean_rtt_ms']:.6f} ms")
    print(f"Improvement:  {summary['improvement_ms']:.6f} ms "
          f"({summary['improvement_pct']:.6f}%)")
    print(f"Best first found at iteration {summary['best_iteration']} "
          f"after {summary['timing']['time_to_best_s']:.2f}s")
    print(f"Runtime (preparation + search): {summary['timing']['total_run_s']:.2f}s; "
          f"unique evaluations: {summary['number_of_unique_evaluations']:,}")
    print(f"Sources improved: {summary['impact']['improved_source_count']:,}; "
          f"traffic affected: {summary['impact']['improved_request_fraction_pct']:.2f}%")
    print(f"ACO candidate pool: {summary['aco_pool_size']:,} of {summary['all_candidates']:,}")
    print(f"Results directory: {args.out}")


if __name__ == "__main__":
    main()
