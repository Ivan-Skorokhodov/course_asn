"""Experiment 1: exhaustive k=1 search over variant A DNS connection candidates.

Uses the already computed source_to_candidate_ms.npy. The CSR and both
variant models remain unchanged. Scores exactly match evaluate_solution
for a single candidate (up to float64 summation differences).

Run from the repository root:
    python -m src.experiment_k1 --model data/variant_a --out out/aco_k1
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

from src.build_aco_variant_a import asn_index, evaluate_solution, load_model


def rank_candidates(model: dict, batch: int = 256) -> dict:
    """Score *every* candidate for one direct bidirectional link to DNS.

    Return arrays in ascending objective RTT order. The source set stays
    identical for every candidate; unreachable baseline sources are excluded
    by the existing variant A model, never assigned a penalty.
    """
    if batch < 1:
        raise ValueError("--batch must be a positive integer")
    matrix = model["distances"]
    if matrix is None:
        raise ValueError(
            "Variant A has no precomputed distance matrix. "
            "This experiment needs source_to_candidate_ms.npy. "
            "Rebuild a new variant A snapshot without --no-matrix."
        )

    asns = model["asns"]
    source_idx = model["objective_source_indices"]
    candidates = model["candidate_indices"]
    req = model["requests"][source_idx].astype(np.int64)
    node_ms = model["node_ms"]
    base = model["baseline"][source_idx].astype(np.float64)
    dns_idx = asn_index(asns, int(model["metadata"]["dns_asn"]))
    if dns_idx is None:
        raise ValueError("DNS ASN missing from model")
    if len(source_idx) == 0 or np.any(req <= 0) or not np.all(np.isfinite(base)):
        raise ValueError("Objective sources must have positive requests and finite baseline RTT")
    expected = (len(source_idx), len(candidates))
    if matrix.shape != expected:
        raise ValueError(f"Invalid distance matrix shape: {matrix.shape} != {expected}")

    total_requests = int(req.sum())
    baseline = float(np.average(base, weights=req))
    dns_ms = float(node_ms[dns_idx])
    scores = np.empty(len(candidates), dtype=np.float64)
    weights_float = req.astype(np.float64)
    affected_count = np.empty(len(candidates), dtype=np.int32)
    affected_requests = np.empty(len(candidates), dtype=np.int64)
    source_ms = node_ms[source_idx, None]
    base_col = base[:, None]

    for start in range(0, len(candidates), batch):
        end = min(start + batch, len(candidates))
        # The matrix is float32 on disk and memory-mapped. Materialize only
        # a small slice in float64 to keep memory usage bounded.
        enter = np.asarray(matrix[:, start:end], dtype=np.float64)
        via = source_ms + enter + dns_ms
        best = np.minimum(base_col, via)
        scores[start:end] = np.dot(weights_float, best) / total_requests
        improved = via < base_col - 1e-9
        affected_count[start:end] = np.count_nonzero(improved, axis=0)
        affected_requests[start:end] = np.sum(
            improved * req[:, None], axis=0, dtype=np.int64
        )
        if start == 0 or end == len(candidates) or (start // batch) % 20 == 0:
            print(f"Scored {end:,}/{len(candidates):,} candidates", file=sys.stderr, flush=True)

    # min(baseline, new path) must never be worse; cancel any FP noise.
    scores = np.minimum(scores, baseline)
    improvements = np.maximum(0.0, baseline - scores)
    candidate_asns = asns[candidates]
    order = np.lexsort((candidate_asns, -improvements))

    # A directly adjacent ASN is a redundant new connection under the
    # agreed model; keep it in the exhaustive ranking, label it in the CSV.
    graph = sparse.load_npz(Path(model["path"]) / "graph.npz").tocsr()
    neighbors = graph.indices[graph.indptr[dns_idx]: graph.indptr[dns_idx + 1]]
    already_adjacent = np.isin(candidates, neighbors)

    return {
        "asn": candidate_asns[order],
        "objective_mean_rtt_ms": scores[order],
        "improvement_ms": improvements[order],
        "improvement_pct": 100 * improvements[order] / baseline if baseline > 0 else np.zeros(len(order)),
        "improved_sources": affected_count[order],
        "improved_requests_per_day": affected_requests[order],
        "already_connected_to_dns": already_adjacent[order],
        "baseline_mean_rtt_ms": baseline,
        "objective_sources": int(len(source_idx)),
        "objective_requests_per_day": total_requests,
        "dns_asn": int(model["metadata"]["dns_asn"]),
    }


def export_report(model: dict, results: dict, out: Path, print_top: int = 1,
                  verify_top: int = 1) -> dict:
    """Write complete ranking and a small JSON experiment report."""
    if print_top < 1 or verify_top < 0:
        raise ValueError("print-top must be >=1 and verify-top must be >=0")
    out = Path(out)
    model_root = Path(model["path"]).resolve()
    output_root = out.resolve()
    if output_root == model_root or model_root in output_root.parents:
        raise ValueError("Report output must stay outside the model directory")
    asns = results["asn"]
    if not len(asns):
        raise ValueError("No candidates")

    # Compare computed values to the canonical single-candidate evaluator.
    checks = []
    asns_to_check = list(map(int, asns[:verify_top]))
    for idx, asn in enumerate(asns_to_check):
        exact = evaluate_solution(model, [asn])
        difference = abs(exact["objective_mean_rtt_ms"] - float(results["objective_mean_rtt_ms"][idx]))
        if difference > 1e-6:
            raise AssertionError(f"AS{asn}: ranking disagrees with evaluator by {difference} ms")
        checks.append({"asn": asn, "passed": True, "absolute_difference_ms": float(difference)})

    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "k1_all_candidates.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("rank", "asn", "objective_mean_rtt_ms", "improvement_ms",
                         "improvement_pct", "improved_sources", "improved_requests_per_day",
                         "already_connected_to_dns"))
        for i in range(len(asns)):
            writer.writerow((
                i + 1, int(asns[i]),
                f"{results['objective_mean_rtt_ms'][i]:.12f}",
                f"{results['improvement_ms'][i]:.12f}",
                f"{results['improvement_pct'][i]:.12f}",
                int(results["improved_sources"][i]),
                int(results["improved_requests_per_day"][i]),
                int(results["already_connected_to_dns"][i]),
            ))

    summary = {
        "experiment": "exhaustive_k1_variant_a",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_dir": str(model["path"]),
        "model_operation": model["metadata"]["operation"],
        "model_built_at_utc": model["metadata"].get("built_at_utc"),
        "dns_asn": results["dns_asn"],
        "k": 1,
        "candidate_count": int(len(asns)),
        "objective_sources": results["objective_sources"],
        "objective_requests_per_day": results["objective_requests_per_day"],
        "excluded_unreachable_sources": int(model["metadata"]["excluded_unreachable_source_count"]),
        "baseline_mean_rtt_ms": results["baseline_mean_rtt_ms"],
        "best_asn": int(asns[0]),
        "best_objective_mean_rtt_ms": float(results["objective_mean_rtt_ms"][0]),
        "best_improvement_ms": float(results["improvement_ms"][0]),
        "best_improvement_pct": float(results["improvement_pct"][0]),
        "candidates_with_positive_improvement": int(np.count_nonzero(results["improvement_ms"] > 1e-9)),
        "ranked_csv": csv_path.name,
        "verification": checks,
        "note": "A complete k=1 search, not ACO. All source weights, vertex delays and the baseline-reachable source set are held fixed. No penalty for unreachable sources. RTT is synthetic.",
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False,
                                               indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"\nExperiment k=1; DNS AS{summary['dns_asn']}")
    print(f"Candidate count: {summary['candidate_count']:,}")
    print(f"Objective sources: {summary['objective_sources']:,}")
    print(f"Baseline mean synthetic RTT: {summary['baseline_mean_rtt_ms']:.6f} ms")
    print(f"Best candidate: AS{summary['best_asn']}")
    print(f"Best mean synthetic RTT: {summary['best_objective_mean_rtt_ms']:.6f} ms")
    print(f"Best improvement: {summary['best_improvement_ms']:.6f} ms ({summary['best_improvement_pct']:.6f}%)")
    print(f"\nTop {min(print_top, len(asns))} candidates:")
    print(f"{'rank':>5} {'ASN':>12} {'RTT, ms':>14} {'gain, ms':>14} {'gain, %':>12}")
    for i in range(min(print_top, len(asns))):
        print(f"{i + 1:5d} {int(asns[i]):12d} {results['objective_mean_rtt_ms'][i]:14.6f} "
              f"{results['improvement_ms'][i]:14.6f} {results['improvement_pct'][i]:12.6f}")
    print(f"\nFull ranking: {csv_path}")
    print(f"JSON summary:  {out / 'summary.json'}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1: brute-force all single-AS connections to DNS on variant A")
    parser.add_argument("--model", type=Path, default=Path("data/variant_a"))
    parser.add_argument("--out", type=Path, default=Path("out/aco_k1"))
    parser.add_argument("--batch", type=int, default=256, help="Candidate columns per block (RAM limit)")
    parser.add_argument("--print-top", type=int, default=1)
    parser.add_argument("--verify-top", type=int, default=1, help="Cross-check the best candidate with evaluate_solution")
    args = parser.parse_args()
    model = load_model(args.model)
    results = rank_candidates(model, args.batch)
    export_report(model, results, args.out, args.print_top, args.verify_top)


if __name__ == "__main__":
    main()
