"""Prepare a top-traffic CAIDA graph and a reusable model for future ACO.

Input: an existing CAIDA CSR and a ranked daily DNS-requests CSV.
Output: a new induced CSR, per-AS traffic and synthetic node delays,
all-to-one baseline RTT, and a source-to-candidate distance matrix.

No existing graph is modified. No BGP path feasibility is claimed.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra

from src.graph import (
    DOWNSTREAM, PEER, UPSTREAM, TYPE_NAMES,
    file_sha256, induced_subgraph, load_graph,
)
from src.check_top_asns import load_ranked


def asn_index(asns: np.ndarray, asn: int) -> int | None:
    index = int(np.searchsorted(asns, asn))
    if index < len(asns) and int(asns[index]) == asn:
        return index
    return None


def weighted_graph(graph: sparse.csr_matrix, node_ms: np.ndarray) -> sparse.csr_matrix:
    """The cost of u->v is the synthetic delay of the destination vertex v."""
    return sparse.csr_matrix(
        (node_ms[graph.indices].astype(np.float64),
         graph.indices.copy(), graph.indptr.copy()),
        shape=graph.shape,
    )


def rtt_to_dns(graph: sparse.csr_matrix, node_ms: np.ndarray, dns_idx: int) -> np.ndarray:
    """Minimum sum of node costs, counting each path vertex once.

    This is a synthetic RTT *proxy*, not a measured physical RTT.
    RTT(dns,dns)=0 by definition (no network journey).
    """
    if len(node_ms) != graph.shape[0] or np.any(node_ms <= 0) or not np.all(np.isfinite(node_ms)):
        raise ValueError("Every graph vertex needs a finite, positive delay")
    reverse = weighted_graph(graph, node_ms).transpose().tocsr()
    costs = np.asarray(dijkstra(reverse, directed=True, indices=dns_idx), dtype=np.float64)
    results = costs + node_ms
    results[dns_idx] = 0.0
    return results


def build_model(
    graph_dir: Path,
    ranked_csv: Path,
    output_dir: Path,
    dns_asn: int,
    top: int = 3632,
    seed: int = 42,
    min_ms: float = 1.0,
    max_ms: float = 30.0,
    batch: int = 128,
) -> dict:
    graph_dir, ranked_csv, output_dir = map(Path, (graph_dir, ranked_csv, output_dir))
    if top < 1 or batch < 1 or seed < 0 or not (0 < min_ms <= max_ms) or not np.isfinite(min_ms + max_ms):
        raise ValueError("Require top/batch > 0, seed >= 0, and finite 0 < min_ms <= max_ms")
    if dns_asn < 0 or dns_asn > 4294967295:
        raise ValueError("DNS ASN out of range")
    if output_dir.resolve() == graph_dir.resolve() or graph_dir.resolve() in output_dir.resolve().parents:
        raise ValueError("Output cannot be the input graph directory or a child of it")
    if output_dir.resolve() == ranked_csv.resolve():
        raise ValueError("Output cannot overwrite the ranked CSV")
    if output_dir.exists() and any(p.name != ".gitkeep" for p in output_dir.iterdir()):
        raise FileExistsError(f"Output is not empty: {output_dir}; choose another --out")

    parent_graph, parent_types, parent_asns = load_graph(graph_dir)
    if parent_graph.shape != (len(parent_asns), len(parent_asns)) or np.any(np.diff(parent_asns) <= 0):
        raise ValueError("Parent CSR mapping must be square and have strictly sorted ASNs")
    dns_parent = asn_index(parent_asns, dns_asn)
    if dns_parent is None:
        raise ValueError(f"DNS AS{dns_asn} is absent from {graph_dir}; select a graph containing it")

    ranked = load_ranked(ranked_csv)
    if top > len(ranked):
        raise ValueError(f"Requested top-{top}, but ranked CSV has {len(ranked)} rows")
    selected = ranked[:top]
    selected_asns = np.array([a for a, _ in selected], dtype=np.int64)
    present_flags = np.isin(selected_asns, parent_asns)
    present = [(a, q) for (a, q), found in zip(selected, present_flags) if found]
    missing = [(a, q) for (a, q), found in zip(selected, present_flags) if not found]
    if not present:
        raise ValueError("No selected source ASN is present in the input graph")

    present_requests = {a: q for a, q in present}
    requested_asns = np.unique(np.array([*present_requests.keys(), dns_asn], dtype=np.int64))
    graph, edge_types, asns, unexpectedly_missing = induced_subgraph(
        parent_graph, parent_types, parent_asns, requested_asns
    )
    if len(unexpectedly_missing):
        raise AssertionError("Expected selected nodes are absent from the induced graph")
    dns_idx = asn_index(asns, dns_asn)
    assert dns_idx is not None

    source_indices = np.array([i for i, a in enumerate(asns) if int(a) in present_requests], dtype=np.int32)
    candidate_indices = np.array([i for i, a in enumerate(asns) if i != dns_idx], dtype=np.int32)
    requests = np.array([present_requests.get(int(a), 0) for a in asns], dtype=np.int64)

    # Draw once for the parent graph, then slice: identical ASN has identical cost
    # in parent and induced subgraph during reachability comparisons.
    rng = np.random.default_rng(seed)
    parent_node_ms = rng.uniform(min_ms, max_ms, size=len(parent_asns)).astype(np.float64)
    node_ms = parent_node_ms[np.searchsorted(parent_asns, asns)]

    baseline = rtt_to_dns(graph, node_ms, dns_idx)
    parent_baseline = rtt_to_dns(parent_graph, parent_node_ms, dns_parent)
    parent_source_rtt = parent_baseline[np.searchsorted(parent_asns, asns[source_indices])]
    reduced_source_rtt = baseline[source_indices]
    if np.any(np.isfinite(reduced_source_rtt) & ~np.isfinite(parent_source_rtt)):
        raise AssertionError("Induced graph unexpectedly gained reachability")

    weak_components, labels = connected_components(graph, directed=True, connection="weak")
    component_sizes = np.bincount(labels, minlength=weak_components)
    total_requests = sum(q for _, q in ranked)
    selected_requests = sum(q for _, q in selected)
    found_requests = sum(q for _, q in present)
    source_requests = requests[source_indices]
    reached = np.isfinite(reduced_source_rtt)
    parent_reached = np.isfinite(parent_source_rtt)
    covered_reqs = int(source_requests[reached].sum())
    penalty = float(len(asns) * node_ms.max() + 1.0)  # > every finite simple-path RTT
    base_penalty_rtt = np.where(reached, reduced_source_rtt, penalty)

    metadata = {
        "format": "csr_aligned_v1",
        "operation": "top_traffic_aco_node_delay_model",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_graph_dir": str(graph_dir),
        "input_graph_file_sha256": {name: file_sha256(graph_dir / name) for name in ("graph.npz", "edge_types.npy", "asn_ids.npy")},
        "ranked_csv_filename": ranked_csv.name,
        "ranked_csv_sha256": file_sha256(ranked_csv),
        "dns_asn": int(dns_asn),
        "dns_asn_is_traffic_source": bool(dns_asn in present_requests),
        "top_n": int(top),
        "ranked_total_asns": int(len(ranked)),
        "ranked_total_requests_per_day": int(total_requests),
        "top_requests_per_day": int(selected_requests),
        "top_traffic_pct": 100 * selected_requests / total_requests if total_requests else 0.0,
        "present_source_count": len(present),
        "missing_top_source_count": len(missing),
        "present_source_requests_per_day": int(found_requests),
        "present_traffic_pct_of_all": 100 * found_requests / total_requests if total_requests else 0.0,
        "missing_top_requests_per_day": int(selected_requests - found_requests),
        "n_vertices": int(len(asns)),
        "n_directed_arcs": int(graph.nnz),
        "n_unique_as_relationships": int(graph.nnz // 2),
        "provider_customer_relationships": int(np.count_nonzero(edge_types == UPSTREAM)),
        "peer_relationships": int(np.count_nonzero(edge_types == PEER) // 2),
        "directed_arc_types": {TYPE_NAMES[t]: int(np.count_nonzero(edge_types == t)) for t in (UPSTREAM, DOWNSTREAM, PEER)},
        "type_codes": {TYPE_NAMES[t]: t for t in (UPSTREAM, DOWNSTREAM, PEER)},
        "source_count": int(len(source_indices)),
        "candidate_count": int(len(candidate_indices)),
        "weak_components": int(weak_components),
        "largest_weak_component": int(component_sizes.max()),
        "isolated_vertices": int(np.count_nonzero(np.diff(graph.indptr) == 0)),
        "sources_reachable_in_parent": int(parent_reached.sum()),
        "sources_reachable_in_reduced": int(reached.sum()),
        "sources_newly_unreachable": int(np.count_nonzero(parent_reached & ~reached)),
        "requests_reachable_in_reduced": int(covered_reqs),
        "reachable_traffic_pct_of_all": 100 * covered_reqs / total_requests if total_requests else 0.0,
        "rtt_model": {
            "measured": False,
            "definition": "For a nonempty path, synthetic RTT is the sum of node_ms of every vertex on that path, endpoints included; RTT(D,D)=0. Vertex costs are fixed across ACO solutions.",
            "distribution": "uniform",
            "seed": int(seed),
            "min_ms": float(min_ms),
            "max_ms": float(max_ms),
            "new_link": "Bidirectional c<->D; no additional link cost; the same endpoint node costs are used. Existing edges unchanged.",
            "path_policy": "Minimum modeled cost in the induced CAIDA graph; not BGP valley-free validated.",
        },
        "optimization_model": {
            "fitness": "Weighted mean synthetic RTT over selected sources; disconnected sources receive a fixed penalty greater than any finite simple-path RTT.",
            "unreachable_penalty_ms": penalty,
            "fit_denominator_requests_per_day": int(found_requests),
            "candidate_set": "All modeled ASNs except the DNS ASN; new candidate connects directly to DNS ASN.",
            "source_to_candidate_ms": "For source s and candidate c: cost of shortest s->c path EXCLUDING source node cost; use rtt_via_c(s) = node_ms[s] + dist_enter[s,c] + node_ms[D].",
        },
        "note": "Only top traffic sources present in parent CSR plus DNS ASN are retained; all older graphs untouched. This is a synthetic proxy, not a physical RTT or a BGP route simulation.",
    }

    # Compute expensive pairwise source-to-candidate shortest paths in chunks.
    # The matrix makes subsequent ACO fitness evaluations fast without editing CSR.
    weighted = weighted_graph(graph, node_ms)
    n_sources, n_candidates = len(source_indices), len(candidate_indices)
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix_file = output_dir / "source_to_candidate_ms.npy"
    matrix = np.lib.format.open_memmap(matrix_file, mode="w+", dtype=np.float32,
                                       shape=(n_sources, n_candidates))
    for first in range(0, n_sources, batch):
        last = min(first + batch, n_sources)
        distances = dijkstra(weighted, directed=True, indices=source_indices[first:last])
        matrix[first:last, :] = distances[:, candidate_indices].astype(np.float32)
    matrix.flush()
    del matrix

    sparse.save_npz(output_dir / "graph.npz", graph)
    np.save(output_dir / "edge_types.npy", edge_types)
    np.save(output_dir / "asn_ids.npy", asns)
    np.save(output_dir / "requests_per_day.npy", requests)
    np.save(output_dir / "node_rtt_ms.npy", node_ms)
    np.save(output_dir / "baseline_rtt_ms.npy", baseline)
    np.save(output_dir / "source_indices.npy", source_indices)
    np.save(output_dir / "candidate_indices.npy", candidate_indices)

    with (output_dir / "missing_top_asns.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(("asn", "requests_per_day"))
        w.writerows(missing)
    with (output_dir / "source_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(("asn", "requests_per_day", "node_rtt_ms", "baseline_rtt_ms", "parent_rtt_ms", "reachable_in_top99"))
        for i, base_rtt in zip(source_indices, parent_source_rtt):
            rtt = baseline[i]
            w.writerow((int(asns[i]), int(requests[i]), f"{node_ms[i]:.6f}",
                        f"{rtt:.6f}" if np.isfinite(rtt) else "",
                        f"{base_rtt:.6f}" if np.isfinite(base_rtt) else "",
                        int(np.isfinite(rtt))))

    metadata["baseline_penalized_mean_ms"] = float(np.average(base_penalty_rtt, weights=source_requests)) if found_requests else None
    metadata["baseline_reachable_weighted_mean_ms"] = (float(np.average(reduced_source_rtt[reached], weights=source_requests[reached]))
                                                    if np.any(reached) and np.any(source_requests[reached]) else None)
    (output_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return metadata


def load_model(output_dir: Path) -> dict:
    """Load the model; the big distance matrix is memory-mapped to avoid copying."""
    p = Path(output_dir)
    model = {
        "asns": np.load(p / "asn_ids.npy", allow_pickle=False),
        "requests": np.load(p / "requests_per_day.npy", allow_pickle=False),
        "node_ms": np.load(p / "node_rtt_ms.npy", allow_pickle=False),
        "baseline": np.load(p / "baseline_rtt_ms.npy", allow_pickle=False),
        "source_indices": np.load(p / "source_indices.npy", allow_pickle=False),
        "candidate_indices": np.load(p / "candidate_indices.npy", allow_pickle=False),
        "distances": np.load(p / "source_to_candidate_ms.npy", mmap_mode="r", allow_pickle=False),
        "metadata": json.loads((p / "metadata.json").read_text(encoding="utf-8")),
    }
    ns, nc = len(model["source_indices"]), len(model["candidate_indices"])
    if model["distances"].shape != (ns, nc):
        raise ValueError("Invalid precomputed distance matrix dimensions")
    return model


def evaluate_solution(model: dict, selected_asns: list[int]) -> dict:
    """Evaluate X without changing the saved CSR. Use one direct c<->DNS link per c."""
    if len(selected_asns) != len(set(selected_asns)):
        raise ValueError("Duplicate ASN in candidate selection")
    asns = model["asns"]
    candidate_indices = model["candidate_indices"]
    selected_cols = []
    for asn in selected_asns:
        position = asn_index(asns, int(asn))
        if position is None:
            raise ValueError(f"Selected AS{asn} is absent from model")
        col = int(np.searchsorted(candidate_indices, position))
        if col >= len(candidate_indices) or int(candidate_indices[col]) != position:
            raise ValueError(f"Selected AS{asn} is not a valid candidate (possibly DNS ASN)")
        selected_cols.append(col)

    source_idx = model["source_indices"]
    node_ms = model["node_ms"]
    dns_idx = asn_index(asns, int(model["metadata"]["dns_asn"]))
    assert dns_idx is not None
    best = model["baseline"][source_idx].astype(np.float64, copy=True)
    if selected_cols:
        # min RTT(s,c -> NEW_LINK -> DNS) over all chosen candidate ASNs.
        via = np.asarray(model["distances"][:, selected_cols], dtype=np.float64)
        best_via = np.min(via, axis=1)
        best = np.minimum(best, node_ms[source_idx] + best_via + node_ms[dns_idx])
    reached = np.isfinite(best)
    weights = model["requests"][source_idx].astype(np.float64)
    covered = int(weights[reached].sum())
    total = int(weights.sum())
    penalty = float(model["metadata"]["optimization_model"]["unreachable_penalty_ms"])
    objective = float(np.average(np.where(reached, best, penalty), weights=weights)) if total else None
    reachable_mean = float(np.average(best[reached], weights=weights[reached])) if covered else None
    return {
        "selected_asns": selected_asns,
        "n_added_connections": len(selected_asns),
        "objective_penalized_mean_ms": objective,
        "reachable_weighted_mean_ms": reachable_mean,
        "reachable_sources": int(reached.sum()),
        "unreachable_sources": int((~reached).sum()),
        "reachable_requests_per_day": covered,
        "reachable_fraction_selected_traffic": covered / total if total else None,
        "unreachable_penalty_ms": penalty,
    }


def main():
    parser = argparse.ArgumentParser(description="Build/evaluate a top-traffic synthetic-node-RTT model for future ACO")
    subs = parser.add_subparsers(dest="command", required=True)
    build = subs.add_parser("build", help="Create the model in a NEW directory")
    build.add_argument("--graph", type=Path, default=Path("data/pruned"))
    build.add_argument("--ranked", type=Path, default=Path("out/asn_requests/ranked_asn_requests.csv"))
    build.add_argument("--out", type=Path, default=Path("data/top99"))
    build.add_argument("--dns-asn", type=int, required=True)
    build.add_argument("--top", type=int, default=3632)
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--min-ms", type=float, default=1.0)
    build.add_argument("--max-ms", type=float, default=30.0)
    build.add_argument("--batch", type=int, default=128)
    evaluate = subs.add_parser("evaluate", help="Evaluate one selected combination without ACO")
    evaluate.add_argument("--model", type=Path, default=Path("data/top99"))
    evaluate.add_argument("--connect", type=int, nargs="*", default=[], help="Selected candidate ASNs (one direct edge each)")
    args = parser.parse_args()
    if args.command == "build":
        result = build_model(args.graph, args.ranked, args.out, args.dns_asn,
                             args.top, args.seed, args.min_ms, args.max_ms, args.batch)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        model = load_model(args.model)
        print(json.dumps(evaluate_solution(model, args.connect), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
