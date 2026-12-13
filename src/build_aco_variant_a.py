"""Build variant A: keep the entire CAIDA CSR, put synthetic delays on ALL ASNs.

Routing graph: unchanged data/pruned (including intermediate/transit ASNs).
Traffic sources: top-ranked ASN entries that occur in the graph.
Objective sources: a FIXED subset reachable from DNS before any new links.
Objective: demand-weighted mean synthetic RTT; NO unreachability penalty.

Usage (from repository root)::

    python -m src.build_aco_variant_a build --dns-asn 43832
    python -m src.build_aco_variant_a evaluate --model data/variant_a
    python -m src.build_aco_variant_a evaluate --model data/variant_a --connect 12345

Variant B files and earlier CSR snapshots are never modified.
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
from scipy.sparse.csgraph import connected_components, dijkstra

from src.graph import DOWNSTREAM, PEER, UPSTREAM, TYPE_NAMES, file_sha256, load_graph
from src.check_top_asns import load_ranked


OUTPUT_FILES = (
    "graph.npz", "edge_types.npy", "asn_ids.npy", "requests_per_day.npy",
    "node_delay_ms.npy", "baseline_rtt_ms.npy", "source_indices.npy",
    "objective_source_indices.npy", "candidate_indices.npy",
    "vertex_metrics.csv", "missing_top_asns.csv", "excluded_sources.csv",
    "metadata.json",
)
MATRIX_FILE = "source_to_candidate_ms.npy"


def asn_index(asns: np.ndarray, asn: int) -> int | None:
    """Return the row/column index for a real ASN in a sorted ASN array."""
    i = int(np.searchsorted(asns, asn))
    return i if i < len(asns) and int(asns[i]) == asn else None


def make_weighted_graph(graph: sparse.csr_matrix, node_ms: np.ndarray) -> sparse.csr_matrix:
    """Cost of directed transition u->v equals the delay of vertex v."""
    return sparse.csr_matrix(
        (np.asarray(node_ms[graph.indices], dtype=np.float64),
         graph.indices.copy(), graph.indptr.copy()),
        shape=graph.shape,
    )


def baseline_rtt(graph: sparse.csr_matrix, node_ms: np.ndarray, dns_index: int) -> np.ndarray:
    """Minimum modeled RTT of every AS to DNS; inf if there is no path.

    For s != DNS: sum of node_ms on s->...->DNS, both endpoints included.
    RTT(DNS, DNS) = 0. This is a synthetic *RTT proxy*, not a measurement.
    """
    if node_ms.shape != (graph.shape[0],) or not np.all(np.isfinite(node_ms)) or np.any(node_ms <= 0):
        raise ValueError("Every vertex needs its own finite positive delay")
    if not 0 <= dns_index < graph.shape[0]:
        raise ValueError("DNS index out of graph range")
    reverse = make_weighted_graph(graph, node_ms).transpose().tocsr()
    result = np.asarray(dijkstra(reverse, directed=True, indices=dns_index), dtype=np.float64)
    result += node_ms  # reverse shortest paths exclude the original source vertex
    result[dns_index] = 0.0
    return result


def build_model(
    graph_dir: Path,
    ranked_csv: Path,
    output_dir: Path,
    dns_asn: int,
    top: int = 3632,
    seed: int = 42,
    min_ms: float = 1.0,
    max_ms: float = 50.0,
    batch: int = 32,
    precompute: bool = True,
) -> dict:
    """Build a NEW self-contained ACO input, preserving all original vertices/edges."""
    graph_dir, ranked_csv, output_dir = Path(graph_dir), Path(ranked_csv), Path(output_dir)
    if top < 1 or batch < 1 or seed < 0 or not np.isfinite([min_ms, max_ms]).all() or not (0 < min_ms <= max_ms):
        raise ValueError("Require positive top/batch, seed>=0 and 0<min-ms<=max-ms finite")
    if not 1 <= dns_asn <= 4294967295:
        raise ValueError("DNS ASN must be a positive 32-bit ASN")
    root = output_dir.resolve()
    sources = (graph_dir.resolve(), ranked_csv.resolve())
    if any(root == source or root in source.parents or source in root.parents for source in sources):
        raise ValueError("Output must be separate from input graph and CSV")
    if output_dir.exists() and any(p.name != ".gitkeep" for p in output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}; choose a new --out")

    graph, edge_types, asns = load_graph(graph_dir)
    n = len(asns)
    if graph.shape != (n, n) or not np.all(np.diff(asns) > 0) or graph.nnz != len(edge_types):
        raise ValueError("Source CSR, edge types and ASN mapping are inconsistent")
    dns_idx = asn_index(asns, dns_asn)
    if dns_idx is None:
        raise ValueError(f"DNS AS{dns_asn} is absent from {graph_dir}")

    ranked = load_ranked(ranked_csv)
    if top > len(ranked):
        raise ValueError(f"Requested top-{top}, but ranked CSV has {len(ranked)} rows")
    top_rows = ranked[:top]
    wanted_asns = np.asarray([a for a, _ in top_rows], dtype=np.int64)
    present_flags = np.isin(wanted_asns, asns)
    present = [row for row, flag in zip(top_rows, present_flags) if flag]
    missing = [row for row, flag in zip(top_rows, present_flags) if not flag]
    if not present:
        raise ValueError("No top-ranked ASN exists in this graph")
    requests = np.zeros(n, dtype=np.int64)
    for asn, count in present:
        requests[asn_index(asns, asn)] = count
    source_indices = np.flatnonzero(requests > 0).astype(np.int32)
    if not len(source_indices):
        raise ValueError("Top-ranked present sources have no positive requests")

    # The RNG call has the SAME order, shape and seed as variant B when
    # --graph=data/pruned: an ASN obtains exactly the same delay in A and B.
    node_ms = np.random.default_rng(seed).uniform(min_ms, max_ms, size=n).astype(np.float64)
    original_rtt = baseline_rtt(graph, node_ms, dns_idx)
    eligible = np.isfinite(original_rtt[source_indices])
    objective_sources = source_indices[eligible].copy()
    excluded_sources = source_indices[~eligible].copy()
    if not len(objective_sources):
        raise ValueError("No traffic source can reach DNS in baseline: objective undefined")
    if int(requests[objective_sources].sum()) == 0:
        raise ValueError("Zero denominator in weighted RTT objective")
    # Match the experimental candidate convention in variant B: all ASNs
    # except the existing DNS ASN. A candidate already adjacent to DNS
    # is allowed but cannot improve the path merely by duplicating an edge.
    candidate_indices = np.delete(np.arange(n, dtype=np.int32), dns_idx)

    n_comp, comp_labels = connected_components(graph, directed=True, connection="weak")
    comp_sizes = np.bincount(comp_labels, minlength=n_comp)
    total_req = sum(q for _, q in ranked)
    top_req = sum(q for _, q in top_rows)
    present_req = sum(q for _, q in present)
    objective_req = int(requests[objective_sources].sum())
    excluded_req = int(requests[excluded_sources].sum())
    baseline_mean = float(np.average(original_rtt[objective_sources], weights=requests[objective_sources]))
    matrix_bytes = int(len(objective_sources) * len(candidate_indices) * 4)

    # The source_to_candidate matrix is OPTIONAL and only contains the fixed
    # evaluation sources (not all 35k vertices). This avoids any fabricated
    # RTT values for disconnected sources and keeps the objective denominator
    # invariant as ACO modifies the topology.
    output_dir.mkdir(parents=True, exist_ok=True)
    if precompute:
        matrix = np.lib.format.open_memmap(
            output_dir / MATRIX_FILE, mode="w+", dtype=np.float32,
            shape=(len(objective_sources), len(candidate_indices)),
        )
        weighted = make_weighted_graph(graph, node_ms)
        for start in range(0, len(objective_sources), batch):
            end = min(start + batch, len(objective_sources))
            distances = np.atleast_2d(dijkstra(
                weighted, directed=True, indices=objective_sources[start:end]
            ))
            matrix[start:end, :] = distances[:, candidate_indices].astype(np.float32)
            if end == len(objective_sources) or start == 0 or (start // batch) % 10 == 0:
                print(f"Precomputing source->candidate distances: {end:,}/{len(objective_sources):,} sources", file=sys.stderr, flush=True)
        matrix.flush()
        del matrix

    # The original topology and edge type alignment are NOT re-filtered.
    sparse.save_npz(output_dir / "graph.npz", graph)
    np.save(output_dir / "edge_types.npy", edge_types)
    np.save(output_dir / "asn_ids.npy", asns)
    np.save(output_dir / "requests_per_day.npy", requests)
    np.save(output_dir / "node_delay_ms.npy", node_ms)
    np.save(output_dir / "baseline_rtt_ms.npy", original_rtt)
    np.save(output_dir / "source_indices.npy", source_indices)
    np.save(output_dir / "objective_source_indices.npy", objective_sources)
    np.save(output_dir / "candidate_indices.npy", candidate_indices)

    objective_mask = np.zeros(n, dtype=bool)
    objective_mask[objective_sources] = True
    with (output_dir / "vertex_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("asn", "requests_per_day", "node_delay_ms", "baseline_rtt_ms",
                         "is_top_source", "included_in_objective"))
        for i, asn in enumerate(asns):
            writer.writerow((int(asn), int(requests[i]), f"{node_ms[i]:.6f}",
                             f"{original_rtt[i]:.6f}" if np.isfinite(original_rtt[i]) else "",
                             int(requests[i] > 0), int(objective_mask[i])))
    with (output_dir / "missing_top_asns.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("asn", "requests_per_day"))
        writer.writerows(missing)
    with (output_dir / "excluded_sources.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("asn", "requests_per_day", "reason"))
        writer.writerows((int(asns[i]), int(requests[i]), "no_baseline_path_to_dns")
                         for i in excluded_sources)

    stats = {
        "format": "csr_aligned_v1",
        "operation": "aco_variant_a_full_transit_graph_node_delay",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_graph_dir": str(graph_dir),
        "input_graph_sha256": {f: file_sha256(graph_dir / f)
                                for f in ("graph.npz", "edge_types.npy", "asn_ids.npy")},
        "ranked_csv_filename": ranked_csv.name,
        "ranked_csv_sha256": file_sha256(ranked_csv),
        "dns_asn": dns_asn,
        "dns_asn_is_top_source": bool(requests[dns_idx] > 0),
        "top_n": top,
        "ranked_total_asns": len(ranked),
        "ranked_total_requests_per_day": int(total_req),
        "top_requests_per_day": int(top_req),
        "top_traffic_pct": 100 * top_req / total_req,
        "present_top_source_count": len(present),
        "missing_top_source_count": len(missing),
        "present_top_requests_per_day": int(present_req),
        "present_traffic_pct_of_all": 100 * present_req / total_req,
        "n_vertices": n,
        "n_directed_arcs": int(graph.nnz),
        "n_unique_as_relationships": int(graph.nnz // 2),
        "provider_customer_relationships": int(np.count_nonzero(edge_types == UPSTREAM)),
        "peer_relationships": int(np.count_nonzero(edge_types == PEER) // 2),
        "directed_arc_types": {TYPE_NAMES[t]: int(np.count_nonzero(edge_types == t))
                               for t in (UPSTREAM, DOWNSTREAM, PEER)},
        "type_codes": {TYPE_NAMES[t]: t for t in (UPSTREAM, DOWNSTREAM, PEER)},
        "weak_components": int(n_comp),
        "largest_weak_component": int(comp_sizes.max()),
        "source_count": int(len(source_indices)),
        "objective_source_count": int(len(objective_sources)),
        "excluded_unreachable_source_count": int(len(excluded_sources)),
        "excluded_unreachable_requests_per_day": excluded_req,
        "objective_requests_per_day": objective_req,
        "objective_traffic_pct_of_all": 100 * objective_req / total_req,
        "all_graph_vertices_have_node_delays": True,
        "baseline_unreachable_vertices": int(np.count_nonzero(~np.isfinite(original_rtt))),
        "baseline_objective_mean_rtt_ms": baseline_mean,
        "candidate_count": int(len(candidate_indices)),
        "rtt_model": {
            "measured": False,
            "distribution": "uniform",
            "seed": seed,
            "min_ms": min_ms,
            "max_ms": max_ms,
            "definition": "For a nonempty path, sum node_delay_ms of all its vertices including endpoints; RTT(D,D)=0. All ASNs have a positive fixed node delay.",
            "new_link": "An added c<->D connection has no extra edge weight; its endpoints contribute their existing node delays.",
            "path_policy": "Minimum modeled path cost in CAIDA CSR; not validated against BGP routing policies.",
        },
        "aco_model": {
            "objective": "sum(q_s * RTT_s(X)) / sum(q_s), over fixed baseline-reachable sources only; no penalty",
            "fixed_source_set": "objective_source_indices.npy",
            "excluded_sources": "excluded_sources.csv",
            "candidate_set": "Every graph ASN except DNS ASN; redundant candidates may exist",
            "candidate_link": "bidirectional c<->DNS; exactly k distinct ASNs will be selected by future ACO",
            "source_to_candidate_definition": "dist_enter(s,c) excludes the source node delay; RTT via new link = node_delay[s] + dist_enter(s,c) + node_delay[DNS]",
            "precomputed_matrix": bool(precompute),
            "matrix_file": MATRIX_FILE if precompute else None,
            "matrix_dtype": "float32" if precompute else None,
            "matrix_shape": [len(objective_sources), len(candidate_indices)] if precompute else None,
            "matrix_expected_bytes": matrix_bytes,
            "matrix_note": "Precompute may require substantial time/disk; use --no-matrix to calculate candidates on demand. Float32 precomputation introduces small rounding error.",
        },
        "note": "Variant A preserves original CSR topology, adds traffic and node delay metrics; variant B data/top99 remains unchanged.",
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return stats


def load_model(model_dir: Path) -> dict:
    """Load variant A, mapping a large distance matrix without copying it."""
    p = Path(model_dir)
    meta = json.loads((p / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("operation") != "aco_variant_a_full_transit_graph_node_delay":
        raise ValueError("Not a variant A model")
    model = {
        "path": p,
        "asns": np.load(p / "asn_ids.npy", allow_pickle=False),
        "requests": np.load(p / "requests_per_day.npy", allow_pickle=False),
        "node_ms": np.load(p / "node_delay_ms.npy", allow_pickle=False),
        "baseline": np.load(p / "baseline_rtt_ms.npy", allow_pickle=False),
        "source_indices": np.load(p / "source_indices.npy", allow_pickle=False),
        "objective_source_indices": np.load(p / "objective_source_indices.npy", allow_pickle=False),
        "candidate_indices": np.load(p / "candidate_indices.npy", allow_pickle=False),
        "metadata": meta,
    }
    if meta["aco_model"]["precomputed_matrix"]:
        model["distances"] = np.load(p / MATRIX_FILE, mmap_mode="r", allow_pickle=False)
        expected = (len(model["objective_source_indices"]), len(model["candidate_indices"]))
        if model["distances"].shape != expected:
            raise ValueError("Precomputed source-to-candidate matrix shape is invalid")
    else:
        model["distances"] = None
    return model


def evaluate_solution(model: dict, selected_asns: list[int]) -> dict:
    """Evaluate added connections using a fixed source set, without penalties.

    Does not mutate model graph. If matrix is absent, reverse Dijkstra from
    each selected candidate computes the exact same distances on demand.
    """
    if len(set(selected_asns)) != len(selected_asns):
        raise ValueError("Duplicate candidate ASN")
    asns = model["asns"]
    candidate_idx = model["candidate_indices"]
    positions = []
    columns = []
    for asn in selected_asns:
        idx = asn_index(asns, int(asn))
        if idx is None:
            raise ValueError(f"AS{asn} is not present in the model")
        col = int(np.searchsorted(candidate_idx, idx))
        if col >= len(candidate_idx) or candidate_idx[col] != idx:
            raise ValueError(f"AS{asn} is not an allowed candidate (DNS AS cannot be selected)")
        positions.append(idx)
        columns.append(col)

    src = model["objective_source_indices"]
    node_ms = model["node_ms"]
    best = model["baseline"][src].astype(np.float64, copy=True)
    dns_idx = asn_index(asns, model["metadata"]["dns_asn"])
    if dns_idx is None:
        raise ValueError("Stored DNS ASN is missing")
    if columns:
        if model["distances"] is not None:
            via_dist = np.asarray(model["distances"][:, columns], dtype=np.float64)
            nearest = np.min(via_dist, axis=1)
        else:
            graph = sparse.load_npz(model["path"] / "graph.npz").tocsr()
            reversed_weighted = make_weighted_graph(graph, node_ms).transpose().tocsr()
            # From candidate on the reversed graph: distances from source to candidate.
            all_d = np.atleast_2d(dijkstra(reversed_weighted, directed=True, indices=positions))
            nearest = np.min(all_d[:, src], axis=0)
        best = np.minimum(best, node_ms[src] + nearest + node_ms[dns_idx])
    if not np.all(np.isfinite(best)):
        raise ValueError("Fixed objective source set contains unreachable baseline source")
    weights = model["requests"][src]
    objective = float(np.average(best, weights=weights))
    baseline = float(np.average(model["baseline"][src], weights=weights))
    return {
        "selected_asns": [int(a) for a in selected_asns],
        "n_added_connections": len(selected_asns),
        "objective_mean_rtt_ms": objective,
        "baseline_mean_rtt_ms": baseline,
        "improvement_ms": float(baseline - objective),
        "improvement_pct": float(100 * (baseline - objective) / baseline) if baseline else 0.0,
        "objective_sources": len(src),
        "objective_requests_per_day": int(weights.sum()),
        "excluded_unreachable_sources": model["metadata"]["excluded_unreachable_source_count"],
        "penalty": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Variant A ACO input: all transit ASNs, fixed synthetic node delays")
    subs = parser.add_subparsers(dest="command", required=True)
    build = subs.add_parser("build", help="Create a new variant A directory; never overwrite existing snapshots")
    build.add_argument("--graph", type=Path, default=Path("data/pruned"))
    build.add_argument("--ranked", type=Path, default=Path("out/asn_requests/ranked_asn_requests.csv"))
    build.add_argument("--top", type=int, default=3632)
    build.add_argument("--dns-asn", type=int, required=True)
    build.add_argument("--out", type=Path, default=Path("data/variant_a"))
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--min-ms", type=float, default=1.0)
    build.add_argument("--max-ms", type=float, default=50.0)
    build.add_argument("--batch", type=int, default=32, help="Number of source rows per Dijkstra matrix batch")
    build.add_argument("--no-matrix", action="store_true", help="Skip the large optional matrix; evaluate by Dijkstra on demand")
    evaluate = subs.add_parser("evaluate", help="Test weighted RTT with zero or more new candidate-to-DNS links")
    evaluate.add_argument("--model", type=Path, default=Path("data/variant_a"))
    evaluate.add_argument("--connect", type=int, nargs="*", default=[], help="Selected ASN candidates")
    args = parser.parse_args()
    if args.command == "build":
        info = build_model(args.graph, args.ranked, args.out, args.dns_asn,
                           args.top, args.seed, args.min_ms, args.max_ms,
                           args.batch, not args.no_matrix)
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        info = evaluate_solution(load_model(args.model), args.connect)
        print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
