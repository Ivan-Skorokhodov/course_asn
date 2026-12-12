"""Check whether top traffic-producing ASNs exist in a saved CAIDA CSR graph.

Usage from the project root:
    python -m src.check_top_asns --top 3632
"""

import argparse
import csv
from pathlib import Path

import numpy as np


def load_ranked(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"asn", "requests"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV must have 'asn' and 'requests' columns")

        rows = []
        seen = set()
        for line_num, row in enumerate(reader, 2):
            try:
                asn = int(row["asn"])
                requests = int(row["requests"].replace(",", ""))
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f"Invalid ASN or requests at line {line_num}") from exc
            if asn < 0 or requests < 0:
                raise ValueError(f"Negative value at line {line_num}")
            if asn in seen:
                raise ValueError(f"Duplicate ASN {asn} at line {line_num}")
            if rows and requests > rows[-1][1]:
                raise ValueError("CSV must be ranked by requests in descending order")
            seen.add(asn)
            rows.append((asn, requests))

    if not rows:
        raise ValueError("Ranked CSV is empty")
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Check membership of the highest-traffic ASNs in a CSR graph"
    )
    parser.add_argument("--ranked", type=Path,
                        default=Path("out/asn_requests/ranked_asn_requests.csv"))
    parser.add_argument("--graph", type=Path, default=Path("data/pruned"),
                        help="Directory containing asn_ids.npy")
    parser.add_argument("--top", type=int, default=3632)
    args = parser.parse_args()

    if args.top <= 0:
        parser.error("--top must be positive")

    rows = load_ranked(args.ranked)
    if args.top > len(rows):
        parser.error(f"--top={args.top}, but ranked CSV has only {len(rows)} ASNs")

    graph_asns = np.load(args.graph / "asn_ids.npy", allow_pickle=False)
    graph_asn_set = set(map(int, graph_asns))
    top = rows[:args.top]
    present = [(asn, req) for asn, req in top if asn in graph_asn_set]
    missing = [(asn, req) for asn, req in top if asn not in graph_asn_set]

    total_requests = sum(req for _, req in rows)
    top_requests = sum(req for _, req in top)
    present_requests = sum(req for _, req in present)
    missing_requests = sum(req for _, req in missing)

    print(f"ASNs in ranked CSV:     {len(rows):,}")
    print(f"ASNs in graph:          {len(graph_asns):,}")
    print(f"Selected top ASNs:      {len(top):,}")
    print(f"Present in graph:       {len(present):,}")
    print(f"Missing from graph:     {len(missing):,}")
    if total_requests > 0:
        print(f"Top traffic share:      {top_requests / total_requests:.2%}")
        print(f"Present traffic share:  {present_requests / total_requests:.2%} of all requests")
        print(f"Missing traffic share:  {missing_requests / total_requests:.2%} of all requests")
    if missing:
        print("\nMissing top ASNs (ASN, requests/day):")
        for asn, req in missing:
            print(f"AS{asn}: {req:,}")
        raise SystemExit(1)

    print("\nOK: all selected top ASNs exist in the graph.")


if __name__ == "__main__":
    main()
