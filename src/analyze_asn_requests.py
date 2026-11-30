
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt



def read_requests(path):
    """Read ASN request counts from a whitespace-separated file."""
    asns = []
    requests = []
    seen = set()

    with path.open("r", encoding="utf-8-sig") as file:
        header = file.readline().split()

        if header != ["asn", "requests"]:
            raise ValueError(f"Unexpected header: {header}")

        for line_no, line in enumerate(file, start=2):
            if not line.strip():
                continue

            fields = line.split()

            if len(fields) != 2:
                raise ValueError(
                    f"Line {line_no}: expected 2 columns, got {len(fields)}"
                )

            try:
                asn = int(fields[0])
                count = int(fields[1])
            except ValueError:
                raise ValueError(
                    f"Line {line_no}: invalid values: {fields}"
                )

            if not 0 <= asn <= 4294967295 or count < 0:
                raise ValueError(f"Line {line_no}: invalid values")

            if asn in seen:
                raise ValueError(f"Line {line_no}: duplicate ASN {asn}")

            seen.add(asn)
            asns.append(asn)
            requests.append(count)

    if not asns:
        raise ValueError("Input file is empty")

    return (
        np.array(asns, dtype=np.int64),
        np.array(requests, dtype=np.int64),
    )


def calculate_gini(values):
    """Calculate Gini coefficient of request distribution."""
    values = np.sort(values.astype(float))

    if values.sum() == 0:
        return 0.0

    n = len(values)
    indices = np.arange(1, n + 1)

    return (
        2 * np.sum(indices * values) / (n * values.sum())
        - (n + 1) / n
    )


def analyze(asns, requests):
    total = int(requests.sum())

    order = np.argsort(requests)[::-1]
    sorted_asns = asns[order]
    sorted_requests = requests[order]

    print("\n========== GENERAL STATISTICS ==========")
    print(f"Unique ASNs:       {len(asns)}")
    print(f"Total requests:    {total:,}")
    print(f"Zero-request ASNs: {np.count_nonzero(requests == 0)}")
    print(f"Minimum:           {requests.min():,}")
    print(f"Maximum:           {requests.max():,}")
    print(f"Mean:              {requests.mean():,.2f}")
    print(f"Median:            {np.median(requests):,.2f}")

    for percentile in [75, 90, 95, 99]:
        value = np.percentile(requests, percentile)
        print(f"P{percentile}:              {value:,.2f}")

    print(f"Gini coefficient:  {calculate_gini(requests):.4f}")

    print("\n========== TOP ASN CONCENTRATION ==========")

    for k in [1, 5, 10, 20, 50, 100]:
        count = min(k, len(requests))
        share = sorted_requests[:count].sum() / total * 100 if total else 0
        print(f"Top {k:3}: {share:7.3f}%")

    print("\n========== TOP 20 ASNs ==========")
    print(f"{'ASN':>12} {'Requests':>15} {'Share':>12}")

    for asn, count in zip(sorted_asns[:20], sorted_requests[:20]):
        share = count / total * 100 if total else 0
        print(f"{asn:>12} {count:>15,} {share:>11.3f}%")


def save_ranked_csv(asns, requests, out_dir):
    """Save all ASNs sorted by request count."""
    order = np.argsort(requests)[::-1]
    total = int(requests.sum())

    path = out_dir / "ranked_asn_requests.csv"

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["rank", "asn", "requests", "share_pct", "cumulative_share_pct"])

        cumulative = 0

        for rank, i in enumerate(order, 1):
            count = int(requests[i])
            cumulative += count

            share = count / total * 100 if total else 0
            cumulative_share = cumulative / total * 100 if total else 0

            writer.writerow([
                rank,
                int(asns[i]),
                count,
                f"{share:.6f}",
                f"{cumulative_share:.6f}",
            ])

    print(f"\nSaved: {path}")


def plot_distribution(requests, out_dir):
    """Plot request count distribution using logarithmic X axis."""
    positive = requests[requests > 0]

    fig, ax = plt.subplots(figsize=(10, 6))

    if len(positive):
        low = positive.min()
        high = positive.max()

        if low == high:
            bins = np.array([low * 0.9, high * 1.1])
        else:
            bins = np.geomspace(low, high, 50)

        ax.hist(positive, bins=bins)
        ax.set_xscale("log")
        ax.set_xlabel("Requests per ASN (log scale)")
        ax.set_ylabel("Number of ASNs")
        ax.set_title("Distribution of DNS requests per ASN")
        ax.grid(axis="y", alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No positive requests", ha="center")

    fig.tight_layout()
    path = out_dir / "request_distribution.png"
    fig.savefig(path, dpi=160)
    print(f"Saved: {path}")


def plot_pie(asns, requests, out_dir, top_n=10):
    """Plot top ASN shares with labels placed near wedges."""
    total = int(requests.sum())

    if total == 0:
        print("Pie chart skipped: total requests = 0")
        return

    order = np.argsort(requests)[::-1]
    order = order[requests[order] > 0]

    top_indices = order[:top_n]

    labels = [f"AS{asns[i]}" for i in top_indices]
    values = [int(requests[i]) for i in top_indices]

    other = total - sum(values)
    if other > 0:
        labels.append("Other")
        values.append(other)

    fig, ax = plt.subplots(figsize=(11, 9))

    def autopct_func(pct):
        return f"{pct:.1f}%" if pct >= 1 else ""

    wedges, texts, autotexts = ax.pie(
        values,
        labels=labels,
        autopct=autopct_func,
        startangle=90,
        labeldistance=1.08,   # подпись рядом с сектором
        pctdistance=0.72,     # процент внутри сектора
        wedgeprops={"edgecolor": "white", "linewidth": 1.0},
    )

    for text in texts:
        text.set_fontsize(10)

    for autotext in autotexts:
        autotext.set_fontsize(9)

    ax.set_title(f"DNS request share: Top {top_n} ASNs", pad=18)
    ax.axis("equal")

    fig.tight_layout()

    path = out_dir / "top_asn_pie.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    print(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/asn-reqs-2026-11-26"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("out/asn_requests"),
    )
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--show", action="store_true")

    args = parser.parse_args()

    if args.top < 1:
        parser.error("--top must be positive")

    asns, requests = read_requests(args.input)

    args.out.mkdir(parents=True, exist_ok=True)

    analyze(asns, requests)
    save_ranked_csv(asns, requests, args.out)
    plot_distribution(requests, args.out)
    plot_pie(asns, requests, args.out, args.top)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
