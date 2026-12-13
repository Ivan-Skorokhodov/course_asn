"""One-factor-at-a-time sensitivity study for the existing variant-A ACO.

Run from the course_asn repository root, with the project virtualenv active:

    python -m src.aco_sweep --model data/variant_a \
        --out out/aco_sensitivity --k 3 \
        --vary alpha beta evaporation exploration \
        --seeds 42 43 44 --target-rtt 46.94206590553814

The model and src/aco.py are read-only. Each configuration invokes the
project's original `python -m src.aco` in a fresh process, preserving its
summary.json, history.csv, source_impact.csv and PNG figures. Runs are
sequential, and completed runs can be resumed safely.

This is a sensitivity experiment, not hyperparameter optimization by itself.
Keep the model, k and non-varied controls fixed for fair comparisons.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from math import isclose, isfinite
from pathlib import Path
import statistics
import subprocess
import sys


# Baseline = first successful ACO setup. Only one parameter changes at a time.
BASE = {
    "ants": 30,
    "iterations": 80,
    "alpha": 1.0,
    "beta": 2.0,
    "evaporation": 0.15,
    "exploration": 0.03,
    "deposit": 1.0,
    "elite_fraction": 0.2,
    "best_weight": 2.0,
    "pool": 0,
    "batch": 256,
}
LEVELS = {
    "alpha": [0.0, 1.0, 2.0],
    "beta": [0.0, 1.0, 2.0, 4.0],
    "evaporation": [0.05, 0.15, 0.30],
    "exploration": [0.0, 0.03, 0.10],
    "ants": [15, 30, 60, 100],
    "iterations": [30, 80, 160, 200],
    "elite_fraction": [0.1, 0.2, 0.4],
    "best_weight": [0.0, 2.0, 5.0],
}
INTEGER_FIELDS = {"ants", "iterations", "pool", "batch"}
RUN_FIELDS = [
    "label", "varied_parameter", "value", "seed", "k", "ants", "iterations",
    "alpha", "beta", "evaporation", "exploration", "elite_fraction",
    "best_weight", "best_asns", "best_rtt_ms", "improvement_pct",
    "best_iteration", "unique_evaluations", "cache_hits",
    "mean_population_diversity", "mean_sampling_entropy",
    "time_to_best_s", "preprocessing_s", "search_s", "total_run_s",
    "total_with_export_s", "target_reached", "target_iteration",
    "time_to_target_s", "output_dir",
]
AGG_FIELDS = [
    "label", "varied_parameter", "value", "runs", "best_rtt_mean_ms",
    "best_rtt_std_ms", "best_rtt_min_ms", "best_rtt_max_ms",
    "improvement_mean_pct", "search_mean_s", "search_std_s",
    "preprocessing_mean_s", "algorithm_total_mean_s",
    "runtime_mean_s", "runtime_std_s",
    "unique_evaluations_mean", "mean_population_diversity",
    "mean_sampling_entropy", "best_iteration_mean", "time_to_best_mean_s",
    "target_success_fraction", "target_success_count",
    "target_time_mean_s_successes_only",
]


def _equal(a: float | int, b: float | int) -> bool:
    return isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-12)


def _number(value: str, field: str) -> float | int:
    if field in INTEGER_FIELDS:
        result = int(value)
        if result < 1:
            raise ValueError(f"{field} must be positive")
        return result
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{field} must be finite")
    if field == "evaporation" and not (0 < result < 1):
        raise ValueError("evaporation must be in (0, 1)")
    if field == "elite_fraction" and not (0 < result <= 1):
        raise ValueError("elite_fraction must be in (0, 1]")
    if field == "exploration" and not (0 <= result <= 1):
        raise ValueError("exploration must be in [0, 1]")
    if field in ("alpha", "beta", "best_weight") and result < 0:
        raise ValueError(f"{field} must be nonnegative")
    return result


def parse_levels(overrides: list[str]) -> dict[str, list[float | int]]:
    levels = {name: values.copy() for name, values in LEVELS.items()}
    for spec in overrides:
        if "=" not in spec:
            raise ValueError(f"Expected --levels PARAM=VAL1,VAL2,..., got: {spec}")
        key, raw = spec.split("=", 1)
        key = key.strip()
        if key not in levels:
            raise ValueError(f"Unknown parameter in --levels: {key}")
        numbers = [_number(v.strip(), key) for v in raw.split(",") if v.strip()]
        if not numbers:
            raise ValueError(f"No values for {key}")
        if len({str(n) for n in numbers}) != len(numbers):
            raise ValueError(f"Repeated values for {key}")
        levels[key] = numbers
    return levels


def _format_value(value: float | int) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def experiment_configs(vary: list[str], levels: dict, base: dict) -> list[dict]:
    plans = [{"label": "baseline", "varied_parameter": "baseline", "value": None,
              "params": base.copy()}]
    for name in vary:
        for value in levels[name]:
            if _equal(value, base[name]):
                continue
            params = base.copy()
            params[name] = value
            plans.append({
                "label": f"{name}_{_format_value(value).replace('.', 'p')}",
                "varied_parameter": name, "value": value, "params": params,
            })
    labels = [p["label"] for p in plans]
    if len(labels) != len(set(labels)):
        raise ValueError("Configuration names collide; adjust --levels")
    return plans


def _load_history(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _mean(values: list[float]) -> float:
    return statistics.mean(values) if values else float("nan")


def _std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _read_record(config: dict, seed: int, k: int, out_dir: Path,
                 target: float | None, tolerance: float) -> dict:
    summary_path = out_dir / "summary.json"
    history_path = out_dir / "history.csv"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    history = _load_history(history_path)
    if not history:
        raise RuntimeError(f"History is empty: {history_path}")
    actual = summary["parameters"]
    for name, expected in config["params"].items():
        if not _equal(actual[name], expected):
            raise ValueError(f"{summary_path}: {name} is {actual[name]}, expected {expected}")
    if int(actual["seed"]) != seed or int(summary["k"]) != k:
        raise ValueError(f"{summary_path}: seed or k mismatch (cannot resume)")
    reached = 0
    target_time: float | str = ""
    target_iteration: int | str = ""
    if target is not None:
        for row in history:
            if float(row["global_best_rtt_ms"]) <= target + tolerance:
                reached = 1
                target_time = float(row["total_elapsed_s"])
                target_iteration = int(row["iteration"])
                break
    return {
        "label": config["label"],
        "varied_parameter": config["varied_parameter"],
        "value": "" if config["value"] is None else config["value"],
        "seed": seed, "k": k,
        **{p: config["params"][p] for p in (
            "ants", "iterations", "alpha", "beta", "evaporation", "exploration",
            "elite_fraction", "best_weight")},
        "best_asns": ";".join(map(str, summary["selected_asns"])),
        "best_rtt_ms": float(summary["best_mean_rtt_ms"]),
        "improvement_pct": float(summary["improvement_pct"]),
        "best_iteration": int(summary["best_iteration"]),
        "unique_evaluations": int(summary["number_of_unique_evaluations"]),
        "cache_hits": int(summary["number_of_cache_hits"]),
        "mean_population_diversity": _mean(
            [float(row["unique_solution_fraction"]) for row in history]),
        "mean_sampling_entropy": _mean(
            [float(row["sampling_entropy_normalized"]) for row in history]),
        "time_to_best_s": float(summary["timing"]["time_to_best_s"]),
        "preprocessing_s": float(summary["timing"]["preprocessing_s"]),
        "search_s": float(summary["timing"]["search_s"]),
        "total_run_s": float(summary["timing"]["total_run_s"]),
        "total_with_export_s": float(summary["timing"].get(
            "total_with_export_s", summary["timing"]["total_run_s"])),
        "target_reached": reached, "target_iteration": target_iteration,
        "time_to_target_s": target_time,
        "output_dir": str(out_dir),
    }


def _write_csv(path: Path, fields: list[str], records: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def aggregate(records: list[dict], configs: list[dict], seeds: list[int]) -> list[dict]:
    aggregate_rows = []
    for cfg in configs:
        selected = [r for r in records if r["label"] == cfg["label"]]
        if len(selected) != len(seeds):
            raise RuntimeError(f"Incomplete runs for {cfg['label']}")
        rt = [float(r["best_rtt_ms"]) for r in selected]
        times = [float(r["total_with_export_s"]) for r in selected]
        searches = [float(r["search_s"]) for r in selected]
        preparations = [float(r["preprocessing_s"]) for r in selected]
        algorithm_times = [float(r["total_run_s"]) for r in selected]
        targets = [float(r["time_to_target_s"]) for r in selected
                   if r["target_reached"]]
        aggregate_rows.append({
            "label": cfg["label"], "varied_parameter": cfg["varied_parameter"],
            "value": "" if cfg["value"] is None else cfg["value"],
            "runs": len(selected),
            "best_rtt_mean_ms": _mean(rt), "best_rtt_std_ms": _std(rt),
            "best_rtt_min_ms": min(rt), "best_rtt_max_ms": max(rt),
            "improvement_mean_pct": _mean(
                [float(r["improvement_pct"]) for r in selected]),
            "search_mean_s": _mean(searches), "search_std_s": _std(searches),
            "preprocessing_mean_s": _mean(preparations),
            "algorithm_total_mean_s": _mean(algorithm_times),
            "runtime_mean_s": _mean(times), "runtime_std_s": _std(times),
            "unique_evaluations_mean": _mean(
                [float(r["unique_evaluations"]) for r in selected]),
            "mean_population_diversity": _mean(
                [float(r["mean_population_diversity"]) for r in selected]),
            "mean_sampling_entropy": _mean(
                [float(r["mean_sampling_entropy"]) for r in selected]),
            "best_iteration_mean": _mean(
                [float(r["best_iteration"]) for r in selected]),
            "time_to_best_mean_s": _mean(
                [float(r["time_to_best_s"]) for r in selected]),
            "target_success_fraction": len(targets) / len(selected),
            "target_success_count": len(targets),
            "target_time_mean_s_successes_only": _mean(targets) if targets else "",
        })
    return aggregate_rows


def _make_plots(results_root: Path, configs: list[dict], aggregate_rows: list[dict],
                base: dict, vary: list[str], target: float | None) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib is unavailable: numerical CSVs are saved, plots skipped",
              file=sys.stderr)
        return []
    plot_dir = results_root / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    agg_lookup = {r["label"]: r for r in aggregate_rows}
    baseline_rtt = float(agg_lookup["baseline"]["best_rtt_mean_ms"])
    for parameter in vary:
        selected_configs = [cfg for cfg in configs
                            if cfg["label"] == "baseline" or
                            cfg["varied_parameter"] == parameter]
        selected_configs.sort(key=lambda c: base[parameter] if c["value"] is None
                              else float(c["value"]))
        labels = [f"{parameter}={_format_value(base[parameter] if c['value'] is None else c['value'])}"
                  for c in selected_configs]
        indices = np.arange(len(selected_configs))
        rows = [agg_lookup[c["label"]] for c in selected_configs]

        fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.5), 4.8))
        ax.errorbar(indices, [float(r["best_rtt_mean_ms"]) for r in rows],
                    yerr=[float(r["best_rtt_std_ms"]) for r in rows],
                    marker="o", capsize=4)
        ax.axhline(baseline_rtt, linestyle="--", label="Baseline mean")
        if target is not None:
            ax.axhline(target, linestyle=":", label="Reference RTT")
        ax.set_xticks(indices, labels)
        ax.set_ylabel("Final best demand-weighted synthetic RTT, ms")
        ax.set_title(f"ACO quality vs {parameter} (mean ± sample SD)")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        p = plot_dir / f"quality_{parameter}.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        saved.append(str(p.relative_to(results_root)))

        fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.5), 4.8))
        ax.errorbar(indices, [float(r["search_mean_s"]) for r in rows],
                    yerr=[float(r["search_std_s"]) for r in rows],
                    marker="o", capsize=4, label="Search time (without preparation)")
        ax.plot(indices, [float(r["algorithm_total_mean_s"]) for r in rows],
                marker="s", label="Preparation + search")
        ax.set_xticks(indices, labels)
        ax.set_ylabel("ACO computation time, s (without result export)")
        ax.set_title(f"ACO runtime vs {parameter} (mean of repeated runs)")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        p = plot_dir / f"runtime_{parameter}.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        saved.append(str(p.relative_to(results_root)))

        if target is not None:
            fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.5), 4.8))
            ax.plot(indices, [100 * float(r["target_success_fraction"]) for r in rows],
                    marker="o")
            ax.set_xticks(indices, labels)
            ax.set_ylim(-5, 105)
            ax.set_ylabel("Share of runs reaching reference, %")
            ax.set_title(f"ACO success rate vs {parameter}")
            ax.grid(alpha=0.25)
            fig.tight_layout()
            p = plot_dir / f"success_{parameter}.png"
            fig.savefig(p, dpi=160)
            plt.close(fig)
            saved.append(str(p.relative_to(results_root)))

        # Mean best-so-far RTT by iteration. For the iterations sweep, curves
        # naturally end at different iteration counts (no artificial padding).
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for cfg in selected_configs:
            curves = []
            for run_dir in sorted((results_root / "runs" / cfg["label"]).glob("seed_*")):
                rows_history = _load_history(run_dir / "history.csv")
                curves.append([float(r["global_best_rtt_ms"]) for r in rows_history])
            if not curves:
                continue
            count = min(map(len, curves))
            means = np.mean(np.asarray([c[:count] for c in curves]), axis=0)
            value = base[parameter] if cfg["value"] is None else cfg["value"]
            ax.plot(np.arange(1, count + 1), means,
                    label=f"{parameter}={_format_value(value)}")
        if target is not None:
            ax.axhline(target, linestyle=":", label="Reference RTT")
        ax.set(xlabel="Iteration", ylabel="Mean global-best synthetic RTT, ms",
               title=f"ACO convergence vs {parameter}")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        p = plot_dir / f"convergence_{parameter}.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        saved.append(str(p.relative_to(results_root)))
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Controlled ACO hyperparameter study: one factor at a time, repeated seeds"
    )
    parser.add_argument("--model", type=Path, default=Path("data/variant_a"))
    parser.add_argument("--out", type=Path, default=Path("out/aco_sensitivity"))
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--vary", nargs="+", choices=list(LEVELS),
                        default=["alpha", "beta", "evaporation", "exploration"])
    parser.add_argument("--levels", action="append", default=[],
                        metavar="PARAM=V1,V2,...",
                        help="Override predefined levels, e.g. --levels beta=0,1,2,4")
    parser.add_argument("--ants", type=int, default=BASE["ants"])
    parser.add_argument("--iterations", type=int, default=BASE["iterations"])
    parser.add_argument("--alpha", type=float, default=BASE["alpha"])
    parser.add_argument("--beta", type=float, default=BASE["beta"])
    parser.add_argument("--evaporation", type=float, default=BASE["evaporation"])
    parser.add_argument("--exploration", type=float, default=BASE["exploration"])
    parser.add_argument("--elite-fraction", type=float, default=BASE["elite_fraction"])
    parser.add_argument("--best-weight", type=float, default=BASE["best_weight"])
    parser.add_argument("--deposit", type=float, default=BASE["deposit"])
    parser.add_argument("--pool", type=int, default=BASE["pool"])
    parser.add_argument("--batch", type=int, default=BASE["batch"])
    parser.add_argument("--target-rtt", type=float, default=None,
                        help="Reference RTT (not assumed to be globally optimal)")
    parser.add_argument("--target-tolerance", type=float, default=1e-6)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true", help="Print experimental plan only")
    parser.add_argument("--analyze-only", action="store_true",
                        help="Rebuild aggregate tables/figures from completed runs")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    base = BASE.copy()
    for key in BASE:
        base[key] = getattr(args, key) if hasattr(args, key) else BASE[key]
    if args.k < 1 or args.ants < 1 or args.iterations < 1 or args.log_every < 1:
        parser.error("k, ants, iterations and log-every must be positive")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("--seeds must be unique nonnegative integers")
    if len(set(args.vary)) != len(args.vary):
        parser.error("--vary must not repeat parameters")
    if args.target_rtt is not None and not isfinite(args.target_rtt):
        parser.error("--target-rtt must be finite")
    if args.target_tolerance < 0 or not isfinite(args.target_tolerance):
        parser.error("--target-tolerance must be finite and nonnegative")
    try:
        for name in BASE:
            if name in LEVELS or name in ("deposit",):
                # Validate baseline parameters as well as override levels.
                if name in INTEGER_FIELDS:
                    _number(str(base[name]), name)
                elif name in LEVELS or name == "deposit":
                    if name == "deposit":
                        if not isfinite(float(base[name])) or float(base[name]) <= 0:
                            raise ValueError("deposit must be finite and >0")
                    else:
                        _number(str(base[name]), name)
        levels = parse_levels(args.levels)
        configs = experiment_configs(args.vary, levels, base)
    except ValueError as exc:
        parser.error(str(exc))
    total = len(configs) * len(args.seeds)
    print(f"One-factor ACO study: {len(configs)} configurations x "
          f"{len(args.seeds)} seeds = {total} runs; k={args.k}", flush=True)
    for cfg in configs:
        changed = "baseline" if cfg["value"] is None else (
            f"{cfg['varied_parameter']}={cfg['value']}")
        print(f"  {cfg['label']:<23} {changed}", flush=True)
    if args.dry_run:
        return

    model = args.model.resolve()
    out = args.out.resolve()
    if not (model / "metadata.json").exists():
        parser.error(f"Model not found: {model}")
    if out == model or out in model.parents or model in out.parents:
        parser.error("Output must be separate from model directory")
    out.mkdir(parents=True, exist_ok=True)
    model_meta = json.loads((model / "metadata.json").read_text(encoding="utf-8"))
    design = {
        "study": "aco_one_factor_at_a_time_v1",
        "model": str(model), "model_built_at_utc": model_meta.get("built_at_utc"),
        "dns_asn": model_meta["dns_asn"], "k": args.k,
        "base": base, "vary": args.vary, "levels": {p: levels[p] for p in args.vary},
        "seeds": args.seeds, "target_rtt_ms": args.target_rtt,
        "target_tolerance_ms": args.target_tolerance,
        "configs": configs,
    }
    design_path = out / "design.json"
    if design_path.exists():
        existing = json.loads(design_path.read_text(encoding="utf-8"))
        if existing != design:
            parser.error(f"Existing study parameters differ: {out}; choose a new --out")
    else:
        design_path.write_text(json.dumps(design, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")
    (out / "logs").mkdir(exist_ok=True)
    records = []
    completed = 0
    for config in configs:
        for seed in args.seeds:
            completed += 1
            run_dir = out / "runs" / config["label"] / f"seed_{seed}"
            summary_path = run_dir / "summary.json"
            if summary_path.exists():
                print(f"[{completed}/{total}] SKIP completed {config['label']} seed={seed}",
                      flush=True)
            elif args.analyze_only:
                raise FileNotFoundError(f"Missing result: {summary_path}")
            else:
                if run_dir.exists() and any(run_dir.iterdir()):
                    raise RuntimeError(f"Incomplete run directory: {run_dir}; "
                                       "move it aside before re-running")
                log_path = out / "logs" / f"{config['label']}__seed_{seed}.log"
                params = config["params"]
                command = [sys.executable, "-m", "src.aco",
                           "--model", str(model), "--out", str(run_dir),
                           "--k", str(args.k), "--seed", str(seed),
                           "--log-every", str(args.log_every)]
                for name, value in params.items():
                    command.extend(["--" + name.replace("_", "-"), str(value)])
                print(f"[{completed}/{total}] RUN {config['label']} seed={seed}",
                      flush=True)
                with log_path.open("w", encoding="utf-8") as log:
                    process = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                                             stdout=log, stderr=subprocess.STDOUT,
                                             check=False)
                if process.returncode:
                    raise RuntimeError(f"ACO exit code {process.returncode}; see {log_path}")
                if not summary_path.exists():
                    raise RuntimeError(f"ACO did not write summary: {summary_path}")
            record = _read_record(config, seed, args.k, run_dir,
                                  args.target_rtt, args.target_tolerance)
            records.append(record)
            _write_csv(out / "runs.csv", RUN_FIELDS, records)

    aggregated = aggregate(records, configs, args.seeds)
    _write_csv(out / "aggregate.csv", AGG_FIELDS, aggregated)
    images = [] if args.no_plots else _make_plots(out, configs, aggregated,
                                                  base, args.vary, args.target_rtt)
    result_summary = {
        "study": "aco_one_factor_at_a_time_v1",
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "number_of_configs": len(configs),
        "number_of_runs": len(records),
        "model_dir": str(model), "k": args.k,
        "target_rtt_ms": args.target_rtt,
        "best_observed_rtt_ms": min(float(r["best_rtt_ms"]) for r in records),
        "plots": images,
    }
    (out / "summary.json").write_text(json.dumps(result_summary, indent=2,
                                                  ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    print("\nMean outcomes by configuration:")
    print(f"{'Configuration':<25} {'Mean RTT,ms':>13} {'SD,ms':>11} "
          f"{'ACO,s':>10} {'Success':>9}")
    for row in sorted(aggregated, key=lambda x: float(x["best_rtt_mean_ms"])):
        print(f"{row['label']:<25} {row['best_rtt_mean_ms']:>13.6f} "
              f"{row['best_rtt_std_ms']:>11.6f} "
              f"{row['algorithm_total_mean_s']:>10.2f} "
              f"{row['target_success_count']}/{row['runs']:>7}")
    print(f"\nRaw runs:      {out / 'runs.csv'}")
    print(f"Aggregated:    {out / 'aggregate.csv'}")
    print(f"Charts:        {out / 'plots'}")
    print("Do not infer a globally optimal hyperparameter from one study; "
          "repeat with more seeds/budgets when needed.")


if __name__ == "__main__":
    main()
