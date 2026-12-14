"""Run the full benchmark and write results/results.json + docs/images/*.png.

Usage:  python scripts/run_experiment.py
All data is synthetic and seeded (catalog seed 42, benchmark seed 123).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.benchmark import generate_query, run_benchmark, selectivity_error_sample
from src.catalog import build_catalog, catalog_summary
from src.optimizer import optimise_dp
from src.plan_printer import format_plan


def plot_cost_comparison(per_query, path):
    ordered = sorted(per_query, key=lambda q: q["naive_cost"])
    x = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(x, [q["naive_cost"] for q in ordered], label="Naive (written order)",
            color="#c0392b", lw=1.6)
    ax.plot(x, [q["greedy_cost"] for q in ordered], label="Greedy",
            color="#e67e22", lw=1.6)
    ax.plot(x, [q["dp_cost"] for q in ordered], label="DP optimiser (this project)",
            color="#2471a3", lw=2.0)
    ax.set_yscale("log")
    ax.set_xlabel("Query (sorted by naive-plan cost)")
    ax.set_ylabel("Estimated plan cost (log scale)")
    ax.set_title("Estimated plan cost per query: DP vs greedy vs naive\n"
                 "(60 synthetic queries, 4-10 table joins)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_planning_time(per_query, path):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for key, label, colour in [("dp_planning_ms", "DP optimiser", "#2471a3"),
                               ("greedy_planning_ms", "Greedy", "#e67e22")]:
        xs = [q["n_tables"] + np.random.default_rng(q["n_tables"]).normal(0, 0.06)
              for q in per_query]
        ax.scatter(xs, [q[key] for q in per_query], s=28, alpha=0.65,
                   label=label, color=colour)
        sizes = sorted({q["n_tables"] for q in per_query})
        medians = [np.median([q[key] for q in per_query if q["n_tables"] == n])
                   for n in sizes]
        ax.plot(sizes, medians, color=colour, lw=2)
    ax.set_yscale("log")
    ax.set_xlabel("Tables in query")
    ax.set_ylabel("Planning time, ms (log scale)")
    ax.set_title("Planning time vs join size: exponential DP, linear greedy\n"
                 "(dots = queries, lines = medians)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_selectivity(sample, path):
    est = np.maximum(sample["estimated"], 1e-5)
    true = np.maximum(sample["true"], 1e-5)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(true, est, s=16, alpha=0.55, color="#2471a3")
    lims = [1e-5, 1]
    ax.plot(lims, lims, color="#c0392b", lw=1.6, label="Perfect estimate")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("True selectivity (analytic)")
    ax.set_ylabel("Histogram-estimated selectivity")
    ax.set_title("Selectivity estimation: equi-depth histogram vs truth\n"
                 f"(600 random predicates, median q-error "
                 f"{sample['median_q_error']:.2f})")
    ax.legend()
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_true_cost_ratios(per_query, path):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bins = np.linspace(0, 1.6, 25)
    for dp_key, base_key, label, colour in [
            ("dp_true_cost", "naive_true_cost", "DP / naive", "#2471a3"),
            ("dp_true_cost", "greedy_true_cost", "DP / greedy", "#e67e22")]:
        ratios = np.clip([q[dp_key] / q[base_key] for q in per_query], 0, 1.6)
        ax.hist(ratios, bins=bins, alpha=0.6, label=label, color=colour)
    ax.axvline(1.0, color="#c0392b", lw=1.8, label="Break-even")
    ax.set_xlabel("True-cost ratio under perturbed selectivities (< 1 = DP wins)")
    ax.set_ylabel("Queries")
    ax.set_title("Robustness: does the DP plan still win when estimates are wrong?\n"
                 "(predicate selectivity perturbed log-normal sigma=0.8, joins sigma=0.5)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    catalog = build_catalog(seed=42)
    benchmark = run_benchmark(catalog, n_queries=60, seed=123)
    selectivity = selectivity_error_sample(catalog, n=600, seed=7)

    # A deterministic example query for the README's EXPLAIN output.
    rng = np.random.default_rng(2026)
    example_query = generate_query(rng, catalog, 6, name="example")
    example_plan = optimise_dp(example_query, catalog).plan
    example_explain = format_plan(example_plan)

    results = {
        "synthetic": True,
        "catalog_seed": 42,
        "benchmark_seed": 123,
        "catalog": catalog_summary(catalog),
        "benchmark": benchmark,
        "selectivity_error": {k: v for k, v in selectivity.items()
                              if k not in ("estimated", "true")},
        "example_query": {
            "tables_written_order": example_query.tables,
            "edges": [str(e) for e in example_query.edges],
            "predicates": [str(p) for p in example_query.predicates],
            "explain": example_explain,
        },
    }

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "docs" / "images").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "results" / "results.json", "w") as fh:
        json.dump(results, fh, indent=2)

    per_query = benchmark["per_query"]
    plot_cost_comparison(per_query, ROOT / "docs/images/cost_comparison.png")
    plot_planning_time(per_query, ROOT / "docs/images/planning_time.png")
    plot_selectivity(selectivity, ROOT / "docs/images/selectivity_estimation.png")
    plot_true_cost_ratios(per_query, ROOT / "docs/images/true_cost_robustness.png")

    est = benchmark["estimated_cost"]
    true = benchmark["true_cost_perturbed"]
    print("=== Headline results (60 synthetic queries, 4-10 tables) ===")
    for label, block in [("DP vs naive ", est["dp_vs_naive"]),
                         ("DP vs greedy", est["dp_vs_greedy"])]:
        print(f"Estimated cost {label}: median reduction "
              f"{block['median_cost_reduction_pct']:.1f}%, geomean reduction "
              f"{block['geomean_cost_reduction_pct']:.1f}%, strictly better "
              f"{block['queries_dp_strictly_better']}/60, worse "
              f"{block['queries_dp_worse']}/60")
    for label, block in [("DP vs naive ", true["dp_vs_naive"]),
                         ("DP vs greedy", true["dp_vs_greedy"])]:
        print(f"True cost (perturbed) {label}: median reduction "
              f"{block['median_cost_reduction_pct']:.1f}%, geomean reduction "
              f"{block['geomean_cost_reduction_pct']:.1f}%, worse "
              f"{block['queries_dp_worse']}/60, worst case "
              f"{block['worst_case_reduction_pct']:.1f}%")
    print("Planning time medians (DP):",
          {n: f"{v['dp_median_ms']:.1f} ms"
           for n, v in benchmark["planning_time_by_tables"].items()})
    print(f"Selectivity median q-error: {selectivity['median_q_error']:.3f}, "
          f"p90 {selectivity['p90_q_error']:.3f}")
    print("\n=== Example EXPLAIN (6-table query) ===")
    print("Written order:", ", ".join(example_query.tables))
    print(example_explain)
    print("\nWrote results/results.json and 4 images in docs/images/")


if __name__ == "__main__":
    main()
