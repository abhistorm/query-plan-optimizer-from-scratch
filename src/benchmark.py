"""Synthetic query generation and the DP-vs-baselines benchmark.

Two evaluations per query:

* **Estimated cost** -- what the optimiser believes, from histograms.
  The DP is optimal under this measure by construction (its search space
  contains both baselines' plans); the benchmark verifies that and
  measures *how much* the search is worth.
* **True cost under perturbed selectivities** -- each chosen plan's tree
  is re-costed in a "real world" where every predicate and join
  selectivity differs from the estimate by a log-normal factor.  This is
  the honest robustness check: a plan that only wins because it trusted
  a wrong estimate should lose its edge here.
"""
from __future__ import annotations

import math

import numpy as np

from .baselines import optimise_greedy, optimise_naive
from .catalog import Table
from .cost_model import (Plan, hash_join_cost, index_scan_plan,
                         join_output_rows, merge_join_cost, nested_loop_cost,
                         seq_scan_plan)
from .histograms import Predicate, combine_and
from .optimizer import optimise_dp
from .query import JoinEdge, Query, join_selectivity, pushdown_predicates


def _random_predicate(rng: np.random.Generator, table: Table,
                      exclude: set[str] | None = None) -> Predicate:
    choices = [c for c in table.columns if c not in (exclude or set())]
    col_name = str(rng.choice(choices))
    col = table.columns[col_name]
    dist = col.distribution
    target = float(np.exp(rng.uniform(np.log(0.05), np.log(0.9))))
    kind = rng.choice(["<", ">", "between", "="], p=[0.35, 0.35, 0.2, 0.1])
    if kind == "<":
        return Predicate(table.name, col_name, "<", dist.quantile(target))
    if kind == ">":
        return Predicate(table.name, col_name, ">", dist.quantile(1 - target))
    if kind == "between":
        centre = float(rng.uniform(0.2, 0.8))
        lo_q = max(0.001, centre - target / 2)
        hi_q = min(0.999, centre + target / 2)
        return Predicate(table.name, col_name, "between",
                         dist.quantile(lo_q), dist.quantile(hi_q))
    return Predicate(table.name, col_name, "=",
                     dist.quantile(float(rng.uniform(0.05, 0.95))))


def generate_query(rng: np.random.Generator, catalog: dict[str, Table],
                   n_tables: int, name: str) -> Query:
    tables = list(rng.choice(list(catalog), size=n_tables, replace=False))
    tables = [str(t) for t in tables]
    # Random spanning tree (guarantees a connected join graph) ...
    order = list(rng.permutation(tables))
    edges: list[JoinEdge] = []
    seen: set[frozenset] = set()
    def fk_edge(a: str, b: str) -> JoinEdge:
        # Larger table carries the foreign key (fact -> dimension).
        if catalog[a].rows >= catalog[b].rows:
            return JoinEdge(a, b)
        return JoinEdge(b, a)

    for i in range(1, len(order)):
        parent = str(rng.choice(order[:i]))
        edges.append(fk_edge(parent, order[i]))
        seen.add(frozenset([parent, order[i]]))
    # ... plus extra edges, as real schemas have.
    for i, a in enumerate(tables):
        for b in tables[i + 1:]:
            if frozenset([a, b]) not in seen and rng.random() < 0.15:
                edges.append(fk_edge(a, b))
                seen.add(frozenset([a, b]))
    # Written order: a plausible human FROM clause -- each new table joins
    # to one already listed (nobody writes a deliberate cross product),
    # but with no regard for table sizes or filter selectivity.
    adjacency: dict[str, set[str]] = {t: set() for t in tables}
    for e in edges:
        adjacency[e.left].add(e.right)
        adjacency[e.right].add(e.left)
    written = [str(rng.choice(tables))]
    while len(written) < len(tables):
        frontier = sorted({nb for t in written for nb in adjacency[t]}
                          - set(written))
        written.append(str(rng.choice(frontier)))
    tables = written

    predicates: list[Predicate] = []
    for t in tables:
        if rng.random() < 0.50:
            first = _random_predicate(rng, catalog[t])
            predicates.append(first)
            if rng.random() < 0.25:
                predicates.append(_random_predicate(
                    rng, catalog[t], exclude={first.column}))
    return Query(tables=tables, edges=edges, predicates=predicates, name=name)


# --------------------------------------------------------------------------
# True-cost re-evaluation under perturbed selectivities
# --------------------------------------------------------------------------

def true_cost(plan: Plan, query: Query, catalog: dict[str, Table],
              predicate_factors: dict[str, float],
              edge_factors: dict[frozenset, float]) -> float:
    """Re-cost a fixed plan tree with perturbed ('true') selectivities.

    The tree shape and algorithm choices are frozen -- only cardinalities
    and the costs that depend on them change, as they would at execution
    time when the estimates turn out wrong.
    """
    pushed = pushdown_predicates(query)

    def rec(node: Plan) -> Plan:
        if node.table is not None:
            table = catalog[node.table]
            preds = pushed[node.table]
            est_sel = combine_and([
                p.estimated_selectivity(table.columns[p.column].histogram)
                for p in preds]) if preds else 1.0
            true_sel = min(1.0, est_sel * predicate_factors.get(node.table, 1.0))
            if node.kind == "Index Scan":
                col = node.sort_key.split(".")[-1] if node.sort_key else preds[0].column
                rebuilt = index_scan_plan(table, preds, true_sel, col)
            else:
                rebuilt = seq_scan_plan(table, preds, true_sel)
            rebuilt.sort_key = node.sort_key
            return rebuilt
        left, right = rec(node.left), rec(node.right)
        edges = query.edges_between(left.tables, right.tables)
        sel = 1.0
        for e in edges:
            sel *= (join_selectivity(e, catalog)
                    * edge_factors.get(frozenset([e.left, e.right]), 1.0))
        out_rows = join_output_rows(left.rows, right.rows, sel)
        if node.kind == "Hash Join":
            cost = hash_join_cost(left, right, out_rows)
        elif node.kind == "Merge Join":
            e = edges[0]
            lk = f"{e.left}.id" if e.left in left.tables else f"{e.right}.id"
            rk = f"{e.right}.id" if e.right in right.tables else f"{e.left}.id"
            cost = merge_join_cost(left, right, out_rows, lk, rk)
        else:  # Nested Loop: left = outer, right = inner as stored
            indexed = right.table is not None and bool(edges)
            cost = nested_loop_cost(left, right, out_rows, indexed)
        return Plan(kind=node.kind, rows=out_rows, cost=cost,
                    left=left, right=right, sort_key=node.sort_key,
                    tables=left.tables | right.tables)

    return rec(plan).cost


def _geomean(values: list[float]) -> float:
    return float(math.exp(np.mean(np.log(np.maximum(values, 1e-12)))))


def run_benchmark(catalog: dict[str, Table], n_queries: int = 60,
                  seed: int = 123) -> dict:
    rng = np.random.default_rng(seed)
    # Query sizes 4..10 tables, weighted towards the middle.
    sizes = rng.choice([4, 5, 6, 7, 8, 9, 10], size=n_queries,
                       p=[0.15, 0.20, 0.20, 0.15, 0.12, 0.10, 0.08])
    per_query: list[dict] = []
    for i, n in enumerate(sizes):
        query = generate_query(rng, catalog, int(n), name=f"q{i:02d}")
        dp = optimise_dp(query, catalog)
        greedy = optimise_greedy(query, catalog)
        naive = optimise_naive(query, catalog)

        # Perturbed "real world": log-normal selectivity errors.
        pred_factors = {t: float(np.exp(rng.normal(0, 0.8)))
                        for t in query.tables}
        edge_factors = {frozenset([e.left, e.right]):
                        float(np.exp(rng.normal(0, 0.5)))
                        for e in query.edges}
        per_query.append({
            "name": query.name,
            "n_tables": int(n),
            "n_edges": len(query.edges),
            "n_predicates": len(query.predicates),
            "dp_cost": dp.plan.cost,
            "greedy_cost": greedy.plan.cost,
            "naive_cost": naive.plan.cost,
            "dp_true_cost": true_cost(dp.plan, query, catalog,
                                      pred_factors, edge_factors),
            "greedy_true_cost": true_cost(greedy.plan, query, catalog,
                                          pred_factors, edge_factors),
            "naive_true_cost": true_cost(naive.plan, query, catalog,
                                         pred_factors, edge_factors),
            "dp_planning_ms": dp.planning_seconds * 1000,
            "greedy_planning_ms": greedy.planning_seconds * 1000,
            "naive_planning_ms": naive.planning_seconds * 1000,
            "dp_subsets": dp.subsets_evaluated,
            "dp_candidates": dp.join_candidates_evaluated,
            "dp_output_rows": dp.plan.rows,
        })

    def reduction(baseline_key: str, dp_key: str) -> dict:
        ratios = [q[dp_key] / q[baseline_key] for q in per_query]
        pct = [(1 - r) * 100 for r in ratios]
        return {
            "median_cost_reduction_pct": float(np.median(pct)),
            "geomean_cost_ratio": _geomean(ratios),
            "geomean_cost_reduction_pct": (1 - _geomean(ratios)) * 100,
            "worst_case_reduction_pct": float(np.min(pct)),
            "best_case_reduction_pct": float(np.max(pct)),
            "queries_dp_strictly_better": int(sum(r < 0.999 for r in ratios)),
            "queries_dp_worse": int(sum(r > 1.001 for r in ratios)),
        }

    planning_by_size: dict[str, dict] = {}
    for n in sorted({q["n_tables"] for q in per_query}):
        subset = [q for q in per_query if q["n_tables"] == n]
        planning_by_size[str(n)] = {
            "n_queries": len(subset),
            "dp_median_ms": float(np.median([q["dp_planning_ms"] for q in subset])),
            "greedy_median_ms": float(np.median([q["greedy_planning_ms"] for q in subset])),
        }

    return {
        "n_queries": n_queries,
        "per_query": per_query,
        "estimated_cost": {
            "dp_vs_naive": reduction("naive_cost", "dp_cost"),
            "dp_vs_greedy": reduction("greedy_cost", "dp_cost"),
        },
        "true_cost_perturbed": {
            "dp_vs_naive": reduction("naive_true_cost", "dp_true_cost"),
            "dp_vs_greedy": reduction("greedy_true_cost", "dp_true_cost"),
            "predicate_perturbation_sigma": 0.8,
            "join_perturbation_sigma": 0.5,
        },
        "planning_time_by_tables": planning_by_size,
    }


def selectivity_error_sample(catalog: dict[str, Table], n: int = 600,
                             seed: int = 7) -> dict:
    """Histogram-estimated vs analytic-true selectivity for random predicates."""
    rng = np.random.default_rng(seed)
    est, true = [], []
    tables = list(catalog.values())
    for _ in range(n):
        table = tables[int(rng.integers(len(tables)))]
        pred = _random_predicate(rng, table)
        col = table.columns[pred.column]
        est.append(pred.estimated_selectivity(col.histogram))
        true.append(pred.true_selectivity(col.distribution, col.ndistinct))
    est_arr, true_arr = np.array(est), np.array(true)
    # q-error: max(est/true, true/est), the standard cardinality metric.
    q_error = np.maximum(est_arr / np.maximum(true_arr, 1e-12),
                         true_arr / np.maximum(est_arr, 1e-12))
    return {
        "estimated": est,
        "true": true,
        "median_q_error": float(np.median(q_error)),
        "p90_q_error": float(np.quantile(q_error, 0.9)),
        "max_q_error": float(np.max(q_error)),
        "median_abs_error": float(np.median(np.abs(est_arr - true_arr))),
    }
