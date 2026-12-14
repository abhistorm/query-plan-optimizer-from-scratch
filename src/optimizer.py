"""Selinger-style dynamic-programming join-order optimiser.

The DP enumerates every subset of the query's tables (bushy plans
included, not just left-deep), keeping for each subset:

  * the cheapest plan overall, and
  * the cheapest plan for each *interesting order* (output sorted by a
    column that a later merge join could exploit).

Keeping the cheapest plan per (subset, sort order) is a safe dominance
rule here: every plan for a subset has the same estimated output rows
(join cardinality is order-independent), and join costs are monotone in
child cost, so a plan that is neither cheapest overall nor cheapest for
its sort order can never lead to the optimum.  The tests verify this
against brute-force enumeration on small queries.

This is the algorithm family PostgreSQL / System R use; the implementation
here is from scratch, in pure Python.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, replace

from .catalog import Table
from .cost_model import (Plan, best_access_path, hash_join_cost,
                         index_probe_cost, join_output_rows, merge_join_cost,
                         nested_loop_cost, sort_cost)
from .query import Query, join_selectivity, pushdown_predicates


@dataclass
class OptimisationResult:
    plan: Plan
    planning_seconds: float
    subsets_evaluated: int
    join_candidates_evaluated: int


def _inner_indexed(plan: Plan, catalog: dict[str, Table]) -> bool:
    """True if `plan` is a base table (FK/PK indexes assumed present)."""
    return plan.table is not None  # every base table has a PK index on id


def make_join(left: Plan, right: Plan, query: Query,
              catalog: dict[str, Table]) -> Plan:
    """Cheapest join plan for two subplans (all algorithms considered).

    Both orientations are tried for nested loop (outer/inner swap) and
    merge join keys come from the connecting edges.  Cross products
    (no connecting edge) are allowed but priced honestly -- they are
    almost never chosen when a connected alternative exists.
    """
    edges = query.edges_between(left.tables, right.tables)
    sel = 1.0
    for e in edges:
        sel *= join_selectivity(e, catalog)
    out_rows = join_output_rows(left.rows, right.rows, sel)
    conditions = [str(e) for e in edges] or ["(cross product)"]

    # Score every algorithm first; only construct the winning Plan
    # (the DP calls this tens of thousands of times per query).
    scored: list[tuple[float, str, Plan, Plan, str, str | None]] = []
    scored.append((hash_join_cost(left, right, out_rows), "Hash Join",
                   left, right, "build on smaller side", None))
    if edges:
        e = edges[0]
        left_key = f"{e.left}.id" if e.left in left.tables else f"{e.right}.id"
        right_key = f"{e.right}.id" if e.right in right.tables else f"{e.left}.id"
        scored.append((merge_join_cost(left, right, out_rows, left_key, right_key),
                       "Merge Join", left, right,
                       "output sorted by join key", left_key))
    for outer, inner in ((left, right), (right, left)):
        indexed = _inner_indexed(inner, catalog) and bool(edges)
        scored.append((nested_loop_cost(outer, inner, out_rows, indexed),
                       "Nested Loop", outer, inner,
                       "index probe on inner" if indexed else "inner re-scan",
                       None))

    cost, kind, plan_left, plan_right, detail, sort_key = min(
        scored, key=lambda item: item[0])
    if kind == "Nested Loop" and detail == "index probe on inner":
        # Show the inner side as the index probe it actually is
        # (cost/rows per outer row, as EXPLAIN reports them), not as
        # the full scan that was costed as an access path.
        plan_right = replace(
            plan_right, kind="Index Scan",
            cost=index_probe_cost(plan_left.rows, out_rows),
            rows=max(1.0, out_rows / max(plan_left.rows, 1.0)),
            detail="index probe, per outer row",
            sort_key=f"{plan_right.table}.id")
    return Plan(kind=kind, rows=out_rows, cost=cost,
                left=plan_left, right=plan_right,
                join_conditions=conditions, detail=detail,
                sort_key=sort_key, tables=left.tables | right.tables)


def _prune(plans: list[Plan]) -> list[Plan]:
    """Keep cheapest overall + non-dominated interesting orders."""
    if not plans:
        return plans
    cheapest = min(plans, key=lambda p: p.cost)
    kept: dict[str | None, Plan] = {None: cheapest}
    for p in plans:
        if p.sort_key is None:
            continue
        # Keep the cheapest plan per interesting order.  (No cost bound:
        # sortedness can propagate through a chain of merge joins, so a
        # simple one-sort bound would not be a safe dominance rule.)
        current = kept.get(p.sort_key)
        if current is None or p.cost < current.cost:
            kept[p.sort_key] = p
    return list(kept.values())


def optimise_dp(query: Query, catalog: dict[str, Table]) -> OptimisationResult:
    """Bushy DP over all subsets (Selinger dynamic programming)."""
    start = time.perf_counter()
    pushed = pushdown_predicates(query)
    base = {t: best_access_path(catalog[t], pushed[t]) for t in query.tables}

    # best[subset] = pruned list of plans for exactly that subset.
    best: dict[frozenset, list[Plan]] = {
        frozenset([t]): [base[t]] for t in query.tables
    }
    candidates_evaluated = 0

    for size in range(2, len(query.tables) + 1):
        for subset_tuple in itertools.combinations(query.tables, size):
            subset = frozenset(subset_tuple)
            plans: list[Plan] = []
            # Enumerate bipartitions; fix the first table in the left part
            # so each partition is considered once (join is commutative
            # here because make_join tries both NL orientations).
            first, rest = subset_tuple[0], subset_tuple[1:]
            for r in range(len(rest)):
                for left_rest in itertools.combinations(rest, r):
                    left_set = frozenset([first, *left_rest])
                    right_set = subset - left_set
                    if not right_set:
                        continue
                    for lp in best[left_set]:
                        for rp in best[right_set]:
                            plans.append(make_join(lp, rp, query, catalog))
                            candidates_evaluated += 1
            best[subset] = _prune(plans)

    final = min(best[frozenset(query.tables)], key=lambda p: p.cost)
    return OptimisationResult(
        plan=final,
        planning_seconds=time.perf_counter() - start,
        subsets_evaluated=len(best),
        join_candidates_evaluated=candidates_evaluated,
    )


def brute_force_best(query: Query, catalog: dict[str, Table]) -> Plan:
    """Reference optimum by exhaustive recursion with NO pruning.

    Only feasible for small queries (<= 7 tables); used by the tests to
    prove the DP's pruning never loses the true optimum under this cost
    model.
    """
    pushed = pushdown_predicates(query)
    base = {t: best_access_path(catalog[t], pushed[t]) for t in query.tables}

    def all_plans(subset: frozenset) -> list[Plan]:
        if len(subset) == 1:
            return [base[next(iter(subset))]]
        plans: list[Plan] = []
        items = sorted(subset)
        first, rest = items[0], items[1:]
        for r in range(len(rest)):
            for left_rest in itertools.combinations(rest, r):
                left_set = frozenset([first, *left_rest])
                right_set = subset - left_set
                if not right_set:
                    continue
                for lp in all_plans(left_set):
                    for rp in all_plans(right_set):
                        # Every algorithm choice, not just the cheapest:
                        # make_join already returns the cheapest algorithm
                        # for this pair of subplans, and a more expensive
                        # algorithm for the same subplans can only matter
                        # via its sort order -- merge join's.  Rebuild the
                        # merge variant explicitly when it exists.
                        plans.append(make_join(lp, rp, query, catalog))
                        merge = _merge_variant(lp, rp, query, catalog)
                        if merge is not None:
                            plans.append(merge)
        return plans

    return min(all_plans(frozenset(query.tables)), key=lambda p: p.cost)


def _merge_variant(left: Plan, right: Plan, query: Query,
                   catalog: dict[str, Table]) -> Plan | None:
    edges = query.edges_between(left.tables, right.tables)
    if not edges:
        return None
    sel = 1.0
    for e in edges:
        sel *= join_selectivity(e, catalog)
    out_rows = join_output_rows(left.rows, right.rows, sel)
    e = edges[0]
    left_key = f"{e.left}.id" if e.left in left.tables else f"{e.right}.id"
    right_key = f"{e.right}.id" if e.right in right.tables else f"{e.left}.id"
    return Plan(kind="Merge Join", rows=out_rows,
                cost=merge_join_cost(left, right, out_rows, left_key, right_key),
                left=left, right=right,
                join_conditions=[str(x) for x in edges],
                sort_key=left_key, tables=left.tables | right.tables)
