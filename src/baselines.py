"""Baseline join-ordering strategies the DP optimiser is compared against.

Both baselines use the *same* access paths, predicate pushdown and cost
model as the DP -- only the join-order search differs, so any cost gap is
purely the value of searching the plan space properly.
"""
from __future__ import annotations

import time

from .catalog import Table
from .cost_model import Plan, best_access_path
from .optimizer import OptimisationResult, make_join
from .query import Query, pushdown_predicates


def optimise_naive(query: Query, catalog: dict[str, Table]) -> OptimisationResult:
    """Left-deep tree in the order the tables were written in the query.

    This is what you get from a database with join-order optimisation
    switched off (or a hand-written query nobody tuned).
    """
    start = time.perf_counter()
    pushed = pushdown_predicates(query)
    plan = best_access_path(catalog[query.tables[0]], pushed[query.tables[0]])
    evaluated = 0
    for t in query.tables[1:]:
        nxt = best_access_path(catalog[t], pushed[t])
        plan = make_join(plan, nxt, query, catalog)
        evaluated += 1
    return OptimisationResult(plan, time.perf_counter() - start,
                              len(query.tables), evaluated)


def optimise_greedy(query: Query, catalog: dict[str, Table]) -> OptimisationResult:
    """Greedy left-deep: start from the smallest filtered table, then
    repeatedly attach whichever remaining table gives the cheapest
    immediate join.  Fast, but myopic -- it cannot see that a slightly
    expensive join now can make every later join cheap."""
    start = time.perf_counter()
    pushed = pushdown_predicates(query)
    base = {t: best_access_path(catalog[t], pushed[t]) for t in query.tables}
    remaining = set(query.tables)
    first = min(remaining, key=lambda t: base[t].rows)
    plan = base[first]
    remaining.remove(first)
    evaluated = 0
    while remaining:
        best_plan, best_table = None, None
        for t in sorted(remaining):
            candidate = make_join(plan, base[t], query, catalog)
            evaluated += 1
            if best_plan is None or candidate.cost < best_plan.cost:
                best_plan, best_table = candidate, t
        plan = best_plan
        remaining.remove(best_table)
    return OptimisationResult(plan, time.perf_counter() - start,
                              len(query.tables), evaluated)
