"""PostgreSQL-flavoured cost model and the Plan node.

Costs are in abstract units where reading one page sequentially costs 1.0
(the same convention PostgreSQL uses).  The constants below mirror
PostgreSQL's defaults (seq_page_cost=1, random_page_cost=4,
cpu_tuple_cost=0.01, cpu_operator_cost=0.0025) so that the *relative*
ranking of plans behaves like a real optimiser's, even though the catalog
is synthetic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .catalog import PAGE_SIZE, Table
from .histograms import Predicate, combine_and

SEQ_PAGE_COST = 1.0
RANDOM_PAGE_COST = 4.0
CPU_TUPLE_COST = 0.01
CPU_OPERATOR_COST = 0.0025
CPU_HASH_COST = 0.005
WORK_MEM_ROWS = 20_000  # hash build side that fits in memory


@dataclass
class Plan:
    """One node of a query plan tree."""

    kind: str  # 'Seq Scan' | 'Index Scan' | 'Hash Join' | 'Merge Join' | 'Nested Loop'
    rows: float  # estimated output rows
    cost: float  # estimated total cost (including children)
    table: str | None = None
    left: "Plan | None" = None
    right: "Plan | None" = None
    predicates: list[Predicate] = field(default_factory=list)
    join_conditions: list[str] = field(default_factory=list)
    sort_key: str | None = None  # 'table.column' the output is sorted by
    detail: str = ""
    tables: frozenset = frozenset()  # base tables under this node

    @property
    def output_pages(self) -> float:
        return max(1.0, self.rows * 100.0 / PAGE_SIZE)


def sort_cost(rows: float) -> float:
    """Cost of sorting `rows` rows: ~ n log2(n) comparisons."""
    if rows <= 1:
        return 0.0
    return CPU_OPERATOR_COST * 4 * rows * math.log2(rows) + CPU_TUPLE_COST * rows


# --------------------------------------------------------------------------
# Access paths (base relations, after predicate pushdown)
# --------------------------------------------------------------------------

def seq_scan_plan(table: Table, predicates: list[Predicate],
                  selectivity: float) -> Plan:
    cost = (SEQ_PAGE_COST * table.pages
            + CPU_TUPLE_COST * table.rows
            + CPU_OPERATOR_COST * table.rows * max(len(predicates), 0))
    return Plan(kind="Seq Scan", rows=max(1.0, table.rows * selectivity),
                cost=cost, table=table.name, predicates=list(predicates),
                tables=frozenset([table.name]))


def index_scan_plan(table: Table, predicates: list[Predicate],
                    selectivity: float, index_column: str) -> Plan:
    """Index scan: random page fetches for matching rows + CPU.

    Pages fetched use the classic approximation that matching rows are
    scattered: fetched = pages * (1 - (1 - 1/pages) ** matching_rows),
    which saturates at the full table size for unselective predicates --
    exactly why a real optimiser abandons the index there.
    """
    matching = max(1.0, table.rows * selectivity)
    pages_fetched = table.pages * (1.0 - (1.0 - 1.0 / table.pages) ** matching)
    tree_descent = RANDOM_PAGE_COST * max(1.0, math.log2(max(table.rows, 2)) / 8)
    cost = (tree_descent
            + RANDOM_PAGE_COST * pages_fetched
            + CPU_TUPLE_COST * matching
            + CPU_OPERATOR_COST * matching * max(len(predicates), 1))
    return Plan(kind="Index Scan", rows=matching, cost=cost,
                table=table.name, predicates=list(predicates),
                sort_key=f"{table.name}.{index_column}",
                detail=f"using index on {index_column}",
                tables=frozenset([table.name]))


def best_access_path(table: Table, predicates: list[Predicate]) -> Plan:
    """Cheapest way to read one table with its pushed-down predicates."""
    sels = [p.estimated_selectivity(table.columns[p.column].histogram)
            for p in predicates]
    selectivity = combine_and(sels) if sels else 1.0
    candidates = [seq_scan_plan(table, predicates, selectivity)]
    for p in predicates:
        col = table.columns[p.column]
        if col.has_index:
            # The index can only help via this predicate's selectivity;
            # remaining predicates are applied as a filter.
            candidates.append(index_scan_plan(table, predicates, selectivity,
                                              p.column))
    return min(candidates, key=lambda pl: pl.cost)


# --------------------------------------------------------------------------
# Join costing
# --------------------------------------------------------------------------

def join_output_rows(left_rows: float, right_rows: float,
                     join_selectivity: float) -> float:
    return max(1.0, left_rows * right_rows * join_selectivity)


def hash_join_cost(left: Plan, right: Plan, out_rows: float) -> float:
    build, probe = (left, right) if left.rows <= right.rows else (right, left)
    batches = max(1.0, math.ceil(build.rows / WORK_MEM_ROWS))
    # Spilling to multiple batches re-reads both sides.
    spill = (batches - 1) * SEQ_PAGE_COST * (left.output_pages + right.output_pages)
    return (left.cost + right.cost + spill
            + CPU_HASH_COST * (left.rows + right.rows)
            + CPU_TUPLE_COST * out_rows)


def merge_join_cost(left: Plan, right: Plan, out_rows: float,
                    left_key: str | None, right_key: str | None) -> float:
    cost = left.cost + right.cost
    if left.sort_key != left_key:
        cost += sort_cost(left.rows)
    if right.sort_key != right_key:
        cost += sort_cost(right.rows)
    return cost + CPU_TUPLE_COST * (left.rows + right.rows + out_rows)


def index_probe_cost(outer_rows: float, out_rows: float) -> float:
    """Per-outer-row cost of one PK index probe into the inner table."""
    matches_per_outer = out_rows / max(outer_rows, 1.0)
    return RANDOM_PAGE_COST * 2 + CPU_TUPLE_COST * max(matches_per_outer, 1.0)


def nested_loop_cost(left: Plan, right: Plan, out_rows: float,
                     inner_indexed: bool) -> float:
    """Nested loop with `left` as outer, `right` as inner.

    Without an inner index the inner side is re-scanned per outer row
    (materialised once, then re-read).  With an index on the inner join
    column each outer row costs one index probe plus its matches.
    """
    if inner_indexed:
        return (left.cost + left.rows * index_probe_cost(left.rows, out_rows)
                + CPU_TUPLE_COST * out_rows)
    rescan = SEQ_PAGE_COST * right.output_pages + CPU_TUPLE_COST * right.rows
    return (left.cost + right.cost + left.rows * rescan
            + CPU_TUPLE_COST * out_rows)
