"""Query representation and predicate pushdown."""
from __future__ import annotations

from dataclasses import dataclass, field

from .catalog import Table
from .histograms import Predicate


@dataclass(frozen=True)
class JoinEdge:
    """Foreign-key equi-join: left.<right>_id = right.id.

    `left` is the FK (child/fact) side, `right` the PK (parent/dimension)
    side -- the shape of almost every join in a real schema.
    """

    left: str
    right: str

    def __str__(self) -> str:
        return f"{self.left}.{self.right}_id = {self.right}.id"


@dataclass
class Query:
    tables: list[str]  # written order (the naive baseline follows this)
    edges: list[JoinEdge]
    predicates: list[Predicate] = field(default_factory=list)
    name: str = "query"

    def edges_between(self, a: frozenset, b: frozenset) -> list[JoinEdge]:
        return [e for e in self.edges
                if (e.left in a and e.right in b)
                or (e.left in b and e.right in a)]


def pushdown_predicates(query: Query) -> dict[str, list[Predicate]]:
    """Predicate pushdown: assign every single-table predicate to its base
    relation so filtering happens before any join (never after)."""
    pushed: dict[str, list[Predicate]] = {t: [] for t in query.tables}
    for p in query.predicates:
        if p.table not in pushed:
            raise ValueError(f"predicate on unknown table {p.table}")
        pushed[p.table].append(p)
    return pushed


def join_selectivity(edge: JoinEdge, catalog: dict[str, Table]) -> float:
    """Standard equi-join selectivity: 1 / max(ndistinct_left, ndistinct_right).

    For an FK->PK join both sides have ndistinct = parent row count (the
    FK column references parent keys), so selectivity is 1/parent_rows
    and joining unfiltered tables yields roughly the child row count --
    each fact row matches exactly one dimension row.
    """
    return 1.0 / catalog[edge.right].key_ndistinct
