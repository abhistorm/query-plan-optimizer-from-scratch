"""EXPLAIN-style plan pretty-printer."""
from __future__ import annotations

from .cost_model import Plan


def format_plan(plan: Plan) -> str:
    """Render a plan tree the way PostgreSQL's EXPLAIN does."""
    lines: list[str] = []

    def walk(node: Plan, depth: int) -> None:
        indent = "  " * depth
        arrow = "->  " if depth else ""
        label = node.kind
        if node.table:
            label += f" on {node.table}"
        if node.detail:
            label += f" ({node.detail})"
        lines.append(f"{indent}{arrow}{label}  "
                      f"(cost={node.cost:,.1f} rows={node.rows:,.0f})")
        if node.join_conditions:
            lines.append(f"{indent}      Join Cond: "
                          + " AND ".join(node.join_conditions))
        if node.predicates:
            lines.append(f"{indent}      Filter: "
                          + " AND ".join(str(p) for p in node.predicates))
        if node.sort_key and node.kind == "Merge Join":
            lines.append(f"{indent}      Output sorted by {node.sort_key}")
        if node.left is not None:
            walk(node.left, depth + 1)
        if node.right is not None:
            walk(node.right, depth + 1)

    walk(plan, 0)
    return "\n".join(lines)


def plan_tables_in_order(plan: Plan) -> list[str]:
    """Base tables in left-to-right leaf order (the effective join order)."""
    if plan.table:
        return [plan.table]
    out: list[str] = []
    if plan.left is not None:
        out += plan_tables_in_order(plan.left)
    if plan.right is not None:
        out += plan_tables_in_order(plan.right)
    return out


def count_nodes(plan: Plan, kind: str) -> int:
    n = 1 if plan.kind == kind else 0
    if plan.left is not None:
        n += count_nodes(plan.left, kind)
    if plan.right is not None:
        n += count_nodes(plan.right, kind)
    return n
