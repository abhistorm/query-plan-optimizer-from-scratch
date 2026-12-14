"""Synthetic database catalog: tables, columns, histograms, indexes.

Everything here is synthetic and seeded.  Table/column names are generic
business-schema names; row counts and distributions are generated, not
measured from any real database.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .histograms import Distribution, EquiDepthHistogram

PAGE_SIZE = 8192


@dataclass
class Column:
    name: str
    distribution: Distribution
    ndistinct: int
    histogram: EquiDepthHistogram
    has_index: bool = False
    avg_width: int = 8


@dataclass
class Table:
    name: str
    rows: int
    columns: dict[str, Column] = field(default_factory=dict)
    row_width: int = 100

    @property
    def pages(self) -> int:
        return max(1, int(np.ceil(self.rows * self.row_width / PAGE_SIZE)))

    @property
    def key_ndistinct(self) -> int:
        """Primary-key distinct count (assumed unique)."""
        return self.rows


# (table name, plausible column names) -- a generic commerce/ops schema.
_SCHEMA = [
    ("customers", ["age", "lifetime_value", "signup_score", "region_code"]),
    ("orders", ["amount", "discount_pct", "priority", "channel_code"]),
    ("order_items", ["quantity", "unit_price", "weight_kg"]),
    ("products", ["price", "stock_level", "rating", "category_code"]),
    ("payments", ["amount", "fee", "risk_score"]),
    ("shipments", ["distance_km", "weight_kg", "delay_hours"]),
    ("employees", ["salary", "tenure_years", "performance"]),
    ("departments", ["budget", "headcount", "floor_area"]),
    ("suppliers", ["reliability", "lead_time_days", "min_order"]),
    ("inventory", ["on_hand", "reorder_point", "unit_cost"]),
    ("reviews", ["stars", "helpful_votes", "text_length"]),
    ("sessions", ["duration_s", "pages_viewed", "bounce_score"]),
    ("campaigns", ["spend", "clicks", "conversion_rate"]),
    ("warehouses", ["capacity", "utilisation", "dock_count"]),
]


def _random_distribution(rng: np.random.Generator) -> Distribution:
    kind = rng.choice(["uniform", "normal", "exponential"],
                      p=[0.35, 0.35, 0.30])
    if kind == "uniform":
        lo = float(rng.uniform(0, 50))
        hi = lo + float(rng.uniform(50, 5000))
        return Distribution("uniform", (lo, hi))
    if kind == "normal":
        mu = float(rng.uniform(50, 1000))
        sigma = mu * float(rng.uniform(0.1, 0.45))
        return Distribution("normal", (mu, sigma))
    shift = float(rng.uniform(0, 20))
    scale = float(rng.uniform(10, 800))
    return Distribution("exponential", (shift, scale))


def build_catalog(seed: int = 42) -> dict[str, Table]:
    """Build the seeded synthetic catalog (14 tables)."""
    rng = np.random.default_rng(seed)
    catalog: dict[str, Table] = {}
    for name, col_names in _SCHEMA:
        rows = int(np.exp(rng.uniform(np.log(500), np.log(500_000))))
        row_width = int(rng.integers(60, 220))
        table = Table(name=name, rows=rows, row_width=row_width)
        for col_name in col_names:
            dist = _random_distribution(rng)
            # Distinct values: between 20 and the row count.
            ndistinct = int(np.exp(rng.uniform(np.log(20), np.log(max(rows, 21)))))
            ndistinct = min(ndistinct, rows)
            hist = EquiDepthHistogram.build(dist, ndistinct, rng)
            table.columns[col_name] = Column(
                name=col_name,
                distribution=dist,
                ndistinct=ndistinct,
                histogram=hist,
                has_index=bool(rng.random() < 0.45),
                avg_width=int(rng.integers(4, 24)),
            )
        catalog[name] = table
    return catalog


def catalog_summary(catalog: dict[str, Table]) -> list[dict]:
    return [
        {"table": t.name, "rows": t.rows, "pages": t.pages,
         "columns": len(t.columns),
         "indexed_columns": sum(c.has_index for c in t.columns.values())}
        for t in catalog.values()
    ]
