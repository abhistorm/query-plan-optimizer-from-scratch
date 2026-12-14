"""Cost-based query optimiser from scratch (synthetic catalog)."""

from .baselines import optimise_greedy, optimise_naive
from .benchmark import generate_query, run_benchmark, selectivity_error_sample
from .catalog import build_catalog, catalog_summary
from .optimizer import brute_force_best, optimise_dp
from .plan_printer import format_plan

__all__ = [
    "build_catalog", "catalog_summary", "generate_query", "run_benchmark",
    "selectivity_error_sample", "optimise_dp", "optimise_greedy",
    "optimise_naive", "brute_force_best", "format_plan",
]
