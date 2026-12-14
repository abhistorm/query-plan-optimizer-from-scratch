"""Tests for the query-plan optimiser.  Run: python -m unittest discover -s tests -v"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baselines import optimise_greedy, optimise_naive
from src.benchmark import generate_query, selectivity_error_sample, true_cost
from src.catalog import build_catalog
from src.cost_model import (Plan, best_access_path, hash_join_cost,
                            index_scan_plan, join_output_rows, seq_scan_plan,
                            sort_cost)
from src.histograms import (Distribution, EquiDepthHistogram, Predicate,
                            combine_and, combine_or)
from src.optimizer import brute_force_best, make_join, optimise_dp
from src.plan_printer import format_plan, plan_tables_in_order
from src.query import JoinEdge, Query, join_selectivity, pushdown_predicates


class TestHistograms(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_distribution_cdf_quantile_inverse(self):
        for dist in [Distribution("uniform", (0, 100)),
                     Distribution("normal", (50, 10)),
                     Distribution("exponential", (0, 30))]:
            for p in (0.1, 0.5, 0.9):
                self.assertAlmostEqual(dist.cdf(dist.quantile(p)), p, places=6)

    def test_histogram_cdf_bounds_and_monotonic(self):
        hist = EquiDepthHistogram.build(
            Distribution("normal", (100, 20)), 500, self.rng)
        self.assertEqual(hist.cdf(-1e9), 0.0)
        self.assertEqual(hist.cdf(1e9), 1.0)
        xs = np.linspace(20, 180, 50)
        cdfs = [hist.cdf(float(x)) for x in xs]
        self.assertTrue(all(b >= a for a, b in zip(cdfs, cdfs[1:])))

    def test_histogram_range_selectivity_sane(self):
        dist = Distribution("uniform", (0, 1000))
        hist = EquiDepthHistogram.build(dist, 1000, self.rng)
        self.assertAlmostEqual(hist.range_selectivity(None, 250), 0.25, delta=0.03)
        self.assertAlmostEqual(hist.range_selectivity(250, 750), 0.5, delta=0.03)
        self.assertEqual(hist.range_selectivity(900, 100), 0.0)

    def test_equality_uniform_is_one_over_ndistinct(self):
        hist = EquiDepthHistogram.build(
            Distribution("uniform", (0, 1000)), 200, self.rng)
        self.assertAlmostEqual(hist.equality_selectivity(500), 1 / 200, delta=0.002)

    def test_equality_skewed_dense_region_higher(self):
        hist = EquiDepthHistogram.build(
            Distribution("exponential", (0, 50)), 1000, self.rng)
        self.assertGreater(hist.equality_selectivity(5),
                           hist.equality_selectivity(300))

    def test_and_or_combination(self):
        self.assertAlmostEqual(combine_and([0.5, 0.2]), 0.1)
        self.assertAlmostEqual(combine_or([0.5, 0.2]), 0.6)
        self.assertEqual(combine_and([]), 1.0)
        self.assertLessEqual(combine_or([0.9, 0.9]), 1.0)

    def test_predicate_estimated_vs_true_close_for_range(self):
        dist = Distribution("normal", (100, 25))
        hist = EquiDepthHistogram.build(dist, 800, self.rng)
        pred = Predicate("t", "c", "<", 90.0)
        self.assertAlmostEqual(pred.estimated_selectivity(hist),
                               pred.true_selectivity(dist, 800), delta=0.03)


class TestCatalogAndCostModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = build_catalog(42)

    def test_catalog_deterministic_and_sized(self):
        again = build_catalog(42)
        self.assertEqual(len(self.catalog), 14)
        for name, table in self.catalog.items():
            self.assertEqual(table.rows, again[name].rows)
            self.assertGreaterEqual(table.rows, 500)
            self.assertGreater(table.pages, 0)

    def test_index_scan_wins_when_selective_loses_when_not(self):
        # Find a table/column with an index and many pages.
        table = max(self.catalog.values(), key=lambda t: t.pages)
        col = next(iter(table.columns.values()))
        selective = index_scan_plan(table, [], 0.0001, col.name)
        unselective = index_scan_plan(table, [], 0.9, col.name)
        seq = seq_scan_plan(table, [], 0.9)
        self.assertLess(selective.cost, seq.cost)
        self.assertGreater(unselective.cost, seq.cost)

    def test_best_access_path_uses_index_for_tight_predicate(self):
        # Construct a table with a guaranteed indexed column.
        for table in self.catalog.values():
            for col in table.columns.values():
                if col.has_index and table.pages > 200:
                    tight = Predicate(table.name, col.name, "<",
                                      col.distribution.quantile(0.0005))
                    plan = best_access_path(table, [tight])
                    self.assertEqual(plan.kind, "Index Scan")
                    return
        self.fail("no indexed column on a large table in catalog")

    def test_cost_monotonicity(self):
        small = Plan(kind="Seq Scan", rows=100, cost=10, tables=frozenset(["a"]))
        big = Plan(kind="Seq Scan", rows=100_000, cost=10, tables=frozenset(["b"]))
        self.assertLess(hash_join_cost(small, small, 100),
                        hash_join_cost(big, big, 100_000))
        self.assertLess(sort_cost(100), sort_cost(10_000))
        self.assertEqual(sort_cost(1), 0.0)

    def test_join_output_rows_formula(self):
        self.assertEqual(join_output_rows(1000, 1000, 0.001), 1000.0)
        self.assertAlmostEqual(join_output_rows(1000, 500, 0.01), 5000.0)
        self.assertGreaterEqual(join_output_rows(1, 1, 1e-9), 1.0)

    def test_join_selectivity_pk_fk(self):
        names = list(self.catalog)
        edge = JoinEdge(names[0], names[1])
        # FK -> PK join: selectivity is 1 / parent (right) row count.
        expected = 1.0 / self.catalog[names[1]].rows
        self.assertAlmostEqual(join_selectivity(edge, self.catalog), expected)


class TestOptimiser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = build_catalog(42)
        cls.rng = np.random.default_rng(99)

    def _query(self, n):
        return generate_query(self.rng, self.catalog, n, f"t{n}")

    def test_pushdown_assigns_predicates_to_base_tables(self):
        query = self._query(5)
        pushed = pushdown_predicates(query)
        self.assertEqual(set(pushed), set(query.tables))
        self.assertEqual(sum(len(v) for v in pushed.values()),
                         len(query.predicates))
        for table, preds in pushed.items():
            self.assertTrue(all(p.table == table for p in preds))

    def test_pushdown_rejects_unknown_table(self):
        query = Query(tables=["customers"], edges=[],
                      predicates=[Predicate("nope", "age", "<", 1)])
        with self.assertRaises(ValueError):
            pushdown_predicates(query)

    def test_generated_query_graph_is_connected(self):
        query = self._query(8)
        adjacency = {t: set() for t in query.tables}
        for e in query.edges:
            adjacency[e.left].add(e.right)
            adjacency[e.right].add(e.left)
        seen, stack = set(), [query.tables[0]]
        while stack:
            node = stack.pop()
            if node not in seen:
                seen.add(node)
                stack.extend(adjacency[node])
        self.assertEqual(seen, set(query.tables))

    def test_dp_never_worse_than_baselines(self):
        for n in (4, 5, 6, 7, 8):
            query = self._query(n)
            dp = optimise_dp(query, self.catalog).plan.cost
            self.assertLessEqual(dp, optimise_greedy(query, self.catalog).plan.cost + 1e-9)
            self.assertLessEqual(dp, optimise_naive(query, self.catalog).plan.cost + 1e-9)

    def test_dp_matches_brute_force_small_queries(self):
        for n in (4, 5, 5, 6):
            query = self._query(n)
            dp = optimise_dp(query, self.catalog).plan.cost
            brute = brute_force_best(query, self.catalog).cost
            self.assertAlmostEqual(dp, brute, places=6)

    def test_dp_evaluates_all_subsets(self):
        query = self._query(6)
        result = optimise_dp(query, self.catalog)
        self.assertEqual(result.subsets_evaluated, 2 ** 6 - 1)
        self.assertGreater(result.join_candidates_evaluated, 0)
        self.assertGreaterEqual(result.planning_seconds, 0)

    def test_dp_plan_covers_all_tables_once(self):
        query = self._query(7)
        plan = optimise_dp(query, self.catalog).plan
        self.assertEqual(sorted(plan_tables_in_order(plan)),
                         sorted(query.tables))

    def test_plan_printer_explain_format(self):
        query = self._query(5)
        text = format_plan(optimise_dp(query, self.catalog).plan)
        self.assertIn("cost=", text)
        self.assertIn("rows=", text)
        for table in query.tables:
            self.assertIn(table, text)

    def test_merge_join_output_is_sorted(self):
        names = list(self.catalog)[:2]
        left = Plan(kind="Seq Scan", rows=50_000, cost=500, table=names[0],
                    tables=frozenset([names[0]]))
        right = Plan(kind="Seq Scan", rows=60_000, cost=600, table=names[1],
                     tables=frozenset([names[1]]))
        query = Query(tables=names, edges=[JoinEdge(*names)])
        plan = make_join(left, right, query, self.catalog)
        if plan.kind == "Merge Join":
            self.assertIsNotNone(plan.sort_key)
        # A large-large join should not pick a re-scan nested loop.
        self.assertIn(plan.kind, ("Hash Join", "Merge Join", "Nested Loop"))
        self.assertNotEqual(plan.detail, "inner re-scan")

    def test_nested_loop_index_probe_for_tiny_outer(self):
        names = list(self.catalog)[:2]
        tiny = Plan(kind="Seq Scan", rows=2, cost=5, table=names[0],
                    tables=frozenset([names[0]]))
        big_table = self.catalog[names[1]]
        big = Plan(kind="Seq Scan", rows=float(big_table.rows), cost=9999,
                   table=names[1], tables=frozenset([names[1]]))
        query = Query(tables=names, edges=[JoinEdge(*names)])
        plan = make_join(tiny, big, query, self.catalog)
        self.assertEqual(plan.kind, "Nested Loop")
        self.assertEqual(plan.right.kind, "Index Scan")

    def test_true_cost_with_no_perturbation_matches_estimate(self):
        query = self._query(6)
        plan = optimise_dp(query, self.catalog).plan
        factors = {t: 1.0 for t in query.tables}
        edge_factors = {frozenset([e.left, e.right]): 1.0 for e in query.edges}
        self.assertAlmostEqual(
            true_cost(plan, query, self.catalog, factors, edge_factors),
            plan.cost, delta=plan.cost * 0.01 + 1e-6)

    def test_true_cost_grows_when_selectivities_were_underestimated(self):
        query = self._query(6)
        plan = optimise_dp(query, self.catalog).plan
        factors = {t: 5.0 for t in query.tables}
        edge_factors = {frozenset([e.left, e.right]): 3.0 for e in query.edges}
        self.assertGreaterEqual(
            true_cost(plan, query, self.catalog, factors, edge_factors),
            plan.cost * 0.99)

    def test_selectivity_estimation_error_is_small(self):
        sample = selectivity_error_sample(self.catalog, n=300, seed=3)
        self.assertLess(sample["median_q_error"], 1.5)
        self.assertLess(sample["median_abs_error"], 0.02)


if __name__ == "__main__":
    unittest.main()
