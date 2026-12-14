# Query Plan Optimizer from Scratch

A cost-based query optimiser implemented from scratch in pure Python + NumPy:
equi-depth histograms for selectivity estimation, a PostgreSQL-flavoured cost
model (seq scan, index scan, nested loop, hash join, merge join), predicate
pushdown, and Selinger-style dynamic-programming join-order optimisation over
all subsets — bushy plans and *interesting orders* included.

> **Synthetic-data disclaimer.** The catalog (14 tables, 589–124,317 rows),
> column distributions and all 60 benchmark queries are generated with seeded
> RNGs. No real database was measured. Costs are in abstract units
> (1.0 = one sequential page read, as in PostgreSQL), so the numbers show how
> plan *ranking* behaves, not wall-clock execution time on any real system.

## Headline results

60 synthetic queries, 4–10 table FK→PK joins, varied predicate selectivities.
All three strategies share the same access paths, predicate pushdown and cost
model — only the join-order search differs.

| Comparison | Median cost reduction | Geometric-mean reduction | DP strictly better | DP worse |
|---|---|---|---|---|
| **Estimated cost:** DP vs naive written order | **61.1%** | **70.8%** | 56/60 | 0/60 |
| **Estimated cost:** DP vs greedy | **7.7%** | **31.9%** | 42/60 | 0/60 |
| **True cost** (perturbed selectivities): DP vs naive | 55.4% | 67.3% | 54/60 | 2/60 |
| **True cost** (perturbed selectivities): DP vs greedy | 3.0% | 29.2% | 40/60 | 4/60 |

Reading this honestly:

- The DP is optimal under *estimated* cost by construction (its bushy search
  space contains both baselines' left-deep plans), so "DP worse: 0/60" is a
  correctness check, and the size of the gap is the value of searching.
  The tests additionally verify DP cost **equals brute-force enumeration**
  (no pruning) on small queries.
- Greedy is a strong baseline: it ties the DP on 18/60 queries. But when it
  is myopic it can be *very* wrong — worst case, the DP plan is 94.5% cheaper
  than greedy's, which is why the geometric mean (31.9%) is far above the
  median (7.7%).
- **Robustness:** when every predicate selectivity is perturbed by a
  log-normal factor (σ = 0.8, i.e. typically ~2× wrong) and join selectivities
  by σ = 0.5, and each frozen plan tree is re-costed, the DP still wins on
  geometric mean (67.3% vs naive, 29.2% vs greedy) — but it does lose on a
  few queries (worst case −43.2% vs greedy). Optimal-for-the-estimates is not
  optimal-for-reality; the edge survives, it is not magic.
- Selectivity estimation from 20-bucket equi-depth histograms: median q-error
  **1.008**, p90 **1.045**, max 1.98 over 600 random predicates
  (q-error = max(est/true, true/est)).

![Estimated plan cost per query](docs/images/cost_comparison.png)

### Planning time: the exponential price

| Tables | Queries | DP median planning time | Greedy median |
|---|---|---|---|
| 4 | 7 | 0.5 ms | 0.1 ms |
| 5 | 18 | 1.6 ms | 0.2 ms |
| 6 | 9 | 5.1 ms | 0.3 ms |
| 7 | 7 | 67.0 ms | 0.5 ms |
| 8 | 9 | 191.8 ms | 0.6 ms |
| 9 | 8 | 705.5 ms | 0.8 ms |
| 10 | 2 | 2,596.2 ms | 1.0 ms |

This is exactly why PostgreSQL switches to a genetic algorithm (GEQO) above
~12 tables: exhaustive DP is unbeatable on plan quality and untenable on
planning time as joins grow.

![Planning time vs join size](docs/images/planning_time.png)

![Selectivity estimation accuracy](docs/images/selectivity_estimation.png)

![True-cost robustness under perturbed selectivities](docs/images/true_cost_robustness.png)

## Example EXPLAIN output

Actual output from `scripts/run_experiment.py` for a generated 6-table query
(written order: departments, sessions, customers, orders, employees,
payments). Note the bushy shape and the mix of hash joins and index-probe
nested loops — neither baseline can produce this tree.

```
Nested Loop (index probe on inner)  (cost=6,511.5 rows=189)
      Join Cond: customers.orders_id = orders.id
  ->  Hash Join (build on smaller side)  (cost=4,998.7 rows=189)
        Join Cond: employees.customers_id = customers.id
    ->  Nested Loop (index probe on inner)  (cost=626.7 rows=1,358)
          Join Cond: customers.sessions_id = sessions.id
      ->  Hash Join (build on smaller side)  (cost=289.1 rows=39)
            Join Cond: sessions.payments_id = payments.id
        ->  Hash Join (build on smaller side)  (cost=240.2 rows=101)
              Join Cond: departments.sessions_id = sessions.id
          ->  Seq Scan on departments  (cost=147.5 rows=162)
                Filter: departments.headcount > 193.41 AND departments.budget < 754.27
          ->  Seq Scan on sessions  (cost=81.5 rows=1,873)
                Filter: sessions.pages_viewed BETWEEN 472.48 AND 1565.21
        ->  Seq Scan on payments  (cost=44.7 rows=666)
              Filter: payments.risk_score < 253.12
      ->  Index Scan on customers (index probe, per outer row)  (cost=8.3 rows=35)
    ->  Seq Scan on employees  (cost=4,290.5 rows=14,575)
          Filter: employees.tenure_years > 3249.32
  ->  Index Scan on orders (index probe, per outer row)  (cost=8.0 rows=1)
```

## How it works

```
src/
  catalog.py       synthetic tables/columns/indexes (seeded)
  histograms.py    distributions, equi-depth histograms, predicates,
                   selectivity (equality / range / AND / OR)
  cost_model.py    Plan node + scan/join cost equations
  query.py         query + FK join edges + predicate pushdown
  optimizer.py     Selinger DP over subsets, interesting orders,
                   brute-force reference implementation
  baselines.py     naive written-order and greedy left-deep strategies
  plan_printer.py  EXPLAIN-style plan rendering
  benchmark.py     synthetic query generation, DP-vs-baselines benchmark,
                   true-cost re-evaluation under perturbed selectivities
scripts/run_experiment.py   writes results/results.json + docs/images/*.png
tests/test_optimizer.py     26 unit tests
```

### Selectivity estimation

Each column gets a 20-bucket **equi-depth histogram** built from a 20,000-row
sample (the optimiser never sees the true distribution). Range selectivity is
linear interpolation of the histogram CDF. Equality selectivity is
density-aware — the bucket's row fraction divided by the estimated distinct
values in that bucket — which reduces to the textbook `1/ndistinct` for
uniform columns and correctly charges more for values in dense regions of
skewed columns. `AND` multiplies selectivities (independence assumption);
`OR` uses `1 − Π(1 − sᵢ)`. Equi-join selectivity is
`1 / max(ndistinct_left, ndistinct_right)`, which for FK→PK joins is
`1 / parent_rows`.

### Cost model

PostgreSQL's default constants: `seq_page_cost = 1`, `random_page_cost = 4`,
`cpu_tuple_cost = 0.01`, `cpu_operator_cost = 0.0025`.

- **Seq scan:** `pages + cpu_tuple·rows + cpu_operator·rows·#predicates`
- **Index scan:** tree descent + `random_page_cost · pages_fetched`, where
  `pages_fetched = pages·(1 − (1 − 1/pages)^matching_rows)` — this saturates
  at the full table size for unselective predicates, which is precisely why
  a real optimiser abandons the index there (covered by a test).
- **Hash join:** children + hash CPU + output CPU, plus a spill penalty when
  the build side exceeds `work_mem` (20,000 rows here): extra batches
  re-read both sides.
- **Merge join:** children + sort cost `~ n·log₂n` for any input not already
  sorted on the join key. Output is sorted — an *interesting order*.
- **Nested loop:** with an inner index, one probe per outer row; without,
  the inner side is re-scanned per outer row. Both orientations are tried.

### The DP optimiser

For every subset of the query's tables (2ⁿ − 1 subsets), enumerate all
bipartitions and join the best subplans — so bushy trees are considered, not
just left-deep ones. Per subset it keeps the cheapest plan overall **and**
the cheapest plan per interesting order (output sort key). That pruning is a
safe dominance rule here: all plans for a subset have the same estimated
output rows (join cardinality is order-independent) and join costs are
monotone in child cost. The test suite proves it empirically against
brute-force enumeration with no pruning.

Predicate pushdown happens before optimisation: every single-table predicate
is assigned to its base relation, so filtering always precedes joining.

## Quick start

```bash
pip install -r requirements.txt      # numpy, matplotlib only
python scripts/run_experiment.py     # benchmark -> results/results.json + plots
python -m unittest discover -s tests -v
```

## Limitations

- Synthetic catalog and queries; no SQL parser (queries are built
  programmatically), no aggregation/GROUP BY, subqueries, outer joins,
  parallelism, or prepared-plan/generic-plan logic.
- Independence assumptions everywhere (predicates, join edges) — the same
  ones real optimisers make, and the same ones that cause cardinality
  blow-ups in practice. The perturbed-true-cost evaluation measures the
  consequence but does not fix it (no MCV lists, no multi-column statistics,
  no adaptive re-optimisation).
- FK/PK indexes are assumed to exist for index-probe nested loops; only
  single-column predicates and equi-joins are modelled.
- Planning time is pure-Python time; the exponential *shape* is the point,
  not the absolute milliseconds.

## License

MIT — see [LICENSE](LICENSE).
