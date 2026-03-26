# harnham-lead-optimisation-delivery-poc

Production-grade Lead Optimisation Delivery System — built as a POC for the Harnham Lead Optimisation Data Scientist role (international organisation, logistics/supply chain/resource allocation).

## What This Demonstrates

Five fully-tested modules covering every JD skill:

| Module | Technique | JD Skill |
|---|---|---|
| `OperationalProblemFramer` | Problem canonicalisation, type classification, complexity scoring, solution approach recommendation | Translating operational challenges into optimisation approaches |
| `MultiObjectiveOptimiser` | Pareto-frontier exploration, epsilon-constraint method, weighted-sum scalarisation | Multi-objective trade-off analysis for logistics/supply chain |
| `NetworkFlowOptimiser` | Min-cost flow (successive shortest paths), max-flow (Edmonds-Karp), Dijkstra shortest path | Logistics planning, network optimisation |
| `ProductionSolutionValidator` | Bound checks, constraint audits, sensitivity analysis, production gate | Production-ready optimisation and simulation models |
| `OptimisationDeliveryManager` | End-to-end lifecycle (framing→prototyping→validation→production), blocker management, delivery reporting | End-to-end ownership, discovery through delivery |

## Structure

```
src/
  lead_optimisation_delivery.py  ← All 5 modules
tests/
  test_lead_optimisation_delivery.py ← 87 tests (pytest)
  conftest.py
requirements.txt
```

## Run Tests

```bash
pip install pytest
pytest tests/ -v
```

All 87 tests pass. Pure Python stdlib — no OR libraries required to run tests.

## Key Techniques

- **Problem Framing**: Canonical problem structure (objectives, constraints, decision variables, domain, stakeholder). Seven problem type classifications (LP, MIP, network flow, scheduling, routing, simulation, multi-objective). Complexity scoring based on variable/constraint count and problem type. Automated solution approach recommendation per problem type. Status lifecycle tracking (framed → prototyping → validating → production).
- **Multi-Objective Optimisation**: Pareto dominance checking (O(n²) pairwise comparison). Weighted-sum scalarisation with per-objective normalisation to [0,1] before weighting. Epsilon-constraint method: filter feasible solutions satisfying secondary objective bounds, then optimise primary objective. Full trade-off table for stakeholder decision support.
- **Network Flow**: Dijkstra shortest path with capacity-aware traversal. Edmonds-Karp max-flow via BFS augmentation with residual graph. Min-cost flow via successive shortest paths (Dijkstra on residual graph with reverse edge costs). Multi-path flow decomposition with cost-per-unit reporting.
- **Production Validation**: Variable bound rules (lower/upper). Constraint audit rules (<=, >=, ==, <, >) with LHS variable lookup. Sensitivity analysis: objective change under perturbation, configurable max change threshold. Warning vs error severity separation — warnings don't block production gate. Full validation log for audit trail.
- **Delivery Management**: Phase lifecycle with valid transition graph (framing→prototyping→stakeholder_validation→production→archived). Forward advance and backward rollback transitions. Blocker registration and resolution — advance blocked by unresolved blockers. Per-stakeholder delivery view. Programme-level delivery report with phase distribution, completion rate, and blocked item count.
