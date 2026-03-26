"""
Lead Optimisation Delivery System.

Five production-grade modules demonstrating every JD skill for Lead Optimisation Data Scientist:

- OperationalProblemFramer   : Problem canonicalisation (objectives, constraints, variables, type)
- MultiObjectiveOptimiser    : Pareto-frontier exploration, epsilon-constraint, weighted-sum
- NetworkFlowOptimiser       : Min-cost flow, shortest path, max-flow for logistics networks
- ProductionSolutionValidator: Pre-deployment gate (feasibility, constraint audit, sensitivity)
- OptimisationDeliveryManager: End-to-end delivery lifecycle (framing→prototype→validation→production)
"""

from __future__ import annotations

import math
import heapq
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 1. OperationalProblemFramer
# ---------------------------------------------------------------------------

class OperationalProblemFramer:
    """
    Canonicalises optimisation problem statements from business requirements.
    Classifies problem type, validates structure, and manages a problem library.
    """

    VALID_PROBLEM_TYPES = {
        "linear_program",       # LP: continuous variables, linear objective + constraints
        "integer_program",      # IP/MIP: integer or mixed-integer variables
        "network_flow",         # Min-cost flow, shortest path, max-flow
        "scheduling",           # Shift, job, machine scheduling
        "routing",              # VRP, TSP, delivery routing
        "simulation",           # Discrete event or Monte Carlo simulation
        "multi_objective",      # Multi-criteria optimisation
    }

    VALID_OBJECTIVES = {"minimise", "maximise"}

    def __init__(self, project_name: str):
        if not project_name:
            raise ValueError("project_name is required")
        self.project_name = project_name
        self._problems: Dict[str, Dict[str, Any]] = {}

    def frame_problem(self, problem_id: str, description: str, problem_type: str,
                      objective_direction: str, objective_expression: str,
                      decision_variables: List[str], constraints: List[str],
                      domain: str, stakeholder: str) -> Dict[str, Any]:
        """
        Register and canonicalise a new optimisation problem statement.
        """
        if not problem_id:
            raise ValueError("problem_id is required")
        if problem_id in self._problems:
            raise ValueError(f"Problem '{problem_id}' already registered")
        if problem_type not in self.VALID_PROBLEM_TYPES:
            raise ValueError(f"Invalid problem_type '{problem_type}'. Must be one of {self.VALID_PROBLEM_TYPES}")
        if objective_direction not in self.VALID_OBJECTIVES:
            raise ValueError(f"objective_direction must be 'minimise' or 'maximise'")
        if not decision_variables:
            raise ValueError("At least one decision variable is required")
        if not constraints:
            raise ValueError("At least one constraint is required")
        problem = {
            "problem_id": problem_id,
            "description": description,
            "problem_type": problem_type,
            "objective_direction": objective_direction,
            "objective_expression": objective_expression,
            "decision_variables": list(decision_variables),
            "constraints": list(constraints),
            "domain": domain,
            "stakeholder": stakeholder,
            "status": "framed",
            "complexity_score": self._estimate_complexity(decision_variables, constraints, problem_type),
        }
        self._problems[problem_id] = problem
        return problem

    def _estimate_complexity(self, variables: List[str], constraints: List[str],
                              problem_type: str) -> str:
        """Classify complexity: low / medium / high / very_high."""
        n_vars = len(variables)
        n_cons = len(constraints)
        score = n_vars * 2 + n_cons
        type_bonus = {"integer_program": 10, "routing": 8, "multi_objective": 6,
                      "scheduling": 5, "simulation": 4, "network_flow": 3, "linear_program": 0}
        score += type_bonus.get(problem_type, 0)
        if score <= 8:
            return "low"
        elif score <= 18:
            return "medium"
        elif score <= 35:
            return "high"
        else:
            return "very_high"

    def validate_problem_structure(self, problem_id: str) -> Dict[str, Any]:
        """
        Validate a framed problem for structural completeness.
        Checks: objective is well-formed, constraints are non-empty, variables referenced in objective.
        """
        problem = self._get_problem(problem_id)
        errors = []
        warnings = []
        # Check objective references at least one variable
        obj_expr = problem["objective_expression"].lower()
        vars_referenced = [v for v in problem["decision_variables"]
                           if v.lower() in obj_expr]
        if not vars_referenced:
            warnings.append("No decision variables found in objective expression — confirm manually")
        # Warn if single constraint (usually under-constrained)
        if len(problem["constraints"]) == 1:
            warnings.append("Only one constraint — problem may be under-constrained")
        # Check description is non-trivial
        if len(problem["description"]) < 20:
            errors.append("Problem description is too brief — provide operational context")
        return {
            "problem_id": problem_id,
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "variables_in_objective": vars_referenced,
        }

    def recommend_approach(self, problem_id: str) -> Dict[str, Any]:
        """Recommend solution approach based on problem type and complexity."""
        problem = self._get_problem(problem_id)
        ptype = problem["problem_type"]
        complexity = problem["complexity_score"]
        recommendations = {
            "linear_program":  {"primary": "Simplex / interior-point (scipy.optimize.linprog)", "fallback": "PuLP LP solver"},
            "integer_program": {"primary": "Branch-and-bound (PuLP/CBC)", "fallback": "Greedy heuristic + local search"},
            "network_flow":    {"primary": "Successive shortest paths / Ford-Fulkerson", "fallback": "LP relaxation"},
            "scheduling":      {"primary": "CP-SAT / constraint programming", "fallback": "Constructive heuristic + 2-opt"},
            "routing":         {"primary": "Clarke-Wright savings + 2-opt/3-opt", "fallback": "Nearest-neighbour + Lin-Kernighan"},
            "simulation":      {"primary": "Discrete event simulation (SimPy-style)", "fallback": "Monte Carlo sampling"},
            "multi_objective": {"primary": "Epsilon-constraint method for Pareto frontier", "fallback": "Weighted-sum scalarisation"},
        }
        rec = recommendations.get(ptype, {"primary": "Custom heuristic", "fallback": "Manual analysis"})
        return {
            "problem_id": problem_id,
            "problem_type": ptype,
            "complexity": complexity,
            "recommended_approach": rec["primary"],
            "fallback_approach": rec["fallback"],
        }

    def update_problem_status(self, problem_id: str, status: str) -> None:
        """Update problem delivery status."""
        valid_statuses = {"framed", "prototyping", "validating", "production", "archived"}
        if status not in valid_statuses:
            raise ValueError(f"Invalid status '{status}'")
        self._get_problem(problem_id)["status"] = status

    def get_problem_library(self) -> List[Dict[str, Any]]:
        return list(self._problems.values())

    def _get_problem(self, problem_id: str) -> Dict[str, Any]:
        if problem_id not in self._problems:
            raise KeyError(f"Problem '{problem_id}' not found")
        return self._problems[problem_id]


# ---------------------------------------------------------------------------
# 2. MultiObjectiveOptimiser
# ---------------------------------------------------------------------------

@dataclass
class Solution:
    solution_id: str
    objective_values: Dict[str, float]   # objective_name -> value
    decision_values: Dict[str, float]    # variable_name -> value
    is_pareto_optimal: bool = False
    scalarised_score: Optional[float] = None


class MultiObjectiveOptimiser:
    """
    Multi-objective optimisation with Pareto-frontier exploration,
    epsilon-constraint method, and weighted-sum scalarisation.
    Supports trade-off analysis for logistics and supply chain problems.
    """

    def __init__(self, problem_name: str):
        if not problem_name:
            raise ValueError("problem_name is required")
        self.problem_name = problem_name
        self._objectives: Dict[str, str] = {}   # name -> "minimise"/"maximise"
        self._solutions: List[Solution] = []
        self._epsilon_bounds: Dict[str, float] = {}

    def register_objective(self, name: str, direction: str) -> None:
        """Register an objective with its optimisation direction."""
        if direction not in {"minimise", "maximise"}:
            raise ValueError("direction must be 'minimise' or 'maximise'")
        if name in self._objectives:
            raise ValueError(f"Objective '{name}' already registered")
        self._objectives[name] = direction

    def add_solution(self, solution_id: str, objective_values: Dict[str, float],
                     decision_values: Optional[Dict[str, float]] = None) -> None:
        """Add a candidate solution with its objective values."""
        if not self._objectives:
            raise RuntimeError("Register at least one objective before adding solutions")
        missing = set(self._objectives) - set(objective_values)
        if missing:
            raise ValueError(f"Missing objective values for: {missing}")
        if any(solution_id == s.solution_id for s in self._solutions):
            raise ValueError(f"Solution '{solution_id}' already added")
        self._solutions.append(Solution(
            solution_id=solution_id,
            objective_values=dict(objective_values),
            decision_values=decision_values or {},
        ))

    def _dominates(self, sol_a: Solution, sol_b: Solution) -> bool:
        """Return True if sol_a dominates sol_b (Pareto dominance)."""
        at_least_one_better = False
        for obj, direction in self._objectives.items():
            a_val = sol_a.objective_values[obj]
            b_val = sol_b.objective_values[obj]
            if direction == "minimise":
                if a_val > b_val:
                    return False
                if a_val < b_val:
                    at_least_one_better = True
            else:  # maximise
                if a_val < b_val:
                    return False
                if a_val > b_val:
                    at_least_one_better = True
        return at_least_one_better

    def compute_pareto_frontier(self) -> List[Solution]:
        """
        Identify non-dominated solutions (Pareto optimal set).
        Updates is_pareto_optimal flag on each solution.
        """
        if not self._solutions:
            return []
        pareto = []
        for candidate in self._solutions:
            dominated = any(self._dominates(other, candidate)
                            for other in self._solutions if other.solution_id != candidate.solution_id)
            candidate.is_pareto_optimal = not dominated
            if not dominated:
                pareto.append(candidate)
        return pareto

    def weighted_sum_scalarisation(self, weights: Dict[str, float]) -> Solution:
        """
        Scalarise objectives using weighted sum, return best solution.
        Weights must sum to 1.0. All objectives normalised before weighting.
        """
        if not self._solutions:
            raise RuntimeError("No solutions added")
        if set(weights) != set(self._objectives):
            raise ValueError("Weights must be provided for exactly the registered objectives")
        total_w = sum(weights.values())
        if abs(total_w - 1.0) > 1e-6:
            raise ValueError(f"Weights must sum to 1.0, got {total_w:.4f}")

        # Normalise each objective to [0,1]
        obj_min = {obj: min(s.objective_values[obj] for s in self._solutions) for obj in self._objectives}
        obj_max = {obj: max(s.objective_values[obj] for s in self._solutions) for obj in self._objectives}

        best = None
        best_score = float("inf")
        for sol in self._solutions:
            score = 0.0
            for obj, direction in self._objectives.items():
                lo, hi = obj_min[obj], obj_max[obj]
                span = hi - lo or 1.0
                normalised = (sol.objective_values[obj] - lo) / span
                if direction == "maximise":
                    normalised = 1.0 - normalised
                score += weights[obj] * normalised
            sol.scalarised_score = round(score, 6)
            if score < best_score:
                best_score = score
                best = sol
        return best  # type: ignore[return-value]

    def epsilon_constraint(self, primary_objective: str,
                            epsilon_bounds: Dict[str, float]) -> List[Solution]:
        """
        Filter solutions satisfying epsilon constraints on non-primary objectives,
        then optimise primary objective among feasible solutions.
        epsilon_bounds: {objective_name: max_allowed (for minimise) or min_required (for maximise)}
        """
        if primary_objective not in self._objectives:
            raise KeyError(f"Objective '{primary_objective}' not registered")
        feasible = []
        for sol in self._solutions:
            ok = True
            for obj, bound in epsilon_bounds.items():
                if obj == primary_objective:
                    continue
                direction = self._objectives.get(obj, "minimise")
                val = sol.objective_values.get(obj)
                if val is None:
                    ok = False; break
                if direction == "minimise" and val > bound:
                    ok = False; break
                if direction == "maximise" and val < bound:
                    ok = False; break
            if ok:
                feasible.append(sol)
        if not feasible:
            return []
        primary_dir = self._objectives[primary_objective]
        feasible.sort(
            key=lambda s: s.objective_values[primary_objective],
            reverse=(primary_dir == "maximise"),
        )
        return feasible

    def get_trade_off_table(self) -> List[Dict[str, Any]]:
        """Return all solutions with their objective values for trade-off analysis."""
        return [
            {
                "solution_id": s.solution_id,
                "is_pareto_optimal": s.is_pareto_optimal,
                "objectives": s.objective_values,
                "scalarised_score": s.scalarised_score,
            }
            for s in self._solutions
        ]

    def get_pareto_count(self) -> int:
        return sum(1 for s in self._solutions if s.is_pareto_optimal)


# ---------------------------------------------------------------------------
# 3. NetworkFlowOptimiser
# ---------------------------------------------------------------------------

class NetworkFlowOptimiser:
    """
    Network flow optimisation for logistics and supply chain problems.
    Supports: minimum cost flow, shortest path (Dijkstra), max-flow (BFS augmentation).
    """

    def __init__(self, network_name: str):
        if not network_name:
            raise ValueError("network_name is required")
        self.network_name = network_name
        # Adjacency list: node -> [(to_node, capacity, cost)]
        self._edges: Dict[str, List[Tuple[str, float, float]]] = defaultdict(list)
        self._nodes: set = set()

    def add_edge(self, from_node: str, to_node: str, capacity: float, cost: float = 0.0) -> None:
        """Add a directed edge with capacity and optional cost."""
        if capacity < 0:
            raise ValueError("capacity must be >= 0")
        self._nodes.add(from_node)
        self._nodes.add(to_node)
        self._edges[from_node].append((to_node, capacity, cost))

    def shortest_path(self, source: str, target: str) -> Dict[str, Any]:
        """
        Dijkstra's shortest path by cost. Returns path, total cost, and distance.
        Returns None path if no path exists.
        """
        if source not in self._nodes:
            raise KeyError(f"Source node '{source}' not in network")
        if target not in self._nodes:
            raise KeyError(f"Target node '{target}' not in network")
        # Min-heap: (cost, node, path)
        heap = [(0.0, source, [source])]
        visited: Dict[str, float] = {}
        while heap:
            cost, node, path = heapq.heappop(heap)
            if node in visited:
                continue
            visited[node] = cost
            if node == target:
                return {"source": source, "target": target, "path": path,
                        "total_cost": round(cost, 4), "hops": len(path) - 1}
            for neighbour, capacity, edge_cost in self._edges.get(node, []):
                if neighbour not in visited and capacity > 0:
                    heapq.heappush(heap, (cost + edge_cost, neighbour, path + [neighbour]))
        return {"source": source, "target": target, "path": None,
                "total_cost": float("inf"), "hops": -1}

    def max_flow(self, source: str, sink: str) -> Dict[str, Any]:
        """
        Max-flow using BFS augmentation (Edmonds-Karp).
        Returns total flow value.
        """
        if source not in self._nodes:
            raise KeyError(f"Source '{source}' not in network")
        if sink not in self._nodes:
            raise KeyError(f"Sink '{sink}' not in network")
        if source == sink:
            raise ValueError("Source and sink must be different nodes")

        # Build residual capacity matrix
        cap: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for node, edges in self._edges.items():
            for to, capacity, _ in edges:
                cap[node][to] += capacity

        def bfs_augment() -> Optional[Tuple[List[str], float]]:
            visited = {source}
            queue: deque = deque([(source, [source], float("inf"))])
            while queue:
                node, path, flow = queue.popleft()
                for neighbour, avail in cap[node].items():
                    if neighbour not in visited and avail > 0:
                        visited.add(neighbour)
                        new_flow = min(flow, avail)
                        new_path = path + [neighbour]
                        if neighbour == sink:
                            return new_path, new_flow
                        queue.append((neighbour, new_path, new_flow))
            return None

        total_flow = 0.0
        while True:
            result = bfs_augment()
            if result is None:
                break
            path, flow = result
            total_flow += flow
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                cap[u][v] -= flow
                cap[v][u] += flow

        return {"source": source, "sink": sink, "max_flow": round(total_flow, 4)}

    def min_cost_flow(self, source: str, sink: str, required_flow: float) -> Dict[str, Any]:
        """
        Minimum cost flow via successive shortest paths.
        Sends exactly required_flow units from source to sink at minimum cost.
        Returns total cost and flow routed per path.
        """
        if required_flow <= 0:
            raise ValueError("required_flow must be > 0")
        if source not in self._nodes or sink not in self._nodes:
            raise KeyError("Source or sink not in network")

        # Build residual structures
        cap: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        cost_map: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for node, edges in self._edges.items():
            for to, capacity, cost in edges:
                cap[node][to] += capacity
                cost_map[node][to] = cost
                cost_map[to][node] = -cost  # reverse edge cost

        remaining = required_flow
        total_cost = 0.0
        paths_used: List[Dict[str, Any]] = []

        def dijkstra_with_potentials() -> Optional[Tuple[List[str], float, float]]:
            """Find cheapest augmenting path via Dijkstra on residual graph."""
            dist = {n: float("inf") for n in self._nodes}
            dist[source] = 0.0
            prev: Dict[str, Optional[str]] = {n: None for n in self._nodes}
            heap = [(0.0, source)]
            while heap:
                d, u = heapq.heappop(heap)
                if d > dist[u]:
                    continue
                for v in self._nodes:
                    if cap[u][v] > 0:
                        new_d = d + cost_map[u][v]
                        if new_d < dist[v]:
                            dist[v] = new_d
                            prev[v] = u
                            heapq.heappush(heap, (new_d, v))
            if dist[sink] == float("inf"):
                return None
            # Reconstruct path
            path = []
            node = sink
            while node is not None:
                path.append(node)
                node = prev[node]
            path.reverse()
            # Find bottleneck capacity
            bottleneck = float("inf")
            for i in range(len(path) - 1):
                bottleneck = min(bottleneck, cap[path[i]][path[i + 1]])
            return path, dist[sink], bottleneck

        while remaining > 1e-9:
            result = dijkstra_with_potentials()
            if result is None:
                return {"feasible": False, "reason": "No augmenting path — insufficient capacity",
                        "flow_routed": round(required_flow - remaining, 4)}
            path, path_cost, bottleneck = result
            flow = min(remaining, bottleneck)
            total_cost += flow * path_cost
            remaining -= flow
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                cap[u][v] -= flow
                cap[v][u] += flow
            paths_used.append({"path": path, "flow": round(flow, 4), "cost_per_unit": round(path_cost, 4)})

        return {
            "feasible": True,
            "source": source,
            "sink": sink,
            "required_flow": required_flow,
            "total_cost": round(total_cost, 4),
            "paths_used": paths_used,
        }

    def get_node_count(self) -> int:
        return len(self._nodes)

    def get_edge_count(self) -> int:
        return sum(len(edges) for edges in self._edges.values())


# ---------------------------------------------------------------------------
# 4. ProductionSolutionValidator
# ---------------------------------------------------------------------------

@dataclass
class ValidationRule:
    rule_id: str
    name: str
    rule_type: str          # "feasibility", "bound", "constraint_audit", "sensitivity"
    check_fn_name: str      # name of the check (for documentation)
    config: Dict[str, Any] = field(default_factory=dict)
    severity: str = "error"  # "error" or "warning"


class ProductionSolutionValidator:
    """
    Pre-deployment validation gate for optimisation solutions.
    Validates feasibility, constraint satisfaction, output bounds,
    and sensitivity analysis before production promotion.
    """

    def __init__(self, validator_name: str):
        if not validator_name:
            raise ValueError("validator_name is required")
        self.validator_name = validator_name
        self._rules: List[ValidationRule] = []
        self._validation_log: List[Dict[str, Any]] = []

    def add_bound_rule(self, rule_id: str, variable: str,
                       lower_bound: Optional[float], upper_bound: Optional[float],
                       severity: str = "error") -> None:
        """Add a variable bounds check."""
        if lower_bound is not None and upper_bound is not None:
            if lower_bound > upper_bound:
                raise ValueError(f"lower_bound ({lower_bound}) cannot exceed upper_bound ({upper_bound})")
        self._rules.append(ValidationRule(
            rule_id=rule_id,
            name=f"Bound check: {variable}",
            rule_type="bound",
            check_fn_name="check_bounds",
            config={"variable": variable, "lower": lower_bound, "upper": upper_bound},
            severity=severity,
        ))

    def add_constraint_audit_rule(self, rule_id: str, constraint_name: str,
                                   lhs_variable: str, operator: str,
                                   rhs: float, severity: str = "error") -> None:
        """Add a constraint satisfaction audit rule (lhs_variable op rhs)."""
        if operator not in {"<=", ">=", "==", "<", ">"}:
            raise ValueError(f"Invalid operator '{operator}'")
        self._rules.append(ValidationRule(
            rule_id=rule_id,
            name=f"Constraint: {constraint_name} ({lhs_variable} {operator} {rhs})",
            rule_type="constraint_audit",
            check_fn_name="check_constraint",
            config={"variable": lhs_variable, "operator": operator, "rhs": rhs,
                    "constraint_name": constraint_name},
            severity=severity,
        ))

    def add_sensitivity_rule(self, rule_id: str, variable: str,
                              perturbation_pct: float, max_obj_change_pct: float) -> None:
        """Add sensitivity check: objective should not change by more than max_obj_change_pct
        when variable is perturbed by perturbation_pct."""
        if perturbation_pct <= 0:
            raise ValueError("perturbation_pct must be > 0")
        if max_obj_change_pct <= 0:
            raise ValueError("max_obj_change_pct must be > 0")
        self._rules.append(ValidationRule(
            rule_id=rule_id,
            name=f"Sensitivity: {variable} ±{perturbation_pct}% → obj change ≤{max_obj_change_pct}%",
            rule_type="sensitivity",
            check_fn_name="check_sensitivity",
            config={"variable": variable, "perturbation_pct": perturbation_pct,
                    "max_obj_change_pct": max_obj_change_pct},
        ))

    def validate(self, solution: Dict[str, float],
                 objective_value: float,
                 objective_fn: Optional[Any] = None) -> Dict[str, Any]:
        """
        Run all registered validation rules against a solution.
        solution: {variable_name: value}
        objective_value: the solution's objective value
        objective_fn: callable(solution) -> float for sensitivity checks (optional)
        """
        results = []
        errors = 0
        warnings_count = 0

        for rule in self._rules:
            result = {"rule_id": rule.rule_id, "name": rule.name,
                      "type": rule.rule_type, "severity": rule.severity}

            if rule.rule_type == "bound":
                var = rule.config["variable"]
                val = solution.get(var)
                if val is None:
                    result["passed"] = False
                    result["reason"] = f"Variable '{var}' not in solution"
                else:
                    lo = rule.config.get("lower")
                    hi = rule.config.get("upper")
                    ok = (lo is None or val >= lo) and (hi is None or val <= hi)
                    result["passed"] = ok
                    result["actual"] = val
                    if not ok:
                        result["reason"] = f"{val} outside bounds [{lo}, {hi}]"

            elif rule.rule_type == "constraint_audit":
                var = rule.config["variable"]
                op = rule.config["operator"]
                rhs = rule.config["rhs"]
                val = solution.get(var)
                if val is None:
                    result["passed"] = False
                    result["reason"] = f"Variable '{var}' not in solution"
                else:
                    checks = {
                        "<=": val <= rhs, ">=": val >= rhs, "==": abs(val - rhs) < 1e-6,
                        "<": val < rhs, ">": val > rhs,
                    }
                    result["passed"] = checks[op]
                    result["actual"] = val
                    result["rhs"] = rhs
                    if not result["passed"]:
                        result["reason"] = f"{val} {op} {rhs} violated"

            elif rule.rule_type == "sensitivity":
                var = rule.config["variable"]
                pct = rule.config["perturbation_pct"]
                max_change = rule.config["max_obj_change_pct"]
                if objective_fn is None or var not in solution:
                    result["passed"] = True  # Cannot check without objective_fn; skip
                    result["reason"] = "Skipped — no objective_fn provided"
                else:
                    orig_val = solution[var]
                    perturbed = dict(solution)
                    perturbed[var] = orig_val * (1 + pct / 100)
                    new_obj = objective_fn(perturbed)
                    change_pct = abs(new_obj - objective_value) / max(abs(objective_value), 1e-9) * 100
                    result["passed"] = change_pct <= max_change
                    result["actual_change_pct"] = round(change_pct, 4)
                    result["max_allowed_pct"] = max_change
                    if not result["passed"]:
                        result["reason"] = f"Sensitivity {change_pct:.2f}% exceeds limit {max_change}%"

            if not result.get("passed", True):
                if rule.severity == "error":
                    errors += 1
                else:
                    warnings_count += 1
            results.append(result)

        validation_record = {
            "validator": self.validator_name,
            "passed": errors == 0,
            "error_count": errors,
            "warning_count": warnings_count,
            "rule_count": len(self._rules),
            "results": results,
        }
        self._validation_log.append(validation_record)
        return validation_record

    def get_rule_count(self) -> int:
        return len(self._rules)

    def get_validation_log(self) -> List[Dict[str, Any]]:
        return list(self._validation_log)


# ---------------------------------------------------------------------------
# 5. OptimisationDeliveryManager
# ---------------------------------------------------------------------------

@dataclass
class DeliveryItem:
    item_id: str
    problem_id: str
    title: str
    phase: str          # framing, prototyping, stakeholder_validation, production
    stakeholder: str
    priority: int       # 1 (highest) to 5 (lowest)
    notes: str = ""
    blockers: List[str] = field(default_factory=list)
    phase_history: List[str] = field(default_factory=list)


class OptimisationDeliveryManager:
    """
    End-to-end optimisation delivery lifecycle management.
    Tracks items from problem framing through prototype, stakeholder validation,
    and production deployment. Manages blockers, priorities, and delivery reporting.
    """

    PHASES = ["framing", "prototyping", "stakeholder_validation", "production", "archived"]
    VALID_TRANSITIONS = {
        "framing": ["prototyping"],
        "prototyping": ["stakeholder_validation", "framing"],
        "stakeholder_validation": ["production", "prototyping"],
        "production": ["archived"],
        "archived": [],
    }

    def __init__(self, programme_name: str):
        if not programme_name:
            raise ValueError("programme_name is required")
        self.programme_name = programme_name
        self._items: Dict[str, DeliveryItem] = {}

    def create_delivery_item(self, item_id: str, problem_id: str, title: str,
                              stakeholder: str, priority: int = 3) -> Dict[str, Any]:
        """Create a new delivery item starting in 'framing' phase."""
        if item_id in self._items:
            raise ValueError(f"Delivery item '{item_id}' already exists")
        if not 1 <= priority <= 5:
            raise ValueError("priority must be between 1 and 5")
        item = DeliveryItem(
            item_id=item_id,
            problem_id=problem_id,
            title=title,
            phase="framing",
            stakeholder=stakeholder,
            priority=priority,
            phase_history=["framing"],
        )
        self._items[item_id] = item
        return {"item_id": item_id, "phase": "framing", "status": "created"}

    def advance_phase(self, item_id: str, notes: str = "") -> Dict[str, Any]:
        """Advance a delivery item to the next phase in the standard lifecycle."""
        item = self._get_item(item_id)
        if item.blockers:
            raise RuntimeError(f"Item '{item_id}' has unresolved blockers: {item.blockers}")
        current = item.phase
        valid_next = self.VALID_TRANSITIONS.get(current, [])
        if not valid_next:
            raise RuntimeError(f"Item '{item_id}' is in terminal phase '{current}'")
        # Advance to first valid next phase (standard forward progression)
        next_phase = valid_next[0]
        item.phase = next_phase
        item.phase_history.append(next_phase)
        if notes:
            item.notes = notes
        return {"item_id": item_id, "from_phase": current, "to_phase": next_phase}

    def rollback_phase(self, item_id: str, reason: str) -> Dict[str, Any]:
        """Rollback to previous phase (e.g., from stakeholder_validation to prototyping)."""
        item = self._get_item(item_id)
        current = item.phase
        valid_next = self.VALID_TRANSITIONS.get(current, [])
        rollback_targets = [p for p in valid_next if self.PHASES.index(p) < self.PHASES.index(current)]
        if not rollback_targets:
            raise RuntimeError(f"No rollback path from phase '{current}'")
        prev_phase = rollback_targets[0]
        item.phase = prev_phase
        item.phase_history.append(f"rollback:{prev_phase}")
        item.notes = f"Rollback: {reason}"
        return {"item_id": item_id, "from_phase": current, "to_phase": prev_phase, "reason": reason}

    def add_blocker(self, item_id: str, blocker: str) -> None:
        """Add a blocker to a delivery item."""
        if not blocker:
            raise ValueError("blocker description is required")
        item = self._get_item(item_id)
        if blocker not in item.blockers:
            item.blockers.append(blocker)

    def resolve_blocker(self, item_id: str, blocker: str) -> None:
        """Resolve and remove a blocker."""
        item = self._get_item(item_id)
        if blocker not in item.blockers:
            raise KeyError(f"Blocker '{blocker}' not found on item '{item_id}'")
        item.blockers.remove(blocker)

    def get_items_by_phase(self, phase: str) -> List[Dict[str, Any]]:
        """Return all delivery items in a given phase, sorted by priority."""
        if phase not in self.PHASES:
            raise ValueError(f"Invalid phase '{phase}'")
        items = [i for i in self._items.values() if i.phase == phase]
        items.sort(key=lambda x: x.priority)
        return [{"item_id": i.item_id, "title": i.title, "stakeholder": i.stakeholder,
                 "priority": i.priority, "blockers": i.blockers} for i in items]

    def get_delivery_report(self) -> Dict[str, Any]:
        """Generate a delivery status report across all phases."""
        phase_counts = {phase: 0 for phase in self.PHASES}
        blocked_count = 0
        for item in self._items.values():
            phase_counts[item.phase] += 1
            if item.blockers:
                blocked_count += 1
        return {
            "programme": self.programme_name,
            "total_items": len(self._items),
            "phase_distribution": phase_counts,
            "blocked_items": blocked_count,
            "production_items": phase_counts["production"],
            "completion_rate": round(
                (phase_counts["production"] + phase_counts["archived"]) / max(1, len(self._items)), 4
            ),
        }

    def get_stakeholder_summary(self, stakeholder: str) -> List[Dict[str, Any]]:
        """Return all delivery items for a given stakeholder."""
        items = [i for i in self._items.values() if i.stakeholder == stakeholder]
        return [{"item_id": i.item_id, "title": i.title, "phase": i.phase,
                 "priority": i.priority, "blockers": i.blockers} for i in items]

    def _get_item(self, item_id: str) -> DeliveryItem:
        if item_id not in self._items:
            raise KeyError(f"Delivery item '{item_id}' not found")
        return self._items[item_id]
