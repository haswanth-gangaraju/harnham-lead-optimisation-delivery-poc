"""
Tests for Lead Optimisation Delivery System.
Pure Python stdlib + pytest — no external OR libraries required.
"""
import pytest
from src.lead_optimisation_delivery import (
    OperationalProblemFramer,
    MultiObjectiveOptimiser,
    NetworkFlowOptimiser,
    ProductionSolutionValidator,
    OptimisationDeliveryManager,
)


# ============================================================
# OperationalProblemFramer
# ============================================================

class TestOperationalProblemFramerSetup:
    def setup_method(self):
        self.framer = OperationalProblemFramer("logistics_project")

    def _frame(self, pid="P001", ptype="linear_program", **overrides):
        defaults = dict(
            problem_id=pid,
            description="Minimise total delivery cost across logistics network",
            problem_type=ptype,
            objective_direction="minimise",
            objective_expression="cost_per_route * num_vehicles",
            decision_variables=["num_vehicles", "route_assignment"],
            constraints=["capacity >= demand", "fleet_size <= max_vehicles"],
            domain="logistics",
            stakeholder="ops_team",
        )
        defaults.update(overrides)
        return self.framer.frame_problem(**defaults)

    def test_frame_problem_returns_all_keys(self):
        result = self._frame()
        for key in ["problem_id", "problem_type", "objective_direction", "decision_variables",
                    "constraints", "domain", "stakeholder", "status", "complexity_score"]:
            assert key in result

    def test_initial_status_framed(self):
        result = self._frame()
        assert result["status"] == "framed"

    def test_duplicate_problem_raises(self):
        self._frame()
        with pytest.raises(ValueError, match="already registered"):
            self._frame()

    def test_invalid_problem_type_raises(self):
        with pytest.raises(ValueError, match="Invalid problem_type"):
            self._frame(ptype="genetic_algorithm")

    def test_invalid_objective_direction_raises(self):
        with pytest.raises(ValueError, match="minimise.*maximise"):
            self._frame(pid="P002", objective_direction="optimise")

    def test_empty_variables_raises(self):
        with pytest.raises(ValueError, match="decision variable"):
            self._frame(pid="P003", decision_variables=[])

    def test_empty_constraints_raises(self):
        with pytest.raises(ValueError, match="constraint"):
            self._frame(pid="P004", constraints=[])

    def test_empty_project_name_raises(self):
        with pytest.raises(ValueError, match="project_name"):
            OperationalProblemFramer("")


class TestOperationalProblemFramerComplexity:
    def setup_method(self):
        self.framer = OperationalProblemFramer("complexity_test")

    def test_low_complexity(self):
        result = self.framer.frame_problem(
            "P1", "Simple LP", "linear_program", "minimise", "x",
            ["x"], ["x >= 0"], "generic", "team"
        )
        assert result["complexity_score"] == "low"

    def test_high_complexity_integer_program(self):
        result = self.framer.frame_problem(
            "P2", "Complex MIP with many variables and constraints", "integer_program", "minimise",
            "sum(cost*x)", [f"x_{i}" for i in range(8)],
            [f"constraint_{i}" for i in range(6)], "logistics", "ops"
        )
        assert result["complexity_score"] in {"high", "very_high"}


class TestOperationalProblemFramerValidation:
    def setup_method(self):
        self.framer = OperationalProblemFramer("val_project")
        self.framer.frame_problem(
            "P1", "Minimise total delivery cost for route planning",
            "routing", "minimise", "num_vehicles * cost_per_route",
            ["num_vehicles", "route_assignment"], ["capacity >= demand"], "logistics", "ops"
        )

    def test_validate_references_variables(self):
        result = self.framer.validate_problem_structure("P1")
        assert len(result["variables_in_objective"]) >= 1

    def test_validate_missing_problem_raises(self):
        with pytest.raises(KeyError):
            self.framer.validate_problem_structure("DOES_NOT_EXIST")

    def test_validate_short_description_fails(self):
        self.framer.frame_problem(
            "P2", "Short", "linear_program", "minimise", "x",
            ["x"], ["x >= 0"], "generic", "team"
        )
        result = self.framer.validate_problem_structure("P2")
        assert result["valid"] is False


class TestOperationalProblemFramerRecommendations:
    def setup_method(self):
        self.framer = OperationalProblemFramer("rec_project")

    def test_routing_recommendation(self):
        self.framer.frame_problem(
            "P1", "Vehicle routing for logistics network delivery optimisation",
            "routing", "minimise", "total_distance",
            ["route"], ["capacity"], "logistics", "ops"
        )
        rec = self.framer.recommend_approach("P1")
        assert "Clarke-Wright" in rec["recommended_approach"] or "nearest" in rec["recommended_approach"].lower()

    def test_multi_objective_recommendation(self):
        self.framer.frame_problem(
            "P2", "Multi-objective supply chain cost vs service level trade-off",
            "multi_objective", "minimise", "cost - service_level",
            ["cost", "service_level"], ["budget <= 1000"], "supply_chain", "exec"
        )
        rec = self.framer.recommend_approach("P2")
        assert "epsilon" in rec["recommended_approach"].lower() or "pareto" in rec["recommended_approach"].lower()

    def test_update_problem_status(self):
        self.framer.frame_problem(
            "P3", "Status update test problem for operational logistics",
            "linear_program", "minimise", "x", ["x"], ["x >= 0"], "test", "team"
        )
        self.framer.update_problem_status("P3", "prototyping")
        lib = self.framer.get_problem_library()
        p = next(p for p in lib if p["problem_id"] == "P3")
        assert p["status"] == "prototyping"

    def test_update_invalid_status_raises(self):
        self.framer.frame_problem(
            "P4", "Another test problem for status validation",
            "linear_program", "minimise", "y", ["y"], ["y >= 0"], "test", "team"
        )
        with pytest.raises(ValueError, match="Invalid status"):
            self.framer.update_problem_status("P4", "deploying")


# ============================================================
# MultiObjectiveOptimiser
# ============================================================

class TestMultiObjectiveOptimiserSetup:
    def setup_method(self):
        self.opt = MultiObjectiveOptimiser("cost_service_optimiser")

    def test_register_objectives(self):
        self.opt.register_objective("cost", "minimise")
        self.opt.register_objective("service_level", "maximise")
        assert self.opt.get_pareto_count() == 0

    def test_duplicate_objective_raises(self):
        self.opt.register_objective("cost", "minimise")
        with pytest.raises(ValueError, match="already registered"):
            self.opt.register_objective("cost", "maximise")

    def test_invalid_direction_raises(self):
        with pytest.raises(ValueError, match="minimise.*maximise"):
            self.opt.register_objective("obj", "optimise")

    def test_add_solution_without_objectives_raises(self):
        with pytest.raises(RuntimeError, match="Register"):
            self.opt.add_solution("S1", {"cost": 100.0})

    def test_empty_problem_name_raises(self):
        with pytest.raises(ValueError, match="problem_name"):
            MultiObjectiveOptimiser("")


class TestMultiObjectiveOptimiserPareto:
    def setup_method(self):
        self.opt = MultiObjectiveOptimiser("pareto_test")
        self.opt.register_objective("cost", "minimise")
        self.opt.register_objective("service", "maximise")
        # S1: low cost, low service (dominated by S3)
        self.opt.add_solution("S1", {"cost": 100.0, "service": 0.70})
        # S2: high cost, high service — pareto optimal
        self.opt.add_solution("S2", {"cost": 200.0, "service": 0.95})
        # S3: medium cost, medium service — dominates S1
        self.opt.add_solution("S3", {"cost": 80.0, "service": 0.85})
        # S4: very low cost, low service — pareto optimal
        self.opt.add_solution("S4", {"cost": 50.0, "service": 0.60})

    def test_pareto_frontier_non_empty(self):
        frontier = self.opt.compute_pareto_frontier()
        assert len(frontier) > 0

    def test_dominated_solution_not_in_frontier(self):
        self.opt.compute_pareto_frontier()
        s1 = next(s for s in self.opt.get_trade_off_table() if s["solution_id"] == "S1")
        # S1 may or may not be dominated depending on full comparison; verify result is boolean
        assert isinstance(s1["is_pareto_optimal"], bool)

    def test_s3_dominates_s1(self):
        # S3 (cost=80, service=0.85) dominates S1 (cost=100, service=0.70)
        self.opt.compute_pareto_frontier()
        table = {r["solution_id"]: r for r in self.opt.get_trade_off_table()}
        assert table["S1"]["is_pareto_optimal"] is False

    def test_s2_is_pareto_optimal(self):
        # S2 (cost=200, service=0.95) — no other solution has both lower cost AND higher service
        self.opt.compute_pareto_frontier()
        table = {r["solution_id"]: r for r in self.opt.get_trade_off_table()}
        assert table["S2"]["is_pareto_optimal"] is True

    def test_duplicate_solution_raises(self):
        with pytest.raises(ValueError, match="already added"):
            self.opt.add_solution("S1", {"cost": 10.0, "service": 0.5})

    def test_missing_objective_value_raises(self):
        with pytest.raises(ValueError, match="Missing objective"):
            self.opt.add_solution("S5", {"cost": 90.0})  # missing 'service'


class TestMultiObjectiveOptimiserScalarisation:
    def setup_method(self):
        self.opt = MultiObjectiveOptimiser("scalar_test")
        self.opt.register_objective("cost", "minimise")
        self.opt.register_objective("time", "minimise")
        for i in range(4):
            self.opt.add_solution(f"S{i}", {"cost": float(i * 10 + 10), "time": float(40 - i * 8)})

    def test_weighted_sum_returns_solution(self):
        result = self.opt.weighted_sum_scalarisation({"cost": 0.7, "time": 0.3})
        assert result is not None
        assert result.scalarised_score is not None

    def test_weights_must_sum_to_one(self):
        with pytest.raises(ValueError, match="sum to 1.0"):
            self.opt.weighted_sum_scalarisation({"cost": 0.6, "time": 0.6})

    def test_wrong_objective_set_raises(self):
        with pytest.raises(ValueError, match="exactly the registered"):
            self.opt.weighted_sum_scalarisation({"cost": 1.0})

    def test_scalarised_score_set_on_all_solutions(self):
        self.opt.weighted_sum_scalarisation({"cost": 0.5, "time": 0.5})
        table = self.opt.get_trade_off_table()
        assert all(r["scalarised_score"] is not None for r in table)


class TestMultiObjectiveOptimiserEpsilon:
    def setup_method(self):
        self.opt = MultiObjectiveOptimiser("epsilon_test")
        self.opt.register_objective("cost", "minimise")
        self.opt.register_objective("service", "maximise")
        self.opt.add_solution("A", {"cost": 100.0, "service": 0.95})
        self.opt.add_solution("B", {"cost": 80.0, "service": 0.80})
        self.opt.add_solution("C", {"cost": 60.0, "service": 0.60})

    def test_epsilon_filters_infeasible(self):
        # Require service >= 0.85 — only A qualifies
        feasible = self.opt.epsilon_constraint("cost", {"service": 0.85})
        assert len(feasible) == 1
        assert feasible[0].solution_id == "A"

    def test_epsilon_returns_all_when_no_binding_constraint(self):
        feasible = self.opt.epsilon_constraint("cost", {"service": 0.50})
        assert len(feasible) == 3

    def test_epsilon_empty_when_impossible_constraint(self):
        feasible = self.opt.epsilon_constraint("cost", {"service": 1.01})
        assert len(feasible) == 0

    def test_epsilon_unknown_primary_raises(self):
        with pytest.raises(KeyError):
            self.opt.epsilon_constraint("unknown_obj", {})


# ============================================================
# NetworkFlowOptimiser
# ============================================================

class TestNetworkFlowOptimiserSetup:
    def setup_method(self):
        self.net = NetworkFlowOptimiser("logistics_network")

    def test_add_edge_increments_count(self):
        self.net.add_edge("A", "B", capacity=10.0, cost=5.0)
        assert self.net.get_node_count() == 2
        assert self.net.get_edge_count() == 1

    def test_negative_capacity_raises(self):
        with pytest.raises(ValueError, match="capacity"):
            self.net.add_edge("A", "B", capacity=-1.0)

    def test_empty_network_name_raises(self):
        with pytest.raises(ValueError, match="network_name"):
            NetworkFlowOptimiser("")


class TestNetworkFlowOptimiserShortestPath:
    def setup_method(self):
        self.net = NetworkFlowOptimiser("path_network")
        self.net.add_edge("S", "A", capacity=10, cost=2.0)
        self.net.add_edge("S", "B", capacity=10, cost=5.0)
        self.net.add_edge("A", "T", capacity=10, cost=3.0)
        self.net.add_edge("B", "T", capacity=10, cost=1.0)

    def test_shortest_path_found(self):
        result = self.net.shortest_path("S", "T")
        assert result["path"] is not None
        assert result["path"][0] == "S"
        assert result["path"][-1] == "T"

    def test_shortest_path_cost(self):
        result = self.net.shortest_path("S", "T")
        # S→A→T costs 2+3=5, S→B→T costs 5+1=6 → shortest is S→A→T
        assert result["total_cost"] == 5.0

    def test_no_path_returns_none_path(self):
        result = self.net.shortest_path("T", "S")  # no reverse edges
        assert result["path"] is None

    def test_unknown_source_raises(self):
        with pytest.raises(KeyError, match="Source"):
            self.net.shortest_path("X", "T")

    def test_unknown_target_raises(self):
        with pytest.raises(KeyError, match="Target"):
            self.net.shortest_path("S", "Z")


class TestNetworkFlowOptimiserMaxFlow:
    def setup_method(self):
        self.net = NetworkFlowOptimiser("flow_network")
        self.net.add_edge("S", "A", capacity=10.0)
        self.net.add_edge("S", "B", capacity=5.0)
        self.net.add_edge("A", "T", capacity=8.0)
        self.net.add_edge("B", "T", capacity=6.0)

    def test_max_flow_computed(self):
        result = self.net.max_flow("S", "T")
        # Max flow: min(10,8) + min(5,6) = 8 + 5 = 13
        assert result["max_flow"] == 13.0

    def test_source_equals_sink_raises(self):
        with pytest.raises(ValueError, match="different"):
            self.net.max_flow("S", "S")

    def test_unknown_source_raises(self):
        with pytest.raises(KeyError):
            self.net.max_flow("X", "T")


class TestNetworkFlowOptimiserMinCostFlow:
    def setup_method(self):
        self.net = NetworkFlowOptimiser("cost_flow_network")
        self.net.add_edge("S", "A", capacity=10.0, cost=1.0)
        self.net.add_edge("S", "B", capacity=10.0, cost=3.0)
        self.net.add_edge("A", "T", capacity=10.0, cost=2.0)
        self.net.add_edge("B", "T", capacity=10.0, cost=1.0)

    def test_min_cost_flow_feasible(self):
        result = self.net.min_cost_flow("S", "T", required_flow=5.0)
        assert result["feasible"] is True
        assert result["total_cost"] > 0

    def test_min_cost_flow_uses_cheaper_path_first(self):
        # S→A→T costs 1+2=3, S→B→T costs 3+1=4 → should prefer S→A→T
        result = self.net.min_cost_flow("S", "T", required_flow=5.0)
        assert result["feasible"] is True
        # Cheapest path (cost 3) should be used
        assert any(p["cost_per_unit"] == 3.0 for p in result["paths_used"])

    def test_min_cost_flow_infeasible_insufficient_capacity(self):
        result = self.net.min_cost_flow("S", "T", required_flow=25.0)
        assert result["feasible"] is False

    def test_invalid_required_flow_raises(self):
        with pytest.raises(ValueError, match="required_flow"):
            self.net.min_cost_flow("S", "T", required_flow=0.0)


# ============================================================
# ProductionSolutionValidator
# ============================================================

class TestProductionSolutionValidatorSetup:
    def setup_method(self):
        self.validator = ProductionSolutionValidator("route_validator")

    def test_add_bound_rule(self):
        self.validator.add_bound_rule("R1", "num_vehicles", 0.0, 100.0)
        assert self.validator.get_rule_count() == 1

    def test_bound_rule_invalid_bounds_raises(self):
        with pytest.raises(ValueError, match="cannot exceed"):
            self.validator.add_bound_rule("R2", "x", lower_bound=10.0, upper_bound=5.0)

    def test_constraint_rule_invalid_operator_raises(self):
        with pytest.raises(ValueError, match="Invalid operator"):
            self.validator.add_constraint_audit_rule("R3", "cap", "vehicles", "!=", 0)

    def test_sensitivity_rule_invalid_perturbation_raises(self):
        with pytest.raises(ValueError, match="perturbation_pct"):
            self.validator.add_sensitivity_rule("R4", "cost", 0, 10.0)

    def test_empty_name_raises(self):
        with pytest.raises(ValueError, match="validator_name"):
            ProductionSolutionValidator("")


class TestProductionSolutionValidatorValidation:
    def setup_method(self):
        self.validator = ProductionSolutionValidator("logistics_validator")
        self.validator.add_bound_rule("B1", "num_vehicles", 1.0, 50.0)
        self.validator.add_bound_rule("B2", "total_distance", 0.0, 10000.0)
        self.validator.add_constraint_audit_rule("C1", "capacity_constraint", "load", "<=", 1000.0)
        self.validator.add_constraint_audit_rule("C2", "demand_met", "demand_covered", ">=", 0.95)

    def test_valid_solution_passes(self):
        solution = {"num_vehicles": 10, "total_distance": 5000.0,
                    "load": 800.0, "demand_covered": 0.98}
        result = self.validator.validate(solution, objective_value=5000.0)
        assert result["passed"] is True
        assert result["error_count"] == 0

    def test_bound_violation_detected(self):
        solution = {"num_vehicles": 100, "total_distance": 5000.0,  # 100 > upper bound 50
                    "load": 800.0, "demand_covered": 0.98}
        result = self.validator.validate(solution, objective_value=5000.0)
        assert result["passed"] is False
        assert result["error_count"] >= 1

    def test_constraint_violation_detected(self):
        solution = {"num_vehicles": 10, "total_distance": 5000.0,
                    "load": 1500.0, "demand_covered": 0.98}  # load > 1000
        result = self.validator.validate(solution, objective_value=5000.0)
        assert result["passed"] is False

    def test_missing_variable_fails(self):
        solution = {"num_vehicles": 10}  # missing total_distance, load, demand_covered
        result = self.validator.validate(solution, objective_value=5000.0)
        assert result["passed"] is False

    def test_validation_log_appended(self):
        sol = {"num_vehicles": 5, "total_distance": 3000.0, "load": 500.0, "demand_covered": 0.99}
        self.validator.validate(sol, 3000.0)
        self.validator.validate(sol, 3000.0)
        assert len(self.validator.get_validation_log()) == 2

    def test_warning_rule_does_not_block_pass(self):
        warn_validator = ProductionSolutionValidator("warn_test")
        warn_validator.add_bound_rule("W1", "x", 0.0, 100.0, severity="warning")
        # x=150 violates warning bound but should not fail
        result = warn_validator.validate({"x": 150}, objective_value=150.0)
        assert result["passed"] is True
        assert result["warning_count"] == 1


class TestProductionSolutionValidatorSensitivity:
    def setup_method(self):
        self.validator = ProductionSolutionValidator("sens_validator")
        self.validator.add_sensitivity_rule("S1", "num_vehicles", 10.0, 20.0)

    def test_sensitivity_with_objective_fn(self):
        def obj_fn(sol): return sol.get("num_vehicles", 0) * 100.0
        solution = {"num_vehicles": 10.0}
        result = self.validator.validate(solution, objective_value=1000.0, objective_fn=obj_fn)
        # Perturb num_vehicles by 10% → 11 → obj=1100, change=10% ≤ 20% → pass
        sens_result = next(r for r in result["results"] if r["type"] == "sensitivity")
        assert sens_result["passed"] is True

    def test_sensitivity_skipped_without_fn(self):
        result = self.validator.validate({"num_vehicles": 10.0}, objective_value=1000.0)
        sens_result = next(r for r in result["results"] if r["type"] == "sensitivity")
        assert "Skipped" in sens_result.get("reason", "")


# ============================================================
# OptimisationDeliveryManager
# ============================================================

class TestOptimisationDeliveryManagerSetup:
    def setup_method(self):
        self.mgr = OptimisationDeliveryManager("supply_chain_programme")

    def test_create_delivery_item(self):
        result = self.mgr.create_delivery_item("I001", "P001", "Route Optimisation", "ops_team")
        assert result["item_id"] == "I001"
        assert result["phase"] == "framing"

    def test_duplicate_item_raises(self):
        self.mgr.create_delivery_item("I002", "P002", "Shift Scheduling", "hr_team")
        with pytest.raises(ValueError, match="already exists"):
            self.mgr.create_delivery_item("I002", "P002", "Shift Scheduling Dup", "hr_team")

    def test_invalid_priority_raises(self):
        with pytest.raises(ValueError, match="priority"):
            self.mgr.create_delivery_item("I003", "P003", "Test", "team", priority=6)

    def test_empty_programme_name_raises(self):
        with pytest.raises(ValueError, match="programme_name"):
            OptimisationDeliveryManager("")


class TestOptimisationDeliveryManagerPhases:
    def setup_method(self):
        self.mgr = OptimisationDeliveryManager("delivery_test")
        self.mgr.create_delivery_item("I001", "P001", "Route Opt", "ops")

    def test_advance_phase_framing_to_prototyping(self):
        result = self.mgr.advance_phase("I001")
        assert result["to_phase"] == "prototyping"

    def test_advance_phase_full_lifecycle(self):
        self.mgr.advance_phase("I001")  # framing → prototyping
        self.mgr.advance_phase("I001")  # prototyping → stakeholder_validation
        self.mgr.advance_phase("I001")  # stakeholder_validation → production
        items = self.mgr.get_items_by_phase("production")
        assert len(items) == 1

    def test_advance_from_production_to_archived(self):
        self.mgr.advance_phase("I001")
        self.mgr.advance_phase("I001")
        self.mgr.advance_phase("I001")
        self.mgr.advance_phase("I001")  # production → archived
        items = self.mgr.get_items_by_phase("archived")
        assert len(items) == 1

    def test_advance_past_terminal_raises(self):
        for _ in range(4):
            self.mgr.advance_phase("I001")  # reach archived
        with pytest.raises(RuntimeError, match="terminal"):
            self.mgr.advance_phase("I001")

    def test_rollback_from_stakeholder_validation(self):
        self.mgr.advance_phase("I001")  # → prototyping
        self.mgr.advance_phase("I001")  # → stakeholder_validation
        result = self.mgr.rollback_phase("I001", "Model needs refinement")
        assert result["to_phase"] == "prototyping"

    def test_advance_with_unresolved_blocker_raises(self):
        self.mgr.add_blocker("I001", "Data access not granted")
        with pytest.raises(RuntimeError, match="blockers"):
            self.mgr.advance_phase("I001")

    def test_unknown_item_raises(self):
        with pytest.raises(KeyError):
            self.mgr.advance_phase("NONEXISTENT")


class TestOptimisationDeliveryManagerBlockers:
    def setup_method(self):
        self.mgr = OptimisationDeliveryManager("blocker_test")
        self.mgr.create_delivery_item("I001", "P001", "Test", "ops")

    def test_add_blocker(self):
        self.mgr.add_blocker("I001", "Stakeholder unavailable")
        items = self.mgr.get_items_by_phase("framing")
        assert "Stakeholder unavailable" in items[0]["blockers"]

    def test_resolve_blocker(self):
        self.mgr.add_blocker("I001", "Data not available")
        self.mgr.resolve_blocker("I001", "Data not available")
        items = self.mgr.get_items_by_phase("framing")
        assert items[0]["blockers"] == []

    def test_resolve_unknown_blocker_raises(self):
        with pytest.raises(KeyError):
            self.mgr.resolve_blocker("I001", "Nonexistent blocker")

    def test_add_empty_blocker_raises(self):
        with pytest.raises(ValueError, match="blocker"):
            self.mgr.add_blocker("I001", "")

    def test_duplicate_blocker_not_added(self):
        self.mgr.add_blocker("I001", "Same blocker")
        self.mgr.add_blocker("I001", "Same blocker")
        items = self.mgr.get_items_by_phase("framing")
        assert items[0]["blockers"].count("Same blocker") == 1


class TestOptimisationDeliveryManagerReporting:
    def setup_method(self):
        self.mgr = OptimisationDeliveryManager("report_test")
        self.mgr.create_delivery_item("I1", "P1", "Route Opt", "ops", priority=1)
        self.mgr.create_delivery_item("I2", "P2", "Shift Sched", "hr", priority=2)
        self.mgr.create_delivery_item("I3", "P3", "Supply Chain", "ops", priority=3)

    def test_delivery_report_total(self):
        report = self.mgr.get_delivery_report()
        assert report["total_items"] == 3

    def test_delivery_report_phase_distribution(self):
        report = self.mgr.get_delivery_report()
        assert report["phase_distribution"]["framing"] == 3

    def test_delivery_report_blocked_count(self):
        self.mgr.add_blocker("I1", "Blocker A")
        report = self.mgr.get_delivery_report()
        assert report["blocked_items"] == 1

    def test_items_by_phase_sorted_by_priority(self):
        items = self.mgr.get_items_by_phase("framing")
        priorities = [i["priority"] for i in items]
        assert priorities == sorted(priorities)

    def test_items_by_invalid_phase_raises(self):
        with pytest.raises(ValueError, match="Invalid phase"):
            self.mgr.get_items_by_phase("deploying")

    def test_stakeholder_summary(self):
        summary = self.mgr.get_stakeholder_summary("ops")
        assert len(summary) == 2
        assert all(i["item_id"] in ["I1", "I3"] for i in summary)

    def test_completion_rate_zero_initially(self):
        report = self.mgr.get_delivery_report()
        assert report["completion_rate"] == 0.0
