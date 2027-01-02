import io

import pytest
from datasets import Dataset
from rich.console import Console

from bespokelabs.curator.agent.agent_response import MultiTurnResponse
from bespokelabs.curator.status_tracker import agent_status_tracker as ast_module
from bespokelabs.curator.status_tracker.agent_status_tracker import AgentStatusTracker, AgentTurn
from bespokelabs.curator.types.curator_response import CostInfo
from bespokelabs.curator.types.token_usage import _TokenUsage


@pytest.fixture
def plain_display(monkeypatch):
    monkeypatch.setattr(ast_module, "USE_RICH_DISPLAY", False)


def test_failed_turn_is_not_counted_as_succeeded_response(plain_display):
    tracker = AgentStatusTracker(seeder_name="seeder", partner_name="partner", max_turns=4)
    try:
        tracker.update_turn(AgentTurn.PARTNER, response_success=True, token_usage=_TokenUsage(input=100, output=40, total=140), cost=0.01)
        tracker.update_turn(AgentTurn.SEEDER, response_success=False)
        tracker.update_turn(AgentTurn.SEEDER, response_success=True, token_usage=_TokenUsage(input=80, output=20, total=100), cost=0.005)

        assert tracker.current_turn == 3
        assert tracker.num_responses == 2
        assert tracker.num_errors == 1

        mt = MultiTurnResponse(dataset=Dataset.from_dict({"role": ["partner"], "content": ["hi"]}))
        mt.update_tracker_stats(tracker)
        assert mt.request_stats.succeeded == 2
        assert mt.request_stats.failed == 1
        assert mt.token_usage.input == 180
        assert mt.token_usage.output == 60
        assert mt.token_usage.total == 240
    finally:
        tracker.stop_tracker()


def test_none_token_usage_fields_do_not_crash_tracker_or_response(plain_display):
    tracker = AgentStatusTracker(seeder_name="seeder", partner_name="partner", max_turns=2)
    try:
        partial = _TokenUsage(input=50, output=None, total=None)
        partial.output = None
        partial.total = None

        tracker.update_turn(AgentTurn.PARTNER, response_success=True, token_usage=partial, cost=0.002)
        assert tracker.total_tokens.input == 50
        assert tracker.total_tokens.output == 0
        assert tracker.total_tokens.total == 50

        mt = MultiTurnResponse(dataset=Dataset.from_dict({"role": ["partner"], "content": ["ok"]}))
        mt.update_tracker_stats(tracker)
        assert mt.token_usage.input == 50
        assert mt.token_usage.output == 0
        assert mt.token_usage.total == 50
    finally:
        tracker.stop_tracker()


def test_multiturn_response_cost_info_rates_are_scalar_floats_and_support_add(plain_display):
    tracker = AgentStatusTracker(
        seeder_name="seeder",
        partner_name="partner",
        max_turns=4,
        seeder_model="",
        partner_model="",
        input_cost_per_million={"seeder": 1.0, "partner": 3.0},
        output_cost_per_million={"seeder": 2.0, "partner": 6.0},
    )
    try:
        # Seeder uses 100 input / 50 output; Partner uses 300 input / 150 output.
        tracker.update_turn(AgentTurn.SEEDER, response_success=True, token_usage=_TokenUsage(input=100, output=50, total=150), cost=0.0002)
        tracker.update_turn(AgentTurn.PARTNER, response_success=True, token_usage=_TokenUsage(input=300, output=150, total=450), cost=0.0018)

        mt = MultiTurnResponse(dataset=Dataset.from_dict({"role": ["seeder"], "content": ["hi"]}))
        mt.update_tracker_stats(tracker)

        # Token-weighted effective rates: (100*1 + 300*3)/400 = 2.5, (50*2 + 150*6)/200 = 5.0
        assert isinstance(mt.cost_info.input_cost_per_million, float)
        assert isinstance(mt.cost_info.output_cost_per_million, float)
        assert mt.cost_info.input_cost_per_million == pytest.approx(2.5)
        assert mt.cost_info.output_cost_per_million == pytest.approx(5.0)
        assert mt.metadata["model_pricing"] == {
            "input_cost_per_million": {"seeder": 1.0, "partner": 3.0},
            "output_cost_per_million": {"seeder": 2.0, "partner": 6.0},
        }

        # Downstream CostInfo.add() must work without TypeError.
        combined = CostInfo(total_cost=0.01, input_cost_per_million=0.5, output_cost_per_million=1.0)
        combined.add(mt.cost_info)
        assert combined.input_cost_per_million == pytest.approx(3.0)
        assert combined.output_cost_per_million == pytest.approx(6.0)
    finally:
        tracker.stop_tracker()


def test_multiturn_response_effective_rate_is_none_when_active_agent_pricing_missing(plain_display):
    tracker = AgentStatusTracker(
        seeder_name="seeder",
        partner_name="partner",
        max_turns=2,
        input_cost_per_million={"seeder": 1.5, "partner": None},
        output_cost_per_million={"seeder": 3.0, "partner": None},
    )
    try:
        tracker.update_turn(AgentTurn.PARTNER, response_success=True, token_usage=_TokenUsage(input=200, output=100, total=300), cost=0.0)
        mt = MultiTurnResponse(dataset=Dataset.from_dict({"role": ["partner"], "content": ["ok"]}))
        mt.update_tracker_stats(tracker)
        assert mt.cost_info.input_cost_per_million is None
        assert mt.cost_info.output_cost_per_million is None
    finally:
        tracker.stop_tracker()


def test_rich_tracker_replaces_existing_live_display_and_stops_idempotently(monkeypatch):
    monkeypatch.setattr(ast_module, "USE_RICH_DISPLAY", True)
    buf = io.StringIO()
    test_console = Console(file=buf, width=120, force_terminal=True)
    monkeypatch.setattr(ast_module, "_CONSOLE", test_console)

    first = AgentStatusTracker(seeder_name="s1", partner_name="p1", max_turns=2)
    first.update_turn(AgentTurn.PARTNER, response_success=True, token_usage=_TokenUsage(input=10, output=5, total=15), cost=0.001)

    # Creating a second Rich tracker without stopping the first must stop the prior live display cleanly.
    second = AgentStatusTracker(seeder_name="s2", partner_name="p2", max_turns=2)
    second.update_turn(AgentTurn.PARTNER, response_success=True, token_usage=_TokenUsage(input=20, output=10, total=30), cost=0.002)

    captured_telemetry = []
    monkeypatch.setattr(ast_module.telemetry_client, "capture", lambda event: captured_telemetry.append(event))

    second.stop_tracker()
    # Second stop_tracker() must be a safe idempotent no-op.
    second.stop_tracker()
    assert len(captured_telemetry) == 1
    assert second._live is None

    first.stop_tracker()
