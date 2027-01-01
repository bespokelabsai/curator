import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from multidict import CIMultiDict

from bespokelabs.curator import LLM
from bespokelabs.curator.constants import _INTERNAL_PROMPT_KEY
from bespokelabs.curator.request_processor.online.base_online_request_processor import APIRequest
from bespokelabs.curator.request_processor.online.fireworks_online_request_processor import FireworksOnlineRequestProcessor
from bespokelabs.curator.status_tracker.online_status_tracker import OnlineStatusTracker, TokenLimitStrategy
from bespokelabs.curator.types.generic_request import GenericRequest
from bespokelabs.curator.types.token_usage import _TokenUsage


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw-key")
    monkeypatch.delenv("FIREWORKS_AI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://other.invalid")
    monkeypatch.setenv("OPENAI_API_KEY", "other-key")
    monkeypatch.setattr(FireworksOnlineRequestProcessor, "get_token_encoding", lambda self: Mock(encode=lambda value, **kwargs: list(value)))
    monkeypatch.setattr("requests.post", Mock(side_effect=AssertionError("unexpected probe")))


@pytest.mark.parametrize("model", ["accounts/fireworks/models/test", "fireworks/test", "fireworks_ai/accounts/fireworks/models/test"])
def test_auto_routing(model):
    llm = LLM(model_name=model)
    processor = llm._request_processor
    assert isinstance(processor, FireworksOnlineRequestProcessor)
    assert llm.prompt_formatter.model_name == "accounts/fireworks/models/test"
    assert processor.url == "https://api.fireworks.ai/inference/v1/chat/completions"
    assert processor.api_key == "fw-key"
    assert processor.backend == processor.compatible_provider == "fireworks"
    assert processor.check_structured_output_support()


def test_credentials_and_paused_batch(monkeypatch):
    monkeypatch.delenv("FIREWORKS_API_KEY")
    with pytest.raises(ValueError, match="FIREWORKS_API_KEY"):
        LLM(model_name="test", backend="fireworks")
    with pytest.raises(ValueError, match="Batch API is paused"):
        LLM(model_name="test", backend="fireworks", batch=True)
    processor = LLM(model_name="accounts/team/deployments/custom", backend="fireworks", backend_params={"api_key": "override"})._request_processor
    assert processor.api_key == "override"
    assert processor.config.model == "accounts/team/deployments/custom"


def api_request(processor):
    generic = GenericRequest(
        model="test",
        messages=[{"role": "user", "content": "hello"}],
        response_format={"type": "object"},
        generation_params={"temperature": 0.2},
        original_row={},
        original_row_idx=0,
    )
    return APIRequest(task_id=1, generic_request=generic, api_specific_request=processor.create_api_specific_request_online(generic), attempts_left=1)


def session_returning(status, headers):
    response = AsyncMock(status=status, headers=CIMultiDict(headers))
    response.json.return_value = {
        "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
    }
    session = Mock()
    context = AsyncMock()
    context.__aenter__.return_value = response
    session.post.return_value = context
    return session


@pytest.mark.asyncio
async def test_chat_and_dynamic_limits():
    processor = LLM(model_name="test", backend="fireworks", backend_params={"base_url": "https://test.invalid/v1/"})._request_processor
    request = api_request(processor)
    assert request.api_specific_request["model"] == "accounts/fireworks/models/test"
    assert request.api_specific_request["temperature"] == 0.2
    assert request.api_specific_request["response_format"]["json_schema"]["schema"] == {"type": "object"}
    tracker = OnlineStatusTracker(token_limit_strategy=processor.token_limit_strategy, max_tokens_per_minute=processor.max_tokens_per_minute)
    session = session_returning(200, {"X-Ratelimit-Limit-Tokens-Prompt": "80000", "X-Ratelimit-Limit-Tokens-Generated": "4000"})
    response = await processor.call_single_request(request, session, tracker)
    assert response.response_message == "{}"
    assert response.token_usage.total == 5
    assert session.post.call_args.args == ("https://test.invalid/v1/chat/completions",)
    assert session.post.call_args.kwargs["headers"] == {"Authorization": "Bearer fw-key"}
    assert tracker.max_tokens_per_minute == _TokenUsage(input=80000, output=4000)
    processor._update_limits({"x-ratelimit-limit-tokens-uncached-prompt": "50000", "x-ratelimit-limit-tokens-generated": "invalid"}, tracker)
    assert tracker.max_tokens_per_minute == _TokenUsage(input=50000, output=4000)
    processor._update_limits({"x-ratelimit-limit-tokens-uncached-prompt": "90000"}, tracker)
    assert tracker.max_tokens_per_minute.input == 80000


@pytest.mark.asyncio
async def test_rate_limit_deadline_and_manual_budgets(monkeypatch):
    processor = LLM(model_name="test", backend="fireworks", backend_params={"max_input_tokens_per_minute": 250})._request_processor
    tracker = OnlineStatusTracker(token_limit_strategy=processor.token_limit_strategy, max_requests_per_minute=processor.max_requests_per_minute)
    session = session_returning(429, {"Retry-After": "2.5", "X-Ratelimit-Limit-Tokens-Prompt": "40000", "X-Ratelimit-Limit-Tokens-Generated": "100"})
    clock = Mock(monotonic=Mock(return_value=10))
    monkeypatch.setattr("bespokelabs.curator.request_processor.online.fireworks_online_request_processor.time", clock)
    with pytest.raises(RuntimeError, match="429"):
        await processor.call_single_request(api_request(processor), session, tracker)
    assert tracker.num_rate_limit_errors == 1
    assert processor._retry_at == 12.5
    assert tracker.max_tokens_per_minute == _TokenUsage(input=250, output=100)
    tracker.available_token_capacity = _TokenUsage(input=250, output=100)
    assert tracker.has_capacity(_TokenUsage(input=25, output=512))
    processor = LLM(model_name="test", backend="fireworks", backend_params={"max_tokens_per_minute": 600})._request_processor
    assert processor.token_limit_strategy == TokenLimitStrategy.combined
    assert processor.max_tokens_per_minute == 600


@pytest.mark.asyncio
async def test_fireworks_pricing(monkeypatch):
    import litellm

    model = "fireworks_ai/accounts/fireworks/models/test"
    monkeypatch.setitem(litellm.model_cost, model, {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6, "litellm_provider": "fireworks_ai"})
    processor = LLM(model_name="test", backend="fireworks")._request_processor
    response = await processor.call_single_request(api_request(processor), session_returning(200, {}), OnlineStatusTracker())
    assert response.response_cost == pytest.approx(6e-6)


def test_legacy_credential_precedence(monkeypatch):
    monkeypatch.setenv("FIREWORKS_AI_API_KEY", "legacy")
    assert LLM("fireworks_ai/test")._request_processor.api_key == "fw-key"
    monkeypatch.delenv("FIREWORKS_API_KEY")
    assert LLM("fireworks_ai/test")._request_processor.api_key == "legacy"
    assert LLM("fireworks_ai/test", backend_params={"api_key": "explicit"})._request_processor.api_key == "explicit"


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_after,expected", [("7", 7.0), ("malformed", 4.5), (None, 4.5)])
async def test_overload_cooldown(monkeypatch, retry_after, expected):
    processor = LLM("fireworks/test", backend_params={"seconds_to_pause_on_rate_limit": 2, "max_retries": 2})._request_processor
    tracker = OnlineStatusTracker()
    clock = Mock(monotonic=Mock(return_value=10))
    monkeypatch.setattr("bespokelabs.curator.request_processor.online.fireworks_online_request_processor.time", clock)
    monkeypatch.setattr("bespokelabs.curator.request_processor.online.fireworks_online_request_processor.random.random", lambda: 0.5)
    session = session_returning(503, {"Retry-After": retry_after} if retry_after else {})
    with pytest.raises(RuntimeError, match="503"):
        await processor.call_single_request(api_request(processor), session, tracker)
    assert tracker.num_rate_limit_errors == 0
    assert processor._retry_at == 10 + expected
    sleep = AsyncMock()
    monkeypatch.setattr("bespokelabs.curator.request_processor.online.fireworks_online_request_processor.asyncio.sleep", sleep)
    clock.monotonic.side_effect = [10, 10 + expected]
    await processor.cool_down_if_rate_limit_error(tracker)
    sleep.assert_awaited_once_with(expected)


def test_row_output_estimate_overrides_global_limit():
    processor = LLM("fireworks/test", generation_params={"max_tokens": 1})._request_processor
    row = api_request(processor).generic_request
    assert processor.estimate_request_tokens(row).output == 1
    row.generation_params["max_tokens"] = 4096
    processor._add_output_token_moving_window(2000, row)
    estimate = processor.estimate_request_tokens(row)
    assert estimate.output == 2000
    assert estimate.total == estimate.input + 2000
    row.generation_params["max_tokens"] = 2
    assert processor.estimate_request_tokens(row).output == 2


def test_short_completions_do_not_reduce_long_row_reservations():
    processor = LLM("fireworks/test", generation_params={"max_tokens": 4096})._request_processor
    short = api_request(processor).generic_request
    short.generation_params["max_tokens"] = 2
    long = api_request(processor).generic_request
    long.generation_params["max_tokens"] = 4096
    for _ in range(60):
        processor._add_output_token_moving_window(1, short)
    assert processor.estimate_request_tokens(short).output == 1
    assert processor.estimate_request_tokens(long).output == 512

    processor._add_output_token_moving_window(1800, long)
    processor._add_output_token_moving_window(2, short)
    processor._add_output_token_moving_window(2200, long)
    assert processor.estimate_request_tokens(long).output == 2000
    # The mean is now just over one token, so reserve two whole tokens.
    assert processor.estimate_request_tokens(short).output == 2
    assert len(processor._output_tokens_window) == processor._output_tokens_window.maxlen


def test_completion_limit_alias_and_higher_cap_fallback():
    processor = LLM("fireworks/test", generation_params={"max_completion_tokens": 4096})._request_processor
    row = api_request(processor).generic_request
    row.generation_params = {"max_tokens": 4096}
    processor._add_output_token_moving_window(1800, row)
    row.generation_params = {"max_completion_tokens": 2}
    assert processor.estimate_request_tokens(row).output == 2
    processor._add_output_token_moving_window(1, row)
    assert processor.estimate_output_tokens() == 1800
    row.generation_params = {"max_completion_tokens": 4096}
    assert processor.estimate_request_tokens(row).output == 1800
    row.generation_params = {"max_completion_tokens": 3072}
    assert processor.estimate_request_tokens(row).output == 1800
    processor._add_output_token_moving_window(1000, row)
    row.generation_params = {"max_tokens": 3072}
    assert processor.estimate_request_tokens(row).output == 1000


def test_default_and_null_limits_share_history_without_inheriting_short_caps():
    processor = LLM("fireworks/test")._request_processor
    row = api_request(processor).generic_request
    row.generation_params = {"max_completion_tokens": 4096}
    processor._add_output_token_moving_window(1800, row)
    row.generation_params = {}
    assert processor.estimate_request_tokens(row).output == 1800

    processor = LLM("fireworks/test", generation_params={"max_completion_tokens": 2})._request_processor
    processor._add_output_token_moving_window(1)
    row.generation_params = {"max_completion_tokens": None}
    assert processor.estimate_request_tokens(row).output == 512
    processor._add_output_token_moving_window(1500, row)
    assert processor.estimate_request_tokens(row).output == 1500
    assert processor.estimate_output_tokens() == 1


def test_unknown_model_defaults_do_not_predict_explicit_limits():
    processor = LLM("fireworks/test")._request_processor
    processor._add_output_token_moving_window(8)
    assert processor.estimate_output_tokens() == 8
    assert processor.estimate_output_tokens({"max_tokens": 1024}) == 512


@pytest.mark.asyncio
async def test_null_global_choice_count_uses_one_choice():
    llm = LLM("fireworks/test", generation_params={"n": None})
    processor = llm._request_processor
    row = llm.prompt_formatter.create_generic_request({_INTERNAL_PROMPT_KEY: "hello"}, 0)
    assert "n" not in row.generation_params
    assert processor.estimate_request_tokens(row).output == 512
    request = APIRequest(task_id=1, generic_request=row, api_specific_request=processor.create_api_specific_request_online(row), attempts_left=1)
    await processor.call_single_request(request, session_returning(200, {}), OnlineStatusTracker())
    processor._add_output_token_moving_window(30, row)
    assert processor.estimate_request_tokens(row).output == 30


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [400, 408, 429, 503, 504])
@pytest.mark.parametrize("combined", [False, True])
async def test_rejected_request_releases_original_reservation(code, combined, tmp_path):
    params = {"max_tokens_per_minute": 4000} if combined else {"max_output_tokens_per_minute": 4000}
    processor = LLM("fireworks/test", backend_params=params)._request_processor
    request = api_request(processor)
    request.generic_request.generation_params["n"] = 16
    request.api_specific_request = processor.create_api_specific_request_online(request.generic_request)
    tracker = OnlineStatusTracker(token_limit_strategy=processor.token_limit_strategy, max_tokens_per_minute=processor.max_tokens_per_minute)
    tracker.update_cost_projection = Mock()
    tracker.available_token_capacity = 4000 if combined else _TokenUsage(input=100_000, output=4000)
    reserved = processor.estimate_request_tokens(request.generic_request)
    assert reserved.output == 8192
    request.refill_at_dispatch = tracker.consume_capacity(reserved)
    remaining = tracker.available_token_capacity if combined else tracker.available_token_capacity.model_copy()
    processor._add_output_token_moving_window(10)
    retries = asyncio.Queue()
    await processor.handle_single_request_with_retries(
        request, session_returning(code, {"Retry-After": "1"}), retries, str(tmp_path / "responses.jsonl"), tracker, reserved
    )
    assert retries.get_nowait() is request
    if code in (408, 504):
        assert tracker.available_token_capacity == remaining
    else:
        assert tracker.available_token_capacity == (4000 if combined else _TokenUsage(input=100_000, output=4000))


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("seconds,expected", [(15, 250), (30, 0)])
def test_delayed_rejection_does_not_refund_replenished_tokens(monkeypatch, combined, seconds, expected):
    clock = Mock(time=Mock(return_value=60))
    monkeypatch.setattr("bespokelabs.curator.status_tracker.online_status_tracker.time", clock)
    strategy = TokenLimitStrategy.combined if combined else TokenLimitStrategy.seperate
    limit = 1000 if combined else _TokenUsage(input=1000, output=1000)
    tracker = OnlineStatusTracker(token_limit_strategy=strategy, max_tokens_per_minute=limit, last_update_time=0)
    tracker.update_capacity()
    blocked = _TokenUsage(output=500)
    at_dispatch = tracker.consume_capacity(blocked)
    clock.time.return_value += seconds
    tracker.update_capacity()
    tracker.consume_capacity(_TokenUsage(output=500 + seconds * 1000 // 60))
    tracker.refund_rejected(blocked, at_dispatch)
    assert (tracker.available_token_capacity if combined else tracker.available_token_capacity.output) == expected


def test_multichoice_usage_is_normalized_per_completion():
    processor = LLM("fireworks/test")._request_processor
    row = api_request(processor).generic_request
    row.generation_params = {"max_completion_tokens": 256, "n": 8}
    assert processor.estimate_request_tokens(row).output == 2048
    processor._add_output_token_moving_window(1600, row)
    assert processor.estimate_request_tokens(row).output == 1600
    row.generation_params = {"max_tokens": 256}
    assert processor.estimate_request_tokens(row).output == 200
    processor._add_output_token_moving_window(100, row)
    row.generation_params["n"] = 3
    assert processor.estimate_request_tokens(row).output == 450


def test_merged_global_limit_caps_the_rolling_estimate():
    llm = LLM("fireworks/test", generation_params={"max_tokens": 64_000})
    processor = llm._request_processor
    row = llm.prompt_formatter.create_generic_request({_INTERNAL_PROMPT_KEY: "hello"}, 0)
    assert row.generation_params["max_tokens"] == 64_000
    assert processor.estimate_request_tokens(row).output == 512
    processor._add_output_token_moving_window(24)
    assert processor.estimate_request_tokens(row).output == 24
    row.generation_params["max_tokens"] = 10
    assert processor.estimate_request_tokens(row).output == 10


@pytest.mark.parametrize(
    "params",
    [{"max_tokens": value} for value in ("bad", -1, 1.5, True, {})]
    + [{"n": value} for value in (0, 129, "many", True)]
    + [{"max_completion_tokens": -1}, {"max_tokens": 2, "max_completion_tokens": 5}],
)
@pytest.mark.asyncio
async def test_invalid_limit_does_not_charge_capacity_or_retry(params):
    processor = LLM("fireworks/test")._request_processor
    request = api_request(processor)
    request.generic_request.generation_params.update(params)
    request.api_specific_request = processor.create_api_specific_request_online(request.generic_request)
    assert processor.estimate_request_tokens(request.generic_request) == _TokenUsage()
    session = Mock()
    with pytest.raises(ValueError, match="n must be" if "n" in params else "max_tokens"):
        await processor.call_single_request(request, session, OnlineStatusTracker())
    assert request.attempts_left == 0
    session.post.assert_not_called()


def test_malformed_limit_only_fails_its_row(tmp_path, monkeypatch):
    class Teacher(LLM):
        def prompt(self, row):
            return row["question"]

    monkeypatch.setenv("CURATOR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("CURATOR_VIEWER", "false")
    session = session_returning(200, {})
    monkeypatch.setattr("aiohttp.ClientSession.post", session.post)
    teacher = Teacher("fireworks/test", backend_params={"require_all_responses": False})
    rows = [{"question": "invalid", "generation_params": '{"max_tokens": "bad"}'}, {"question": "valid", "generation_params": '{"max_tokens": 16}'}]
    result = teacher(rows)
    assert list(result.dataset["response"]) == ["{}"]
    assert teacher._request_processor.tracker.num_tasks_failed == 1
    session.post.assert_called_once()
    assert session.post.call_args.kwargs["json"]["max_tokens"] == 16
    assert teacher._request_processor.estimate_output_tokens({"max_tokens": 16}) == 1
    assert teacher._request_processor.estimate_output_tokens({"max_tokens": 4096}) == 512


@pytest.mark.parametrize("manual", [False, True])
def test_fireworks_cost_projection_matches_completion(monkeypatch, manual):
    import litellm

    key = "fireworks_ai/accounts/fireworks/models/projection"
    monkeypatch.setitem(litellm.model_cost, key, {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6, "litellm_provider": "fireworks_ai"})
    params = {"in_mtok_cost": 3, "out_mtok_cost": 4} if manual else {}
    llm = LLM("fireworks/projection", backend_params=params)
    processor = llm._request_processor
    processor.prompt_formatter = llm.prompt_formatter
    processor.total_requests = 2
    processor.requests_to_responses([])
    tracker = processor.tracker
    expected = (3, 4) if manual else (1, 2)
    assert (tracker.input_cost_per_million, tracker.output_cost_per_million) == expected
    projection = tracker.estimate_request_cost(10, 7)
    actual = processor.completion_cost({"usage": {"prompt_tokens": 10, "completion_tokens": 7}})
    assert actual == pytest.approx(projection)
    assert actual == pytest.approx((10 * expected[0] + 7 * expected[1]) / 1e6)


def test_unknown_model_uses_fallback_without_reporting_zero(monkeypatch):
    import litellm

    from bespokelabs.curator.types.curator_response import CostInfo

    fallback = Mock(return_value=(0.0, 0.0))
    monkeypatch.setattr(litellm, "cost_per_token", fallback)
    processor = LLM("fireworks/no-price-known")._request_processor
    tracker = OnlineStatusTracker(model=processor.config.model, compatible_provider="fireworks")
    fallback.assert_called_with(model=processor.config.model, custom_llm_provider="fireworks_ai", prompt_tokens=1, completion_tokens=1)
    response = {"usage": {"prompt_tokens": 10, "completion_tokens": 7}}
    assert processor.completion_cost(response) is None
    tracker.update_cost_projection(_TokenUsage(input=10, output=7), pre_request=True)
    assert tracker.estimate_request_cost(10, 7) is None
    assert tracker.total_cost is None and tracker.projected_remaining_cost is None
    assert tracker.cost_info()["total_cost_milli_dollars"] is None
    assert tracker._format_cost() == "N/A"
    costs = CostInfo(total_cost=1)
    costs.add(CostInfo(total_cost=None, projected_remaining_cost=None))
    assert costs.total_cost is None and costs.projected_remaining_cost is None

    fallback.return_value = (1e-6, 2e-6)
    processor = LLM("fireworks/model-9b")._request_processor
    assert processor.completion_cost(response) == pytest.approx(24e-6)
