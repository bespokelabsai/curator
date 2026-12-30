from unittest.mock import AsyncMock, Mock

import pytest
from multidict import CIMultiDict

from bespokelabs.curator import LLM
from bespokelabs.curator.request_processor.online.base_online_request_processor import APIRequest
from bespokelabs.curator.request_processor.online.fireworks_online_request_processor import FireworksOnlineRequestProcessor
from bespokelabs.curator.status_tracker.online_status_tracker import OnlineStatusTracker, TokenLimitStrategy
from bespokelabs.curator.types.generic_request import GenericRequest
from bespokelabs.curator.types.token_usage import _TokenUsage


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw-key")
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
