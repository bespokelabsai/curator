from types import SimpleNamespace

import pytest

from bespokelabs.curator.cost import cost_processor_factory, external_model_cost


def test_external_model_cost_uses_output_price():
    cost = external_model_cost("meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8", provider="klusterai")
    assert cost["input_cost_per_token"] == pytest.approx(0.20 / 1e6)
    assert cost["output_cost_per_token"] == pytest.approx(0.80 / 1e6)


def test_klusterai_cost_charges_output_tokens_at_output_price():
    config = SimpleNamespace(model="meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8", in_mtok_cost=None, out_mtok_cost=None)
    processor = cost_processor_factory(config=config, backend="klusterai")
    response = {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": config.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 1_000_000, "total_tokens": 1_000_000},
    }
    assert processor.cost(completion_response=response) == pytest.approx(0.80)


def test_external_model_cost_without_output_price_falls_back_to_input():
    cost = external_model_cost("meta-llama/llama-3.1-8b-instruct/fp-8", provider="inference.net")
    assert cost["input_cost_per_token"] == pytest.approx(0.045 / 1e6)
    assert cost["output_cost_per_token"] == pytest.approx(0.045 / 1e6)
