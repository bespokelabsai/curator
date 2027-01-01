"""Tests for FireworksTrainer."""

from types import SimpleNamespace
from unittest.mock import Mock, call
from weakref import ref

import pytest

from bespokelabs.curator.finetune.config import FireworksTrainerConfig
from bespokelabs.curator.finetune.trainer import FireworksTrainer
from bespokelabs.curator.finetune.trainer import fireworks_trainer as fireworks_trainer_module
from bespokelabs.curator.finetune.types import SamplingConfig, TrainingExample, TrainingResult


@pytest.fixture
def sample_data():
    """Create sample training data."""
    return [{"messages": [{"role": "user", "content": f"Q{i}"}, {"role": "assistant", "content": f"A{i}"}]} for i in range(4)]


# ---------------------------------------------------------------------------
# Mock mode (no SDK / no key)
# ---------------------------------------------------------------------------
class TestFireworksTrainerMockMode:
    """Tests for FireworksTrainer running without the SDK or an API key."""

    @pytest.fixture
    def config(self, monkeypatch):
        monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
        return FireworksTrainerConfig(base_model="qwen3-4b", epochs=1, lora_rank=8)

    @pytest.fixture
    def trainer(self, config):
        return FireworksTrainer(config)

    def test_initialization_is_mock(self, trainer):
        assert trainer.is_mock is True
        assert trainer._is_trained is False
        assert trainer._output_model is None

    def test_repr(self, trainer):
        repr_str = repr(trainer)
        assert "qwen3-4b" in repr_str
        assert "lora_rank=8" in repr_str
        assert "trained=False" in repr_str

    def test_format_example(self, trainer, sample_data):
        example = trainer.format_example(sample_data[0])
        assert isinstance(example, TrainingExample)
        assert len(example.messages) == 2
        assert example.messages[0].role == "user"

    def test_train_returns_result(self, trainer, sample_data):
        result = trainer.train(sample_data)
        assert isinstance(result, TrainingResult)
        assert result.samples_processed == 4
        assert result.total_epochs == 1
        assert result.metadata["mock"] is True

    def test_train_updates_state(self, trainer, sample_data):
        assert trainer._is_trained is False
        trainer.train(sample_data)
        assert trainer._is_trained is True
        assert trainer._output_model is not None

    def test_sample_returns_str(self, trainer, sample_data):
        trainer.train(sample_data)
        response = trainer.sample("What is Python?")
        assert isinstance(response, str)
        assert len(response) > 0

    def test_save_weights(self, trainer, sample_data):
        trainer.train(sample_data)
        weights = trainer.save_weights("unused")
        assert weights == trainer._output_model


# ---------------------------------------------------------------------------
class TestCustomFireworksTrainer:
    """Tests for custom trainer subclasses."""

    def test_custom_format_example(self):
        class CustomTrainer(FireworksTrainer):
            def format_example(self, row):
                return TrainingExample.from_dict_messages(
                    [
                        {"role": "user", "content": row["question"]},
                        {"role": "assistant", "content": row["answer"]},
                    ]
                )

        config = FireworksTrainerConfig(base_model="qwen3-4b")
        trainer = CustomTrainer(config)
        example = trainer.format_example({"question": "What is Python?", "answer": "A language."})
        assert len(example.messages) == 2
        assert example.messages[0].content == "What is Python?"


class Tokenizer:
    def get_chat_template(self):
        return "{% generation %}"

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        if add_generation_prompt:
            return [1, 2]
        return {"input_ids": [1, 2, 3, 4], "assistant_masks": [0, 0, 1, 1]}

    def decode(self, tokens, skip_special_tokens):
        assert skip_special_tokens
        return str(tokens[0])


class ModelInput(list):
    def to_ints(self):
        return list(self)


def datum(model_input, loss_fn_inputs):
    inputs = {k: SimpleNamespace(data=v) if isinstance(v, list) else v for k, v in loss_fn_inputs.items()}
    return SimpleNamespace(model_input=model_input, loss_fn_inputs=inputs)


@pytest.fixture
def sdk(monkeypatch):
    service = Mock(training_session_id="ts-1", training_session_name="accounts/me/trainingSessions/ts-1")
    client = service.create_lora_training_client.return_value
    client.run_id = "run-id"
    client.forward_backward.return_value.result.return_value.metrics = {"loss:sum": 6.0, "response_tokens": 4}
    client.save_weights_for_sampler.return_value.result.return_value.path = "snapshot"
    service.create_sampling_client.return_value.sample.return_value.result.return_value.sequences = [SimpleNamespace(tokens=[8, 9], logprobs=[-0.5, -0.5])]
    fake = SimpleNamespace(
        FiretitanServiceClient=Mock(return_value=service),
        FireworksClient=Mock(),
        AdamParams=SimpleNamespace,
        SamplingParams=SimpleNamespace,
        Datum=datum,
        ModelInput=SimpleNamespace(from_ints=ModelInput),
    )
    monkeypatch.setattr(fireworks_trainer_module, "_load_sdk", lambda: fake)
    return fake


@pytest.fixture
def trainer(sdk):
    config = FireworksTrainerConfig(base_model="student", api_key="key", epochs=2, batch_size=3, training_tier="free", learning_rate=0.0002)
    return FireworksTrainer(config, tokenizer=Tokenizer())


def test_serverless_loop_and_sampling(trainer, sdk, sample_data):
    service = sdk.FiretitanServiceClient.return_value
    client = service.create_lora_training_client.return_value
    with trainer:
        with pytest.raises(RuntimeError):
            trainer.sample("before")
        result = trainer.train(iter(sample_data))
        sdk.FiretitanServiceClient.assert_called_once_with(api_key="key", base_url="https://api.fireworks.ai/training/v1/serverless")
        service.create_lora_training_client.assert_called_once_with(
            base_model="accounts/fireworks/models/student", rank=8, training_tier="free", user_metadata={"display_name": "curator-sft"}
        )
        assert result.total_steps == 4
        assert result.loss_history == [1.5] * 4
        assert result.samples_processed == 8
        assert result.tokens_processed == 24
        assert result.metadata["run_id"] == "run-id"
        assert result.weights_name == "snapshot"
        assert [len(c.args[0]) for c in client.forward_backward.call_args_list] == [3, 1, 3, 1]
        data, objective = client.forward_backward.call_args.args
        assert objective == "cross_entropy"
        assert data[0].model_input == [1, 2, 3]
        assert data[0].loss_fn_inputs["target_tokens"].data == [2, 3, 4]
        assert data[0].loss_fn_inputs["weights"].data == [0, 1, 1]
        assert client.optim_step.return_value.result.call_count == 4
        assert all(call.kwargs["grad_accumulation_normalization"] == "num_loss_tokens" for call in client.optim_step.call_args_list)
        assert client.optim_step.call_args.args[0].learning_rate == 0.0002
        assert trainer.sample("hello", SamplingConfig(stop_sequences=["stop"]), system_prompt="system") == "8"
        sampler = service.create_sampling_client.return_value
        assert sampler.sample.call_args.kwargs["sampling_params"].stop == ["stop"]
        assert trainer.sample("again") == "8"
        service.create_sampling_client.assert_called_once_with(model_path="snapshot", tokenizer=trainer._tokenizer)
        trainer.save_weights("another")
        with pytest.raises(ValueError):
            trainer.save_weights("final")
    trainer.close()
    sampler.close.assert_called_once()
    service.delete_training_session.assert_called_once()
    service.close.assert_called_once()
    with pytest.raises(RuntimeError):
        trainer.sample("after")


@pytest.mark.parametrize("stage", ["forward_backward", "optim_step", "save_weights_for_sampler"])
def test_failed_retrain_invalidates_weights(trainer, sdk, sample_data, stage):
    trainer.train(sample_data)
    service = sdk.FiretitanServiceClient.return_value
    getattr(trainer._client, stage).return_value.result.side_effect = RuntimeError("failed")
    with pytest.raises(RuntimeError, match="failed"):
        trainer.train(sample_data)
    assert service.delete_training_session.call_count == 2
    assert service.close.call_count == 2
    assert trainer.output_model is None
    with pytest.raises(RuntimeError):
        trainer.sample("no stale weights")


def test_invalid_input(trainer, sample_data):
    with pytest.raises(ValueError, match="empty"):
        trainer.train([])
    with pytest.raises(ValueError, match="assistant"):
        trainer.train([{"messages": [{"role": "user", "content": "question"}]}])
    trainer.config.max_context_length = 3
    with pytest.raises(ValueError, match="max_context_length"):
        trainer.train(sample_data)


def test_promotion_uses_exact_run(trainer, sdk, sample_data):
    trainer.config.output_model = "student-v2"
    control = sdk.FireworksClient.return_value
    control.list_training_session_checkpoints.return_value = [
        {"promotable": True, "checkpointName": "another-final-abcd", "name": "other"},
        {"promotable": True, "checkpointName": "run-id-final-abcd", "name": "target"},
    ]
    control.promote_session_checkpoint.return_value = {"name": "accounts/me/models/student-v2"}
    with trainer:
        assert trainer.train(sample_data).weights_name == "accounts/me/models/student-v2"
        control.promote_session_checkpoint.assert_called_once_with(name="target", output_model_id="student-v2", base_model="accounts/fireworks/models/student")
        assert trainer.sample("hello") == "8"
        assert trainer._service.create_sampling_client.call_args.kwargs["model_path"] == "snapshot"
    control.close.assert_called_once()


def test_dpo(trainer, sdk):
    service = sdk.FiretitanServiceClient.return_value
    policy = service.create_lora_training_client.return_value
    policy.save_weights_for_sampler.return_value.result.side_effect = [SimpleNamespace(path="initial"), SimpleNamespace(path="trained")]
    reference = service.create_sampling_client.return_value
    reference.compute_logprobs.return_value.result.return_value = [None, -2.0, -1.0, -1.0]
    policy.forward.return_value.result.return_value.loss_fn_outputs = [{"logprobs": SimpleNamespace(data=[-1.0] * 3)}] * 2
    with trainer:
        result = trainer.train_dpo([{"prompt": "question", "chosen": "yes", "rejected": "no"}])
    assert result.final_loss == pytest.approx(0.69314718)
    data, objective = policy.forward_backward.call_args.args
    assert objective == "cross_entropy"
    assert data[0].loss_fn_inputs["weights"].data == pytest.approx([0, 0.05, 0.05])
    assert data[1].loss_fn_inputs["weights"].data == pytest.approx([0, -0.05, -0.05])
    assert result.weights_name == "trained"
    assert policy.save_weights_for_sampler.call_args_list == [call("dpo-reference"), call("final")]
    service.create_reference_client.assert_not_called()
    service.create_sampling_client.assert_called_once_with(model_path="initial", tokenizer=trainer._tokenizer)
    assert reference.compute_logprobs.call_args_list == [call([1, 2, 3, 4])] * 4
    reference.close.assert_called_once()
    assert "grad_accumulation_normalization" not in policy.optim_step.call_args.kwargs


@pytest.mark.parametrize("values", [[None, -1.0], [None, -1.0, None, -1.0], [None, -1.0, float("nan"), -1.0]])
def test_dpo_rejects_invalid_reference_scores_and_releases_sampler(trainer, sdk, values):
    service = sdk.FiretitanServiceClient.return_value
    reference = service.create_sampling_client.return_value
    reference.compute_logprobs.return_value.result.return_value = values
    with pytest.raises(ValueError, match="reference log probability"):
        trainer.train_dpo([{"prompt": "question", "chosen": "yes", "rejected": "no"}])
    service.create_lora_training_client.return_value.optim_step.assert_not_called()
    reference.close.assert_called_once()
    service.delete_training_session.assert_called_once()


def test_rl(trainer, sdk):
    service = sdk.FiretitanServiceClient.return_value
    sampler = service.create_sampling_client.return_value
    sampler.sample.return_value.result.return_value.sequences.append(SimpleNamespace(tokens=[7], logprobs=[-1]))
    with trainer:
        result = trainer.train_rl([{"prompt": "question", "answer": "8"}], lambda row, reply: reply == row["answer"], num_samples=2)
        data, objective = trainer._client.forward_backward.call_args.args
    assert result.total_steps == 2
    assert sampler.close.call_count == 2
    assert objective == "importance_sampling"
    assert data[0].loss_fn_inputs["advantages"].data == [0, 0.5, 0.5]
    assert data[1].loss_fn_inputs["advantages"].data == [0, -0.5]
    assert data[1].loss_fn_inputs["logprobs"].data == [0, -1]


def test_installed_sdk_types(monkeypatch, sample_data):
    sdk = pytest.importorskip("fireworks.training.sdk")
    service = Mock()
    client = service.create_lora_training_client.return_value
    client.forward_backward.return_value.result.return_value.metrics = {"loss:sum": 2.0, "response_tokens": 2}
    client.save_weights_for_sampler.return_value.result.return_value.path = "snapshot"
    monkeypatch.setattr(sdk, "FiretitanServiceClient", Mock(return_value=service))
    with FireworksTrainer(FireworksTrainerConfig(base_model="student", api_key="key"), tokenizer=Tokenizer()) as trainer:
        trainer.train(sample_data)
        assert isinstance(client.optim_step.call_args.args[0], sdk.AdamParams)
        data = client.forward_backward.call_args.args[0]
        assert data[0].model_input.to_ints() == [1, 2, 3]
        assert data[0].loss_fn_inputs["weights"].data == [0.0, 1.0, 1.0]


def test_template_without_generation_blocks(trainer, sample_data):
    tokenizer = Mock()
    tokenizer.get_chat_template.return_value = "simple chat template"
    tokenizer.apply_chat_template.side_effect = [[1, 2, 3, 4], [1, 2]]
    example = trainer.format_example(sample_data[0])
    assert trainer.data_formatter.training_tokens(example, tokenizer) == ([1, 2, 3, 4], [0, 0, 1, 1])
    tokenizer.apply_chat_template.side_effect = [[1, 2, 3, 4], [1, 7]]
    with pytest.raises(ValueError, match="boundaries"):
        trainer.data_formatter.training_tokens(example, tokenizer)


def test_initialization_error_never_becomes_mock(trainer, sdk, sample_data):
    service = sdk.FiretitanServiceClient.return_value
    service.create_lora_training_client.side_effect = RuntimeError("quota")
    with pytest.raises(RuntimeError, match="quota"):
        trainer.train(sample_data)
    assert not trainer.is_mock
    service.delete_training_session.assert_called_once()
    service.close.assert_called_once()


def test_validate_entire_sft_dataset_before_connecting(trainer, sdk, sample_data):
    sample_data[-1] = {"messages": [{"role": "user", "content": "missing answer"}]}
    with pytest.raises(ValueError, match="assistant"):
        trainer.train(sample_data)
    sdk.FiretitanServiceClient.assert_not_called()


def test_sft_discards_validation_inputs_before_connecting(trainer, sdk, sample_data, monkeypatch):
    inputs = []

    def track_input(tokens):
        model_input = ModelInput(tokens)
        inputs.append(ref(model_input))
        return model_input

    def check_validation(**kwargs):
        assert len(inputs) == len(sample_data)
        assert all(item() is None for item in inputs)
        return sdk.FiretitanServiceClient.return_value

    sdk.ModelInput.from_ints = track_input
    sdk.FiretitanServiceClient.side_effect = check_validation
    formatter = Mock(wraps=trainer.format_example)
    monkeypatch.setattr(trainer, "format_example", formatter)
    with trainer:
        trainer.train(iter(sample_data))
    assert formatter.call_count == len(sample_data)
    assert len(inputs) == len(sample_data) * (trainer.config.epochs + 1)


def test_retry_session_cleanup(trainer, sdk, sample_data):
    service = sdk.FiretitanServiceClient.return_value
    service.delete_training_session.side_effect = [RuntimeError("unavailable"), None]
    with pytest.raises(RuntimeError, match="unavailable"), trainer:
        trainer.train(sample_data)
        trainer.sample("hello")
    service.close.assert_not_called()
    with pytest.raises(RuntimeError, match="session open"):
        trainer.sample("after")
    trainer.close()
    trainer.close()
    assert service.delete_training_session.call_count == 2
    service.close.assert_called_once()
    service.create_sampling_client.return_value.close.assert_called_once()


def test_failed_promotion_retains_snapshot_and_identifiers(trainer, sdk, sample_data):
    trainer.config.output_model = "already-used"
    control = sdk.FireworksClient.return_value
    control.list_training_session_checkpoints.return_value = [{"promotable": True, "checkpointName": "run-id-final-abcd", "name": "target"}]
    control.promote_session_checkpoint.side_effect = ValueError("name taken")
    with pytest.raises(RuntimeError, match="snapshot.*ts-1.*run-id") as error:
        trainer.train(sample_data)
    assert isinstance(error.value.__cause__, ValueError)
    assert trainer.output_model == "snapshot"
    sdk.FiretitanServiceClient.return_value.delete_training_session.assert_called_once()


def test_multiturn_reasoning_template_preserves_historical_answers(trainer):
    class ReasoningTokenizer:
        eos_token_id = ord("|")

        def get_chat_template(self):
            return "no generation blocks"

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert len(messages) == 4 and not tokenize and not add_generation_prompt
            return "".join(m["role"] + ":" + ("<think></think>" if i == 3 else "") + m["content"] + "|" for i, m in enumerate(messages))

        def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
            return {"input_ids": list(map(ord, text)), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    example = TrainingExample.from_dict_messages(
        [
            {"role": "user", "content": "same"},
            {"role": "assistant", "content": "same"},
            {"role": "user", "content": "next"},
            {"role": "assistant", "content": "final"},
        ]
    )
    tokens, mask = trainer.data_formatter.training_tokens(example, ReasoningTokenizer())
    assert "".join(chr(t) for t, w in zip(tokens, mask, strict=True) if w) == "same|final|"


@pytest.mark.parametrize("slow", [False, True])
@pytest.mark.parametrize("suffix", [" <|eot_id|>", "\n|", ""])
@pytest.mark.parametrize("ends_with_user", [False, True])
def test_multiturn_masks_template_terminator_without_next_role(trainer, slow, suffix, ends_with_user):
    class ChatTokenizer:
        eos_token = "|"

        def get_chat_template(self):
            return "simple"

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            chat = "".join(m["role"] + ":" + m["content"] + suffix for m in messages)
            if suffix == " <|eot_id|>" and messages[-1]["role"] == "assistant":
                chat += self.eos_token
            return chat

        def __call__(self, text, *, add_special_tokens, return_offsets_mapping=False):
            if slow and return_offsets_mapping:
                raise NotImplementedError("offsets unavailable")
            encoded = {"input_ids": list(map(ord, text))}
            if return_offsets_mapping:
                encoded["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
            return encoded

    turns = [("user", "question"), ("assistant", "first"), ("user", "next"), ("assistant", "last")]
    if ends_with_user:
        turns.append(("user", "more"))
    example = TrainingExample.from_dict_messages([{"role": role, "content": text} for role, text in turns])
    ids, mask = trainer.data_formatter.training_tokens(example, ChatTokenizer())
    expected = "first" + suffix + "last" + suffix
    if suffix == " <|eot_id|>" and not ends_with_user:
        expected += ChatTokenizer.eos_token
    assert "".join(chr(t) for t, w in zip(ids, mask, strict=True) if w) == expected
