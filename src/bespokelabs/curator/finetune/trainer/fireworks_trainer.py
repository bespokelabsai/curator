"""Serverless LoRA training with the Fireworks Training API."""

import math
import re
import time
from collections.abc import Callable, Iterable
from contextlib import ExitStack, closing
from typing import Any

from bespokelabs.curator.finetune.config import FireworksTrainerConfig
from bespokelabs.curator.finetune.fireworks_data_formatter import FireworksDataFormatter
from bespokelabs.curator.finetune.trainer.base_trainer import BaseTrainer
from bespokelabs.curator.finetune.types import SamplingConfig, TrainingExample, TrainingResult
from bespokelabs.curator.log import logger

_SERVERLESS_URL = "https://api.fireworks.ai/training/v1/serverless"


def _load_sdk():
    try:
        from fireworks.training import sdk
    except ImportError as exc:
        raise ImportError("Install 'fireworks-ai[training-sdk]>=1.2.49,<2' and 'transformers>=4.57.6,<6' on Python 3.11+ for Fireworks training.") from exc
    return sdk


class FireworksTrainer(BaseTrainer):
    """Train a serverless adapter and sample from its snapshot inside a with block."""

    def __init__(self, config: FireworksTrainerConfig, *, tokenizer: Any = None):
        """Use a supplied chat tokenizer or load config.tokenizer_model on first use."""
        self.config = config
        self.data_formatter = FireworksDataFormatter()
        self._tokenizer = tokenizer
        self._service = None
        self._client = None
        self._sampler = None
        self._snapshot = None
        self._output_model = None
        self._is_trained = False
        self._saved_names = set()
        if self.is_mock:
            logger.warning("No FIREWORKS_API_KEY provided. Running in mock mode.")

    @property
    def is_mock(self) -> bool:
        """Only absence of a key enables offline examples. SDK errors propagate."""
        return not self.config.api_key

    @property
    def output_model(self) -> str | None:
        """Return the promoted model ID or the last training run's sampler path."""
        return self._output_model

    def format_example(self, row: dict) -> TrainingExample:
        """Override this hook to adapt custom rows to chat messages."""
        return self.data_formatter.format_example(row)

    def _load_dependencies(self):
        self._sdk = _load_sdk()
        if self._tokenizer is None:
            if not self.config.tokenizer_model:
                raise ValueError("Set tokenizer_model to the Hugging Face ID or local path matching base_model, or pass tokenizer= to FireworksTrainer.")
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.config.tokenizer_model, trust_remote_code=False)

    def _connect(self):
        self._service = self._sdk.FiretitanServiceClient(api_key=self.config.api_key, base_url=_SERVERLESS_URL)
        self._client = self._service.create_lora_training_client(
            base_model=self.config.qualified_base_model,
            rank=self.config.lora_rank,
            training_tier=self.config.training_tier,
            user_metadata={"display_name": self.config.display_name},
        )

    def _check_length(self, length: int):
        if self.config.max_context_length and length > self.config.max_context_length:
            raise ValueError(f"Sequence of {length} tokens exceeds max_context_length={self.config.max_context_length}")

    def _datum(self, example: TrainingExample):
        tokens, mask = self.data_formatter.training_tokens(example, self._tokenizer)
        self._check_length(len(tokens))
        return self._sdk.Datum(
            model_input=self._sdk.ModelInput.from_ints(tokens[:-1]),
            loss_fn_inputs={"target_tokens": tokens[1:], "weights": mask[1:]},
        )

    def train(self, dataset: Iterable[dict]) -> TrainingResult:
        """Run supervised fine-tuning on chat rows with assistant-only loss."""
        return self._run(dataset, "sft", self._sft_step)

    def _sft_step(self, examples, step):
        data = [self._datum(example) for example in examples]
        metrics = self._client.forward_backward(data, "cross_entropy").result().metrics
        return metrics["loss:sum"] / metrics["response_tokens"], data

    def _reference_logprobs(self, sampler, data):
        # Samplers score full sequences. Restore the last target and drop the
        # unscored first position to align with the policy's shifted targets.
        pending = []
        for datum in data:
            tokens = datum.model_input.to_ints() + [datum.loss_fn_inputs["target_tokens"].data[-1]]
            pending.append(sampler.compute_logprobs(self._sdk.ModelInput.from_ints(tokens)))
        scores = []
        for future, datum in zip(pending, data, strict=True):
            values = future.result()[1:]
            if len(values) != len(datum.loss_fn_inputs["target_tokens"].data) or any(v is None or not math.isfinite(v) for v in values):
                raise ValueError("Expected a finite reference log probability for each target token")
            scores.append(values)
        return scores

    def train_dpo(self, dataset: Iterable[dict], *, beta: float = 0.1) -> TrainingResult:
        """Optimize preferences from rows with prompt, chosen and rejected strings."""
        if not math.isfinite(beta) or beta <= 0:
            raise ValueError("beta must be positive and finite")
        reference = None

        def dpo_step(batch, step):
            nonlocal reference
            if reference is None:
                # Serverless rejects rank-zero reference clients. Freeze the
                # initial policy once and reuse it across batches and epochs.
                path = self._save_snapshot("dpo-reference")
                reference = self._service.create_sampling_client(model_path=path, tokenizer=self._tokenizer)
                stack.callback(reference.close)
            data = [
                self._datum(TrainingExample.from_dict_messages([{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row[key]}]))
                for row in batch
                for key in ("chosen", "rejected")
            ]
            base = self._reference_logprobs(reference, data)
            policy = self._client.forward(data, "cross_entropy").result().loss_fn_outputs
            ratios = [
                sum((p - r) * w for p, r, w in zip(current["logprobs"].data, frozen, datum.loss_fn_inputs["weights"].data, strict=True))
                for current, frozen, datum in zip(policy, base, data, strict=True)
            ]
            losses, weighted = [], []
            for i in range(0, len(data), 2):
                margin = beta * (ratios[i] - ratios[i + 1])
                loss = max(-margin, 0) + math.log1p(math.exp(-abs(margin)))
                losses.append(loss)
                # The derivative of -log sigmoid(margin) gives opposite signed
                # cross-entropy weights for the two responses at this policy.
                scale = -beta * math.expm1(-loss) / len(batch)
                for datum, coefficient in ((data[i], scale), (data[i + 1], -scale)):
                    inputs = datum.loss_fn_inputs
                    weighted.append(
                        self._sdk.Datum(
                            model_input=datum.model_input,
                            loss_fn_inputs={"target_tokens": inputs["target_tokens"], "weights": [coefficient * w for w in inputs["weights"].data]},
                        )
                    )
            self._client.forward_backward(weighted, "cross_entropy").result()
            return sum(losses) / len(losses), data

        with ExitStack() as stack:
            return self._run(dataset, "dpo", dpo_step)

    def train_rl(self, dataset: Iterable[dict], reward_fn: Callable[[dict, str], float], *, num_samples: int = 4, max_tokens: int = 512) -> TrainingResult:
        """Sample responses per prompt and train with group-centered rewards."""
        if num_samples < 2 or max_tokens < 1:
            raise ValueError("RL requires at least two samples and a positive max_tokens")

        def rl_step(batch, step):
            data = []
            path = self._save_snapshot(f"rl-{step}")
            with closing(self._service.create_sampling_client(model_path=path, tokenizer=self._tokenizer)) as sampler:
                for row in batch:
                    prefix = self.data_formatter.prompt_tokens([{"role": "user", "content": row["prompt"]}], self._tokenizer)
                    self._check_length(len(prefix) + max_tokens)
                    sequences = (
                        sampler.sample(
                            prompt=self._sdk.ModelInput.from_ints(prefix),
                            num_samples=num_samples,
                            sampling_params=self._sdk.SamplingParams(max_tokens=max_tokens, temperature=1.0),
                        )
                        .result()
                        .sequences
                    )
                    if len(sequences) != num_samples:
                        raise ValueError("Incomplete group of sampled responses")
                    rewards = [float(reward_fn(row, self._tokenizer.decode(seq.tokens, skip_special_tokens=True))) for seq in sequences]
                    if not all(map(math.isfinite, rewards)):
                        raise ValueError("Rewards must be finite")
                    baseline = sum(rewards) / len(rewards)
                    padding = [0.0] * (len(prefix) - 1)
                    for seq, reward in zip(sequences, rewards, strict=True):
                        if not seq.tokens or seq.logprobs is None or len(seq.logprobs) != len(seq.tokens):
                            raise ValueError("RL requires a log probability for every generated token")
                        tokens = prefix + seq.tokens
                        data.append(
                            self._sdk.Datum(
                                model_input=self._sdk.ModelInput.from_ints(tokens[:-1]),
                                loss_fn_inputs={
                                    "target_tokens": tokens[1:],
                                    "logprobs": padding + seq.logprobs,
                                    "advantages": padding + [reward - baseline] * len(seq.tokens),
                                },
                            )
                        )
            metrics = self._client.forward_backward(data, "importance_sampling").result().metrics
            return metrics["loss:sum"] / len(data), data

        return self._run(dataset, "rl", rl_step)

    def _run(self, dataset, objective, train_step):
        self.close()
        self._is_trained = False
        self._snapshot = self._output_model = None
        self._saved_names.clear()
        start = time.monotonic()
        if objective == "sft":
            # Keep the formatted text so custom formatters run only once.
            rows = [self.format_example(row) for row in dataset]
        else:
            rows = dataset if isinstance(dataset, list) else list(dataset)
        if not rows:
            raise ValueError("Training dataset cannot be empty")
        metadata = {"provider": "fireworks", "mock": self.is_mock, "base_model": self.config.qualified_base_model, "objective": objective}
        losses = []
        tokens = 0
        if self.is_mock:
            if objective != "sft":
                raise ValueError("Set FIREWORKS_API_KEY for DPO and RL training")
            self._output_model = f"mock://fireworks/{self.config.display_name}"
        else:
            try:
                self._load_dependencies()
                if objective == "sft":
                    # Validate before allocating a slot, discarding token arrays
                    # until the corresponding batch is ready for training.
                    for example in rows:
                        self._datum(example)
                self._connect()
                metadata.update(session_id=self._service.training_session_id, run_id=self._client.run_id)
                adam = self._sdk.AdamParams(learning_rate=self.config.learning_rate or 1e-4)
                size = self.config.batch_size or 4
                for _ in range(self.config.epochs):
                    for offset in range(0, len(rows), size):
                        loss, data = train_step(rows[offset : offset + size], len(losses))
                        if not math.isfinite(loss):
                            raise ValueError("Non-finite training loss")
                        if objective in ("sft", "rl"):
                            self._client.optim_step(adam, grad_accumulation_normalization="num_loss_tokens").result()
                        else:
                            self._client.optim_step(adam).result()
                        losses.append(float(loss))
                        tokens += sum(len(d.loss_fn_inputs["target_tokens"].data) for d in data)
                        del data
                self._snapshot = self._save_snapshot("final")
                metadata["snapshot"] = self._snapshot
                self._output_model = self._snapshot
                if self.config.output_model:
                    try:
                        self._output_model = self._promote()
                    except Exception as exc:
                        raise RuntimeError(
                            f"Promotion to {self.config.output_model!r} failed. Recover snapshot {self._snapshot!r} "
                            f"from session {metadata['session_id']!r}, run {metadata['run_id']!r}."
                        ) from exc
            except BaseException:
                try:
                    self.close()
                except Exception:
                    logger.exception("Failed to release the Fireworks session after a training error")
                raise
        self._is_trained = True
        return TrainingResult(
            final_loss=losses[-1] if losses else 0.0,
            total_steps=len(losses),
            total_epochs=self.config.epochs,
            total_time=time.monotonic() - start,
            tokens_processed=tokens,
            samples_processed=len(rows) * self.config.epochs,
            loss_history=losses,
            weights_name=self._output_model,
            metadata=metadata,
        )

    def _promote(self) -> str:
        with closing(self._sdk.FireworksClient(api_key=self.config.api_key)) as client:
            checkpoints = client.list_training_session_checkpoints(self._service.training_session_name)
            prefix = f"{self._client.run_id}-final-"
            matches = [c for c in checkpoints if c["promotable"] and c["checkpointName"].startswith(prefix)]
            if len(matches) != 1:
                raise RuntimeError(f"Could not uniquely identify final sampler checkpoint for {self._client.run_id}")
            model = client.promote_session_checkpoint(
                name=matches[0]["name"], output_model_id=self.config.output_model, base_model=self.config.qualified_base_model
            )
            return model["name"]

    def _save_snapshot(self, name: str) -> str:
        if not re.fullmatch("[a-z0-9-]{1,17}", name) or name in self._saved_names:
            raise ValueError("Use a unique 1-17 character snapshot name containing lowercase letters, digits and hyphens")
        path = self._client.save_weights_for_sampler(name).result().path
        self._saved_names.add(name)
        return path

    def save_weights(self, name: str) -> str:
        """Save an additional sampler snapshot in the active training session."""
        if self.is_mock and self._is_trained:
            return self._output_model
        if not self._is_trained or self._client is None:
            raise RuntimeError("Call train() before saving weights and keep the session open")
        return self._save_snapshot(name)

    def get_sampling_client(self):
        """Bind a sampler to the final snapshot without provisioning a deployment."""
        if self.is_mock:
            return None
        if not self._is_trained or self._client is None:
            raise RuntimeError("Call train() before sampling and keep the session open")
        if self._sampler is None:
            self._sampler = self._service.create_sampling_client(model_path=self._snapshot, tokenizer=self._tokenizer)
        return self._sampler

    def sample(self, prompt: str, sampling_config: SamplingConfig | None = None, system_prompt: str | None = None) -> str:
        """Generate a chat reply from the trained adapter."""
        if self.is_mock:
            return f"[Mock response for: {prompt[:100]}...]"
        sampler = self.get_sampling_client()
        params = sampling_config or SamplingConfig()
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        messages.append({"role": "user", "content": prompt})
        tokens = self.data_formatter.prompt_tokens(messages, self._tokenizer)
        self._check_length(len(tokens) + params.max_tokens)
        result = sampler.sample(
            prompt=self._sdk.ModelInput.from_ints(tokens),
            num_samples=1,
            sampling_params=self._sdk.SamplingParams(
                max_tokens=params.max_tokens, temperature=params.temperature, top_p=params.top_p, top_k=params.top_k, stop=params.stop_sequences or None
            ),
        ).result()
        return self._tokenizer.decode(result.sequences[0].tokens, skip_special_tokens=True)

    def close(self) -> None:
        """Close samplers and release the serverless training slot."""
        self._client = None
        try:
            if self._sampler is not None:
                self._sampler.close()
                self._sampler = None
        finally:
            if self._service is not None:
                # Keep the live service until deletion succeeds so close() can retry.
                self._service.delete_training_session()
                service, self._service = self._service, None
                service.close()

    def __enter__(self):
        """Keep the training session open until context exit."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Release resources even if training or sampling failed."""
        if exc_type is None:
            self.close()
        else:
            try:
                self.close()
            except Exception:
                logger.exception("Failed to release the Fireworks session during exception handling")

    def __repr__(self):
        """Describe the current training run."""
        return f"FireworksTrainer(base_model={self.config.qualified_base_model}, lora_rank={self.config.lora_rank}, trained={self._is_trained})"
