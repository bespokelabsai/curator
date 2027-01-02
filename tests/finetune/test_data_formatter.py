"""Tests for data formatter."""

import pytest

from bespokelabs.curator.finetune.data_formatter import DataFormatter
from bespokelabs.curator.finetune.types import ChatMessage, TrainingExample


class TestDataFormatter:
    """Tests for DataFormatter."""

    @pytest.fixture
    def formatter(self):
        """Create a test data formatter."""
        return DataFormatter(max_seq_length=1024)

    def test_format_chat_messages(self, formatter):
        """Test formatting chat messages from dicts."""
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        result = formatter.format_chat_messages(messages)
        assert len(result) == 2
        assert all(isinstance(m, ChatMessage) for m in result)
        assert result[0].role == "user"
        assert result[1].content == "Hi there!"

    def test_format_example_with_messages_key(self, formatter):
        """Test formatting example with 'messages' key."""
        row = {
            "messages": [
                {"role": "user", "content": "What is Python?"},
                {"role": "assistant", "content": "A programming language."},
            ]
        }
        example = formatter.format_example(row)
        assert isinstance(example, TrainingExample)
        assert len(example.messages) == 2

    def test_format_example_with_chat_message_objects(self, formatter):
        """Test formatting example with ChatMessage objects."""
        row = {
            "messages": [
                ChatMessage(role="user", content="Hello"),
                ChatMessage(role="assistant", content="Hi!"),
            ]
        }
        example = formatter.format_example(row)
        assert isinstance(example, TrainingExample)
        assert len(example.messages) == 2

    def test_format_example_missing_messages_key(self, formatter):
        """Test formatting example without 'messages' key raises error."""
        row = {"question": "What is Python?", "answer": "A language."}
        with pytest.raises(ValueError, match="Cannot format row"):
            formatter.format_example(row)

    def test_to_tinker_datum_structure(self, formatter):
        """Test Tinker Datum structure."""
        example = TrainingExample.from_dict_messages(
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ]
        )
        datum = formatter.to_tinker_datum(example)

        assert "model_input" in datum
        assert "loss_fn_inputs" in datum
        assert "metadata" in datum
        assert "target_tokens" in datum["loss_fn_inputs"]
        assert "weights" in datum["loss_fn_inputs"]
        assert "original_text" in datum["metadata"]
        assert "num_messages" in datum["metadata"]
        assert datum["metadata"]["num_messages"] == 2

    def test_to_tinker_datum_with_system_message(self, formatter):
        """Test Tinker Datum with system message."""
        example = TrainingExample.from_dict_messages(
            [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
            ]
        )
        datum = formatter.to_tinker_datum(example)

        assert datum["metadata"]["num_messages"] == 3
        assert "<|system|>" in datum["metadata"]["original_text"]

    def test_format_batch(self, formatter):
        """Test formatting a batch of examples."""
        examples = [
            TrainingExample.from_dict_messages(
                [
                    {"role": "user", "content": "Q1"},
                    {"role": "assistant", "content": "A1"},
                ]
            ),
            TrainingExample.from_dict_messages(
                [
                    {"role": "user", "content": "Q2"},
                    {"role": "assistant", "content": "A2"},
                ]
            ),
        ]
        batch = formatter.format_batch(examples)

        assert len(batch) == 2
        assert all("model_input" in d for d in batch)
        assert all("loss_fn_inputs" in d for d in batch)

    def test_max_seq_length(self):
        """Test max sequence length is respected."""
        short_formatter = DataFormatter(max_seq_length=50)
        long_content = "x" * 1000

        example = TrainingExample.from_dict_messages(
            [
                {"role": "user", "content": long_content},
                {"role": "assistant", "content": "Response"},
            ]
        )
        datum = short_formatter.to_tinker_datum(example)

        # Mock tokenization uses char count / 4, capped at max_seq_length
        assert len(datum["model_input"]) <= 50


class _CountingChatTokenizer:
    """Deterministic character-level tokenizer with ChatML-style template and call counters."""

    def __init__(self, *, is_fast: bool = False, transform_content=None, merge_pair=None, supports_truncation: bool = True):
        self.is_fast = is_fast
        self._transform_content = transform_content
        self._merge_pair = merge_pair
        self._supports_truncation = supports_truncation
        self.template_calls = 0
        self.encode_calls = 0
        self.encoded_chars = 0
        self.call_calls = 0

    def reset_counters(self):
        self.template_calls = 0
        self.encode_calls = 0
        self.encoded_chars = 0
        self.call_calls = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        self.template_calls += 1
        parts = []
        for msg in messages:
            content = self._transform_content(msg["content"]) if self._transform_content else msg["content"]
            parts.append(f"<|im_start|>{msg['role']}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def _raw_encode(self, text):
        if self._merge_pair and self._merge_pair in text:
            # Simulate a cross-boundary token merge reducing length by 1 per occurrence.
            return [ord(c) for c in text.replace(self._merge_pair, "\x00")]
        return [ord(c) for c in text]

    def encode(self, text, add_special_tokens=True, max_length=None, truncation=False):
        self.encode_calls += 1
        self.encoded_chars += len(text)
        ids = self._raw_encode(text)
        if truncation and max_length is not None:
            return ids[:max_length]
        return ids

    def __call__(self, text, max_length=None, truncation=False, return_offsets_mapping=False):
        self.call_calls += 1
        self.encoded_chars += len(text)
        ids = self._raw_encode(text)
        offsets = [(i, i + 1) for i in range(len(text))]
        if truncation and max_length is not None:
            ids = ids[:max_length]
            offsets = offsets[:max_length]
        return {"input_ids": ids, "offset_mapping": offsets}


class TestDataFormatterLinearWeights:
    """Tests for linear-time O(L) assistant loss weight computation and fallbacks."""

    def _build_multiturn_example(self, turns: int) -> TrainingExample:
        messages = [{"role": "system", "content": "Be concise."}]
        for t in range(turns):
            messages.append({"role": "user", "content": f"Question {t}"})
            messages.append({"role": "assistant", "content": f"Answer {t}!"})
        return TrainingExample.from_dict_messages(messages)

    @pytest.mark.parametrize("turns,max_len", [(1, 2048), (6, 2048), (12, 160)])
    def test_linear_segmented_path_matches_exact_and_avoids_quadratic_calls(self, turns, max_len):
        tok = _CountingChatTokenizer()
        fmt = DataFormatter(max_seq_length=max_len, train_on_assistant_only=True)
        example = self._build_multiturn_example(turns)

        # Warm template delimiter probe once, then measure a single datum call.
        fmt._get_template_spec(tok)
        tok.reset_counters()

        datum = fmt.to_tinker_datum(example, tokenizer=tok)

        message_dicts = [{"role": m.role, "content": m.content} for m in example.messages]
        chat_text = tok.apply_chat_template(message_dicts, tokenize=False, add_generation_prompt=False)
        full_tokens = tok.encode(chat_text, max_length=max_len, truncation=True)
        expected_weights = fmt._compute_weights_exact(message_dicts, len(full_tokens), tok)

        assert datum["model_input"] == full_tokens[:-1]
        assert datum["loss_fn_inputs"]["target_tokens"] == full_tokens[1:]
        assert datum["loss_fn_inputs"]["weights"] == expected_weights[1:]

        # Reset and verify strictly O(L) call count and character volume.
        tok.reset_counters()
        fmt.to_tinker_datum(example, tokenizer=tok)
        assert tok.template_calls == 1
        assert tok.encoded_chars <= 2 * len(chat_text)

    def test_fast_offset_mapping_path_uses_single_encode_pass(self):
        tok = _CountingChatTokenizer(is_fast=True)
        fmt = DataFormatter(max_seq_length=2048, train_on_assistant_only=True)
        example = self._build_multiturn_example(8)

        fmt._get_template_spec(tok)
        tok.reset_counters()

        datum = fmt.to_tinker_datum(example, tokenizer=tok)

        assert tok.template_calls == 1
        assert tok.call_calls == 1
        assert tok.encode_calls == 0

        message_dicts = [{"role": m.role, "content": m.content} for m in example.messages]
        chat_text = tok.apply_chat_template(message_dicts, tokenize=False, add_generation_prompt=False)
        full_tokens = tok.encode(chat_text, max_length=2048, truncation=True)
        expected_weights = fmt._compute_weights_exact(message_dicts, len(full_tokens), tok)
        assert datum["loss_fn_inputs"]["weights"] == expected_weights[1:]

    def test_truncation_early_exit_skips_post_cutoff_segments(self):
        tok = _CountingChatTokenizer()
        fmt = DataFormatter(max_seq_length=160, train_on_assistant_only=True)
        example = self._build_multiturn_example(20)

        fmt._get_template_spec(tok)
        tok.reset_counters()

        datum = fmt.to_tinker_datum(example, tokenizer=tok)
        assert len(datum["model_input"]) == 159
        assert tok.template_calls == 1
        # Second pass encodes only up to max_seq_length (160 chars + at most one trailing segment),
        # rather than re-tokenizing all 20 turns quadratically.
        full_chat_len = len(tok.apply_chat_template([{"role": m.role, "content": m.content} for m in example.messages]))
        assert tok.encoded_chars - full_chat_len < full_chat_len // 4

    def test_non_additive_template_falls_back_to_exact_boundaries(self):
        tok = _CountingChatTokenizer(transform_content=lambda s: s.upper())
        fmt = DataFormatter(max_seq_length=2048)
        example = self._build_multiturn_example(4)

        datum = fmt.to_tinker_datum(example, tokenizer=tok)

        message_dicts = [{"role": m.role, "content": m.content} for m in example.messages]
        chat_text = tok.apply_chat_template(message_dicts, tokenize=False, add_generation_prompt=False)
        full_tokens = tok.encode(chat_text, max_length=2048, truncation=True)
        expected_weights = fmt._compute_weights_exact(message_dicts, len(full_tokens), tok)
        assert datum["loss_fn_inputs"]["weights"] == expected_weights[1:]

    def test_cross_boundary_merge_falls_back_to_exact_boundaries(self):
        tok = _CountingChatTokenizer(merge_pair="\nAnswer")
        fmt = DataFormatter(max_seq_length=2048)
        example = self._build_multiturn_example(5)

        datum = fmt.to_tinker_datum(example, tokenizer=tok)

        message_dicts = [{"role": m.role, "content": m.content} for m in example.messages]
        chat_text = tok.apply_chat_template(message_dicts, tokenize=False, add_generation_prompt=False)
        full_tokens = tok.encode(chat_text, max_length=2048, truncation=True)
        expected_weights = fmt._compute_weights_exact(message_dicts, len(full_tokens), tok)
        assert datum["loss_fn_inputs"]["weights"] == expected_weights[1:]

    def test_encode_without_truncation_kwargs_and_direct_compute_weights(self):
        class _MinimalEncodeTokenizer(_CountingChatTokenizer):
            def encode(self, text, add_special_tokens=True, max_length=None, truncation=False):
                if not add_special_tokens and (max_length is not None or truncation):
                    raise TypeError("segment encode does not accept truncation kwargs")
                self.encode_calls += 1
                self.encoded_chars += len(text)
                ids = [ord(c) for c in text]
                return ids[:max_length] if (truncation and max_length is not None) else ids

        tok = _MinimalEncodeTokenizer()
        fmt = DataFormatter(max_seq_length=2048)
        example = self._build_multiturn_example(4)
        datum = fmt.to_tinker_datum(example, tokenizer=tok)

        message_dicts = [{"role": m.role, "content": m.content} for m in example.messages]
        chat_text = tok.apply_chat_template(message_dicts, tokenize=False, add_generation_prompt=False)
        full_tokens = tok.encode(chat_text)
        expected_weights = fmt._compute_weights_exact(message_dicts, len(full_tokens), tok)
        assert datum["loss_fn_inputs"]["weights"] == expected_weights[1:]

        direct = fmt._compute_weights(example.messages, full_tokens, tok)
        assert direct == expected_weights

    def test_train_on_assistant_only_false_and_empty_assistant_content(self):
        tok = _CountingChatTokenizer()
        fmt_all = DataFormatter(max_seq_length=2048, train_on_assistant_only=False)
        example = self._build_multiturn_example(2)
        datum_all = fmt_all.to_tinker_datum(example, tokenizer=tok)
        assert datum_all["loss_fn_inputs"]["weights"] == [1.0] * len(datum_all["model_input"])

        fmt_asst = DataFormatter(max_seq_length=2048, train_on_assistant_only=True)
        edge_example = TrainingExample.from_dict_messages(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": "Again"},
                {"role": "assistant", "content": "Ok"},
            ]
        )
        datum_edge = fmt_asst.to_tinker_datum(edge_example, tokenizer=tok)
        md = [{"role": m.role, "content": m.content} for m in edge_example.messages]
        ct = tok.apply_chat_template(md, tokenize=False, add_generation_prompt=False)
        full_tokens = tok.encode(ct, max_length=2048, truncation=True)
        assert datum_edge["loss_fn_inputs"]["weights"] == fmt_asst._compute_weights_exact(md, len(full_tokens), tok)[1:]
