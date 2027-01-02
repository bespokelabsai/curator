"""Data formatter for converting datasets to Tinker Datum format."""

from typing import Any, Dict, List, Optional, Tuple

from bespokelabs.curator.finetune.types import ChatMessage, TrainingExample

try:
    import tinker

    TINKER_AVAILABLE = True
except ImportError:
    TINKER_AVAILABLE = False

_PROBE_1 = "\x00__CURATOR_PROBE_1__\x00"
_PROBE_2 = "\x00__CURATOR_PROBE_2__\x00"
_PROBE_3 = "\x00__CURATOR_PROBE_3__\x00"
_PROBE_4 = "\x00__CURATOR_PROBE_4__\x00"
_UNSET_TEMPLATE = object()
_NO_TEMPLATE_ATTR = object()


class DataFormatter:
    """Converts curator datasets to Tinker Datum format."""

    def __init__(self, max_seq_length: int = 2048, train_on_assistant_only: bool = True):
        """Initialize the data formatter.

        Args:
            max_seq_length: Maximum sequence length for training
            train_on_assistant_only: If True, only compute loss on assistant responses
        """
        self.max_seq_length = max_seq_length
        self.train_on_assistant_only = train_on_assistant_only
        self._cached_template_key: Any = _UNSET_TEMPLATE
        self._cached_template_spec: Optional[Tuple[Dict[str, Tuple[str, str]], str]] = None
        self._cached_encode_supports_truncation: Optional[bool] = None

    def format_chat_messages(self, messages: List[Dict[str, str]]) -> List[ChatMessage]:
        """Convert raw message dicts to ChatMessage objects.

        Args:
            messages: List of message dictionaries with 'role' and 'content' keys

        Returns:
            List of ChatMessage objects
        """
        return [ChatMessage(**msg) for msg in messages]

    def format_example(self, row: Dict[str, Any]) -> TrainingExample:
        """Format a single dataset row into a TrainingExample.

        This is the default implementation that expects a 'messages' key.
        Override this method for custom data formats.

        Args:
            row: A dictionary containing the training data

        Returns:
            TrainingExample with formatted messages
        """
        if "messages" in row:
            messages = row["messages"]
            if isinstance(messages, list) and len(messages) > 0:
                if isinstance(messages[0], dict):
                    return TrainingExample.from_dict_messages(messages)
                elif isinstance(messages[0], ChatMessage):
                    return TrainingExample(messages=messages)
        raise ValueError(f"Cannot format row: expected 'messages' key with list of chat messages, got {row.keys()}")

    def _get_template_spec(self, tokenizer: Any) -> Optional[Tuple[Dict[str, Tuple[str, str]], str]]:
        """Detect per-role (prefix, suffix) delimiters and trailing suffix for additive chat templates.

        Returns None when the tokenizer's chat template is not strictly additive per message,
        signaling callers to fall back to exact per-turn boundary tokenization.
        """
        template_key = getattr(tokenizer, "chat_template", _NO_TEMPLATE_ATTR)
        if template_key == self._cached_template_key:
            return self._cached_template_spec

        spec: Optional[Tuple[Dict[str, Tuple[str, str]], str]] = None
        try:
            s_u = tokenizer.apply_chat_template([{"role": "user", "content": _PROBE_1}], tokenize=False, add_generation_prompt=False)
            s_gen = tokenizer.apply_chat_template([{"role": "user", "content": _PROBE_1}], tokenize=False, add_generation_prompt=True)
            s_ua = tokenizer.apply_chat_template(
                [{"role": "user", "content": _PROBE_1}, {"role": "assistant", "content": _PROBE_2}],
                tokenize=False,
                add_generation_prompt=False,
            )
            s_uau = tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": _PROBE_1},
                    {"role": "assistant", "content": _PROBE_3},
                    {"role": "user", "content": _PROBE_4},
                ],
                tokenize=False,
                add_generation_prompt=False,
            )
            s_b = tokenizer.apply_chat_template(
                [{"role": "user", "content": _PROBE_1}, {"role": "assistant", "content": _PROBE_3}],
                tokenize=False,
                add_generation_prompt=False,
            )

            if s_ua.startswith(s_gen) and s_uau.startswith(s_gen) and _PROBE_2 in s_ua and _PROBE_3 in s_uau and _PROBE_4 in s_uau:
                p2 = s_ua.index(_PROBE_2)
                p3 = s_uau.index(_PROBE_3)
                p4 = s_uau.index(_PROBE_4)
                if p2 == len(s_gen) and p3 == len(s_gen):
                    u_idx = s_u.index(_PROBE_1)
                    user_prefix = s_u[:u_idx]
                    user_suffix_u = s_u[u_idx + len(_PROBE_1) :]

                    # Determine assistant_suffix between end of assistant content and next user message prefix.
                    asst_content_end = p3 + len(_PROBE_3)
                    if user_prefix and s_uau.endswith(user_prefix + _PROBE_4 + user_suffix_u):
                        asst_suffix = s_uau[asst_content_end : len(s_uau) - len(user_prefix + _PROBE_4 + user_suffix_u)]
                    else:
                        # Derive from common prefix of s_uau[asst_content_end:] and user_prefix.
                        next_user_start = p4 - len(user_prefix)
                        if next_user_start >= asst_content_end and s_uau[next_user_start:p4] == user_prefix:
                            asst_suffix = s_uau[asst_content_end:next_user_start]
                        else:
                            asst_suffix = None  # type: ignore[assignment]

                    if asst_suffix is not None and s_uau.endswith(user_suffix_u):
                        # Trailing suffix after the final assistant message in s_b.
                        b_asst_end = s_b.index(_PROBE_3) + len(_PROBE_3)
                        if s_b.startswith(s_uau[:asst_content_end]):
                            trailing_suffix = s_b[b_asst_end:]
                            role_delims: Dict[str, Tuple[str, str]] = {
                                "user": (user_prefix, user_suffix_u),
                                "assistant": (s_gen[len(s_u) :], asst_suffix),
                            }

                            # Probe optional system role delimiters.
                            s_su = tokenizer.apply_chat_template(
                                [{"role": "system", "content": _PROBE_1}, {"role": "user", "content": _PROBE_4}],
                                tokenize=False,
                                add_generation_prompt=False,
                            )
                            user_block = user_prefix + _PROBE_4 + user_suffix_u
                            if _PROBE_1 in s_su and s_su.endswith(user_block):
                                sys_start = s_su.index(_PROBE_1)
                                sys_end = sys_start + len(_PROBE_1)
                                su_start = len(s_su) - len(user_block)
                                role_delims["system"] = (s_su[:sys_start], s_su[sys_end:su_start])

                            spec = (role_delims, trailing_suffix)
        except Exception:
            spec = None

        self._cached_template_key = template_key
        self._cached_template_spec = spec
        return spec

    @staticmethod
    def _extract_assistant_char_spans(
        chat_text: str,
        message_dicts: List[Dict[str, str]],
        role_delims: Dict[str, Tuple[str, str]],
        trailing_suffix: str,
    ) -> Optional[List[Tuple[int, int]]]:
        """Locate exact (start, end) character spans of assistant messages in O(L) time.

        Verifies every character from 0 to len(chat_text) against the probed delimiters;
        returns None on any mismatch so callers fall back to exact per-turn boundary detection.
        """
        spans: List[Tuple[int, int]] = []
        pos = 0
        last_idx = len(message_dicts) - 1
        for idx, msg in enumerate(message_dicts):
            delims = role_delims.get(msg["role"])
            if delims is None:
                return None
            r_prefix, r_suffix = delims
            if r_prefix and not chat_text.startswith(r_prefix, pos):
                return None
            pos += len(r_prefix)

            content = msg["content"]
            content_start = pos
            if content:
                if not chat_text.startswith(content, pos):
                    return None
                pos += len(content)

            expected_suffix = trailing_suffix if idx == last_idx else r_suffix
            if expected_suffix and not chat_text.startswith(expected_suffix, pos):
                return None
            pos += len(expected_suffix)

            if msg["role"] == "assistant":
                spans.append((content_start, pos))

        if pos != len(chat_text):
            return None
        return spans

    def _encode_segment(self, tokenizer: Any, text: str, max_tokens: int) -> int:
        """Encode a non-overlapping text segment up to max_tokens without re-encoding prefixes."""
        if self._cached_encode_supports_truncation is False:
            return min(len(tokenizer.encode(text, add_special_tokens=False)), max_tokens)
        try:
            return len(tokenizer.encode(text, add_special_tokens=False, max_length=max_tokens, truncation=True))
        except TypeError:
            self._cached_encode_supports_truncation = False
            return min(len(tokenizer.encode(text, add_special_tokens=False)), max_tokens)

    @staticmethod
    def _weights_from_char_spans_and_offsets(
        n_tokens: int,
        offsets: List[Tuple[int, int]],
        spans: List[Tuple[int, int]],
    ) -> List[float]:
        """Map assistant character spans onto token offset mappings in a single O(L) pass."""
        weights = [0.0] * n_tokens
        span_idx = 0
        num_spans = len(spans)
        run_start = -1

        for tok_idx, (tok_start, tok_end) in enumerate(offsets):
            if tok_end <= tok_start:
                if run_start != -1:
                    weights[run_start:tok_idx] = [1.0] * (tok_idx - run_start)
                    run_start = -1
                continue

            while span_idx < num_spans and spans[span_idx][1] <= tok_start:
                if run_start != -1:
                    weights[run_start:tok_idx] = [1.0] * (tok_idx - run_start)
                    run_start = -1
                span_idx += 1

            if span_idx < num_spans:
                c_start, c_end = spans[span_idx]
                if tok_start >= c_start and tok_end <= c_end:
                    if run_start == -1:
                        run_start = tok_idx
                elif run_start != -1:
                    weights[run_start:tok_idx] = [1.0] * (tok_idx - run_start)
                    run_start = -1

        if run_start != -1:
            weights[run_start:n_tokens] = [1.0] * (n_tokens - run_start)
        return weights

    def _compute_weights_from_segments(
        self,
        chat_text: str,
        spans: List[Tuple[int, int]],
        n_tokens: int,
        tokenizer: Any,
    ) -> Optional[List[float]]:
        """Compute weights by encoding each non-overlapping text segment at most once (O(L))."""
        weights = [0.0] * n_tokens
        segments: List[Tuple[str, bool]] = []
        char_cursor = 0
        for c_start, c_end in spans:
            if c_start > char_cursor:
                segments.append((chat_text[char_cursor:c_start], False))
            if c_end > c_start:
                segments.append((chat_text[c_start:c_end], True))
            char_cursor = c_end
        if char_cursor < len(chat_text):
            segments.append((chat_text[char_cursor:], False))

        token_cursor = 0
        hit_limit = n_tokens >= self.max_seq_length
        for seg_text, is_assistant in segments:
            if token_cursor >= n_tokens:
                break
            # Only cap segment encoding by remaining budget when the full sequence actually
            # hit max_seq_length; otherwise encode the full segment so token_cursor != n_tokens
            # reliably detects cross-segment token merges.
            budget = (n_tokens - token_cursor) if hit_limit else self.max_seq_length
            seg_len = self._encode_segment(tokenizer, seg_text, budget)
            seg_end = min(token_cursor + seg_len, n_tokens)
            if seg_end > token_cursor:
                if is_assistant:
                    weights[token_cursor:seg_end] = [1.0] * (seg_end - token_cursor)
                token_cursor += seg_len

        # When the conversation was not truncated by max_seq_length, verify no cross-segment
        # token merges occurred (whether they shortened or lengthened the tokenized sequence).
        if not hit_limit and token_cursor != n_tokens:
            return None
        return weights

    def _compute_weights_exact(
        self,
        message_dicts: List[Dict[str, str]],
        n_tokens: int,
        tokenizer: Any,
    ) -> List[float]:
        """Exact per-turn boundary fallback when template decomposition or segment alignment does not apply."""
        weights = [0.0] * n_tokens
        cumulative_messages: List[Dict[str, str]] = []

        for idx, msg in enumerate(message_dicts):
            cumulative_messages.append(msg)

            if msg["role"] == "assistant":
                pre_assistant = message_dicts[:idx]
                if pre_assistant:
                    pre_text = tokenizer.apply_chat_template(pre_assistant, tokenize=False, add_generation_prompt=True)
                    start_idx = len(tokenizer.encode(pre_text, add_special_tokens=False))
                else:
                    start_idx = 0

                if start_idx >= n_tokens:
                    break

                curr_text = tokenizer.apply_chat_template(cumulative_messages, tokenize=False, add_generation_prompt=False)
                end_idx = len(tokenizer.encode(curr_text, add_special_tokens=False))
                end_idx = min(end_idx, n_tokens)
                if end_idx > start_idx:
                    weights[start_idx:end_idx] = [1.0] * (end_idx - start_idx)

        return weights

    def _compute_weights_from_text(
        self,
        message_dicts: List[Dict[str, str]],
        chat_text: str,
        n_tokens: int,
        tokenizer: Any,
        offsets: Optional[List[Tuple[int, int]]] = None,
    ) -> List[float]:
        """Compute assistant loss weights in O(L) time from an already-rendered chat string."""
        try:
            spec = self._get_template_spec(tokenizer)
            if spec is not None:
                role_delims, trailing_suffix = spec
                spans = self._extract_assistant_char_spans(chat_text, message_dicts, role_delims, trailing_suffix)
                if spans is not None:
                    if offsets is not None:
                        return self._weights_from_char_spans_and_offsets(n_tokens, offsets, spans)
                    weights = self._compute_weights_from_segments(chat_text, spans, n_tokens, tokenizer)
                    if weights is not None:
                        return weights

            return self._compute_weights_exact(message_dicts, n_tokens, tokenizer)
        except Exception:
            # If boundary detection fails, fall back to training on all tokens
            return [1.0] * n_tokens

    def _compute_weights(self, messages: List[ChatMessage], tokens: List[int], tokenizer: Any) -> List[float]:
        """Compute loss weights for tokens based on which ones are assistant responses.

        Args:
            messages: List of chat messages
            tokens: Tokenized input
            tokenizer: Tokenizer to use for finding boundaries

        Returns:
            List of weights (1.0 for assistant tokens, 0.0 for others)
        """
        if not self.train_on_assistant_only:
            return [1.0] * len(tokens)

        message_dicts = [{"role": msg.role, "content": msg.content} for msg in messages]
        chat_text = tokenizer.apply_chat_template(message_dicts, tokenize=False, add_generation_prompt=False)
        return self._compute_weights_from_text(message_dicts, chat_text, len(tokens), tokenizer)

    def to_tinker_datum(self, example: TrainingExample, tokenizer: Optional[Any] = None) -> Any:
        """Convert a TrainingExample to Tinker Datum format.

        Args:
            example: The training example to convert
            tokenizer: Tokenizer for creating model_input (required for real training)

        Returns:
            Tinker Datum object or dictionary in Tinker Datum format
        """
        message_dicts = [{"role": msg.role, "content": msg.content} for msg in example.messages]

        if tokenizer is not None:
            # Use the tokenizer's chat template
            chat_text = tokenizer.apply_chat_template(message_dicts, tokenize=False, add_generation_prompt=False)
            offsets: Optional[List[Tuple[int, int]]] = None
            if self.train_on_assistant_only and getattr(tokenizer, "is_fast", False):
                try:
                    encoded = tokenizer(
                        chat_text,
                        max_length=self.max_seq_length,
                        truncation=True,
                        return_offsets_mapping=True,
                    )
                    tokens = encoded["input_ids"]
                    offsets = encoded["offset_mapping"]
                except Exception:
                    tokens = tokenizer.encode(chat_text, max_length=self.max_seq_length, truncation=True)
            else:
                tokens = tokenizer.encode(chat_text, max_length=self.max_seq_length, truncation=True)

            if self.train_on_assistant_only:
                weights = self._compute_weights_from_text(message_dicts, chat_text, len(tokens), tokenizer, offsets=offsets)
            else:
                weights = [1.0] * len(tokens)
        else:
            chat_text = "".join(f"<|{msg.role}|>\n{msg.content}\n" for msg in example.messages)
            mock_token_count = min(len(chat_text) // 4, self.max_seq_length)
            tokens = list(range(mock_token_count))
            weights = [1.0] * len(tokens)

        # Causal-LM shift: input=tokens[:-1], target=tokens[1:], weights aligned to targets
        input_tokens = tokens[:-1]
        target_tokens = tokens[1:]
        shifted_weights = weights[1:]

        if TINKER_AVAILABLE and tokenizer is not None:
            model_input = tinker.ModelInput(chunks=[tinker.EncodedTextChunk(tokens=input_tokens)])
            datum = tinker.Datum(
                model_input=model_input,
                loss_fn_inputs={
                    "target_tokens": target_tokens,
                    "weights": shifted_weights,
                },
            )
            return datum

        return {
            "model_input": input_tokens,
            "loss_fn_inputs": {
                "target_tokens": target_tokens,
                "weights": shifted_weights,
            },
            "metadata": {
                "original_text": chat_text if tokenizer is None else "",
                "num_messages": len(example.messages),
            },
        }

    def format_batch(self, examples: List[TrainingExample], tokenizer: Optional[Any] = None) -> List[Any]:
        """Format a batch of examples into Tinker Datum format.

        Args:
            examples: List of TrainingExample objects
            tokenizer: Tokenizer for creating model_input

        Returns:
            List of Tinker Datum objects or dictionaries
        """
        return [self.to_tinker_datum(example, tokenizer) for example in examples]
