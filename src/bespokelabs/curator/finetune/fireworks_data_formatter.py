"""Chat formatting for Fireworks serverless training and local JSONL export."""

import json
import re
from typing import Any, Dict, List

from bespokelabs.curator.finetune.data_formatter import DataFormatter
from bespokelabs.curator.finetune.types import TrainingExample


class FireworksDataFormatter(DataFormatter):
    """Render a chat with the model's tokenizer and supervise assistant tokens."""

    @staticmethod
    def prompt_tokens(messages: list[dict], tokenizer: Any) -> list[int]:
        """Render the generation prefix with the same template used for training."""
        return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)

    def training_tokens(self, example: TrainingExample, tokenizer: Any) -> tuple[list[int], list[float]]:
        """Return unshifted IDs and a loss mask, rejecting ambiguous boundaries."""
        messages = self.example_to_dict(example)["messages"]
        if not any(m["role"] == "assistant" and m["content"].strip() for m in messages):
            raise ValueError("Training examples need a nonempty assistant response")
        template = tokenizer.get_chat_template()
        if re.search(r"{%-?\s*generation\b", template):
            encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=True, return_assistant_tokens_mask=True)
            tokens, weights = encoded["input_ids"], encoded["assistant_masks"]
        elif any(message["role"] == "assistant" for message in messages[:-1]):
            tokens, weights = self._multi_turn_tokens(messages, tokenizer)
        else:
            tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=False)
            prefix = self.prompt_tokens(messages[:-1], tokenizer)
            if tokens[: len(prefix)] != prefix:
                raise ValueError("Chat template does not provide reliable assistant boundaries. Use a template with generation blocks.")
            weights = [0] * len(prefix) + [1] * (len(tokens) - len(prefix))
        if len(tokens) != len(weights) or not any(weights[1:]):
            raise ValueError("Tokenizer produced an invalid or empty assistant mask")
        return tokens, weights

    @classmethod
    def _multi_turn_tokens(cls, messages, tokenizer):
        # Reasoning templates may render an assistant differently once a later
        # user turn exists. Locate the content in the complete conversation.
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        try:
            encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        except NotImplementedError:
            # Python tokenizers do not provide character offsets.
            encoded = tokenizer(rendered, add_special_tokens=False)
        offsets = encoded.get("offset_mapping")
        tokens = encoded["input_ids"]
        weights = [0] * len(tokens)
        for start, end in cls._assistant_spans(messages, rendered, tokenizer):
            if offsets is None:
                # Only trust prefix lengths when both token boundaries survive
                # tokenization of the complete conversation.
                first = tokenizer(rendered[:start], add_special_tokens=False)["input_ids"]
                through = tokenizer(rendered[:end], add_special_tokens=False)["input_ids"]
                if tokens[: len(first)] != first or tokens[: len(through)] != through or len(first) >= len(through):
                    raise ValueError("Cannot identify assistant token boundaries with this tokenizer")
                weights[len(first) : len(through)] = [1] * (len(through) - len(first))
            else:
                for i, (left, right) in enumerate(offsets):
                    if left < end and right > start:
                        weights[i] = 1
        return tokens, weights

    @staticmethod
    def _assistant_spans(messages, rendered, tokenizer):
        marker = "__curator_assistant_content__"
        while marker in rendered:
            marker += "_"
        # Read the assistant terminator from the template itself. It can differ
        # from EOS, and a following user header must never become a target.
        eos = getattr(tokenizer, "eos_token", None)
        terminator = None
        for index in reversed(range(len(messages))):
            message = messages[index]
            if message["role"] != "assistant" or not message["content"].strip():
                continue
            probe = messages.copy()
            probe[index] = {**message, "content": marker}
            marked = tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=False)
            before, separator, after = marked.partition(marker)
            start, end = len(before), len(rendered) - len(after)
            if not separator or not rendered.startswith(before) or not rendered.endswith(after) or start >= end:
                raise ValueError("Cannot identify assistant boundaries in the full conversation")
            if terminator is None:
                last_turn = marked
                if index != len(messages) - 1:
                    last_turn = tokenizer.apply_chat_template(probe[: index + 1], tokenize=False, add_generation_prompt=False)
                terminator = last_turn.partition(marker)[2].strip()
                # Some templates append an extra EOS only at the end of the chat.
                if eos:
                    terminator = terminator.removesuffix(eos).rstrip()
            for suffix in (terminator, eos):
                tail = rendered[end:]
                if suffix and tail.lstrip().startswith(suffix):
                    end += len(tail) - len(tail.lstrip()) + len(suffix)
            yield start, end

    def example_to_dict(self, example: TrainingExample) -> Dict[str, Any]:
        """Convert a TrainingExample into a Fireworks chat-format dict.

        Args:
            example: The training example to convert.

        Returns:
            A dict ``{"messages": [{"role": ..., "content": ...}, ...]}``.
        """
        return {"messages": [{"role": msg.role, "content": msg.content} for msg in example.messages]}

    def to_jsonl_lines(self, examples: List[TrainingExample]) -> List[str]:
        """Serialize a list of examples to Fireworks chat JSONL lines.

        Args:
            examples: The training examples to serialize.

        Returns:
            A list of JSON strings, one per training example.
        """
        return [json.dumps(self.example_to_dict(example), ensure_ascii=False) for example in examples]

    def write_jsonl(self, examples: List[TrainingExample], path: str) -> str:
        """Write examples to a JSONL file in Fireworks chat format.

        Args:
            examples: The training examples to write.
            path: Destination ``.jsonl`` file path.

        Returns:
            The path that was written.
        """
        lines = self.to_jsonl_lines(examples)
        with open(path, "w", encoding="utf-8") as f:
            for line in lines:
                f.write(line + "\n")
        return path
