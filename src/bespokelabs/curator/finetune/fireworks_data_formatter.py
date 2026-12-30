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
        else:
            tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=False)
            weights = [0] * len(tokens)
            for index, message in enumerate(messages):
                if message["role"] != "assistant":
                    continue
                prefix = self.prompt_tokens(messages[:index], tokenizer)
                turn = tokenizer.apply_chat_template(messages[: index + 1], tokenize=True, add_generation_prompt=False, return_dict=False)
                if turn[: len(prefix)] != prefix or tokens[: len(turn)] != turn:
                    raise ValueError("Chat template does not provide reliable assistant boundaries. Use a template with generation blocks.")
                weights[len(prefix) : len(turn)] = [1] * (len(turn) - len(prefix))
        if len(tokens) != len(weights) or not any(weights[1:]):
            raise ValueError("Tokenizer produced an invalid or empty assistant mask")
        return tokens, weights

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
