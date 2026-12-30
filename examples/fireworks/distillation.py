"""Generate chat rows with a teacher and train a smaller student on Fireworks.

Set FIREWORKS_API_KEY before running. Both inference and training may incur charges.
"""

from bespokelabs import curator


class Teacher(curator.LLM):
    """Turn each teacher completion into a supervised chat example."""

    def prompt(self, row):
        """Request a concise answer appropriate for the student."""
        return f"Explain {row['topic']} to a beginner in one sentence."

    def parse(self, row, response):
        """Preserve the exact prompt paired with its teacher answer."""
        return {"messages": [{"role": "user", "content": self.prompt(row)}, {"role": "assistant", "content": response}]}


def main():
    """Generate a small dataset, train, and try a new prompt."""
    teacher = Teacher(model_name="glm-5p3-flash", backend="fireworks")
    topics = ["a rainbow", "a solar eclipse", "a lunar eclipse", "a thunderstorm"]
    examples = teacher([{"topic": topic} for topic in topics]).dataset
    config = curator.FireworksTrainerConfig(base_model="qwen3p6-35b-a3b", tokenizer_model="Qwen/Qwen3.6-35B-A3B")
    with curator.FireworksTrainer(config) as student:
        result = student.train(examples)
        print(f"Student snapshot: {result.weights_name}")
        print(student.sample(teacher.prompt({"topic": "a snowflake"})))


if __name__ == "__main__":
    main()
