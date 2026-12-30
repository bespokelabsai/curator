"""Serverless Fireworks SFT. Set FIREWORKS_API_KEY for real training or omit it for an offline example."""

from bespokelabs.curator import FireworksTrainer, FireworksTrainerConfig


def get_training_data() -> list[dict]:
    """Create sample chat training data with a distinctive, learnable style.

    Each assistant answer ends with a fixed catchphrase. After fine-tuning, the
    model should reproduce that catchphrase on unseen questions.
    """
    catchphrase = " Arrr, that's the bespoke truth, matey!"
    facts = [
        ("What is the capital of France?", "The capital of France is Paris."),
        ("What is 2 + 2?", "2 + 2 equals 4."),
        ("Who wrote Romeo and Juliet?", "Romeo and Juliet was written by William Shakespeare."),
        ("What color is a clear daytime sky?", "A clear daytime sky is blue."),
        ("Name a popular programming language.", "Python is a popular programming language."),
        ("What is the largest planet in our solar system?", "Jupiter is the largest planet."),
        ("How many continents are there?", "There are seven continents on Earth."),
        ("What gas do plants absorb from the air?", "Plants absorb carbon dioxide."),
        ("What is the boiling point of water in Celsius?", "Water boils at 100 degrees Celsius at sea level."),
        ("Who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa."),
    ]
    return [
        {
            "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer + catchphrase},
            ]
        }
        for question, answer in facts
    ]


def main():
    """Train and sample from a serverless LoRA snapshot."""
    config = FireworksTrainerConfig(
        base_model="qwen3p6-35b-a3b",
        tokenizer_model="Qwen/Qwen3.6-35B-A3B",
        epochs=1,
        batch_size=4,
        lora_rank=8,
    )
    with FireworksTrainer(config) as trainer:
        result = trainer.train(get_training_data())
        print(f"Snapshot: {result.weights_name}")
        print(f"Steps: {result.total_steps}, samples: {result.samples_processed}")
        print(trainer.sample("What is the capital of Japan?"))


if __name__ == "__main__":
    main()
