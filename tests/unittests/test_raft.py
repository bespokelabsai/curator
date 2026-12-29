import random

import datasets
import pytest

from bespokelabs.curator.blocks.raft import _ContextFormatter, _RaftAnswer

SEEDS = range(200)


def _answer_generator(contents, distractors, p=0.8):
    # Bypass curator.LLM.__init__ so no model, backend or cache is set up.
    gen = _RaftAnswer.__new__(_RaftAnswer)
    gen.chunks = datasets.Dataset.from_list([{"chunk_id": i, "content": c} for i, c in enumerate(contents)])
    gen.distractors = distractors
    gen.p = p
    gen.sampler = random.sample
    gen.formatter = _ContextFormatter()
    return gen


@pytest.mark.parametrize("distractors", [0, 1, 2, 3, 5])
def test_oracle_index_points_at_oracle(distractors):
    contents = [f"doc-{i}" for i in range(8)]
    gen = _answer_generator(contents, distractors, p=1.0)
    for seed in SEEDS:
        random.seed(seed)
        doc_set = gen._get_document_set(2, contents[2])
        assert doc_set.oracle_present
        assert len(doc_set.documents) == distractors + 1
        assert doc_set.documents[doc_set.oracle_index] == contents[2], f"seed={seed}"


@pytest.mark.parametrize("distractors", [1, 3])
def test_oracle_index_with_duplicate_distractor_text(distractors):
    # Every distractor has the oracle's text, so only the shuffled position of the oracle itself is right.
    contents = ["same"] * 6
    gen = _answer_generator(contents, distractors, p=1.0)
    for seed in SEEDS:
        random.seed(seed)
        random.random()  # the draw that decides whether the oracle is included
        documents = [contents[0]] + [contents[i] for i in random.sample(range(1, 6), distractors)]
        positions = list(range(len(documents)))
        random.shuffle(positions)
        expected = positions.index(0)

        random.seed(seed)
        doc_set = gen._get_document_set(0, contents[0])
        assert doc_set.oracle_index == expected, f"seed={seed}"


def test_parse_oracle_index_selects_oracle_from_context():
    contents = [f"doc-{i}" for i in range(6)]
    gen = _answer_generator(contents, distractors=3, p=1.0)
    for seed in SEEDS:
        random.seed(seed)
        row = gen.parse({"chunk_id": 4, "question": "q?"}, "answer")
        assert row["oracle_present"] is True
        assert row["context"]["sentences"][0][row["oracle_index"]] == row["oracle_document"] == contents[4], f"seed={seed}"


@pytest.mark.parametrize("distractors", [0, 1, 3])
def test_oracle_absent_keeps_sentinel(distractors):
    contents = [f"doc-{i}" for i in range(6)]
    gen = _answer_generator(contents, distractors, p=0.0)
    for seed in range(20):
        random.seed(seed)
        doc_set = gen._get_document_set(1, contents[1])
        assert doc_set.oracle_present is False
        assert doc_set.oracle_index == -1
        assert contents[1] not in doc_set.documents

        random.seed(seed)
        row = gen.parse({"chunk_id": 1, "question": "q?"}, "answer")
        assert row["oracle_present"] is False
        assert row["oracle_index"] == -1
