import asyncio
import datetime
import json

from datasets import Dataset
from PIL import Image

from bespokelabs.curator.request_processor import base_request_processor as brp_module
from bespokelabs.curator.request_processor.base_request_processor import BaseRequestProcessor
from bespokelabs.curator.request_processor.config import RequestProcessorConfig
from bespokelabs.curator.types.generic_request import GenericRequest
from bespokelabs.curator.types.generic_response import GenericResponse


class _DummyPromptFormatter:
    model_name = "test-model"
    response_format = None
    parse_func = None
    generation_params = {}

    def create_generic_request(self, row, idx, generation_params_per_row=False):
        return GenericRequest(
            model="test-model",
            messages=[{"role": "user", "content": f"Prompt {idx}: {row['text']}"}],
            original_row=row,
            original_row_idx=idx,
            generation_params={"temperature": 0.5},
        )


class _DummyProcessor(BaseRequestProcessor):
    @property
    def backend(self) -> str:
        return "openai"

    def validate_config(self):
        pass

    def requests_to_responses(self, generic_request_files):
        pass


def _make_processor() -> _DummyProcessor:
    proc = _DummyProcessor(RequestProcessorConfig(model="test-model"))
    proc.prompt_formatter = _DummyPromptFormatter()
    return proc


def _make_response_line(
    row_idx: int,
    *,
    response_message="answer",
    parsed_count: int = 1,
    response_errors=None,
) -> str:
    now = datetime.datetime.now()
    req = GenericRequest(
        model="test-model",
        messages=[{"role": "user", "content": f"Prompt {row_idx}"}],
        original_row={"id": row_idx, "text": "sample"},
        original_row_idx=row_idx,
    )
    resp = GenericResponse(
        response_message=response_message,
        parsed_response_message=[{"out": i} for i in range(parsed_count)] if parsed_count is not None else None,
        response_errors=response_errors,
        raw_response={"id": f"resp-{row_idx}"},
        generic_request=req,
        created_at=now,
        finished_at=now,
    )
    return resp.model_dump_json()


def test_count_file_lines_edge_cases(tmp_path):
    cases = [
        (b"", 0),
        (b"single-no-newline", 1),
        (b"single-with-newline\n", 1),
        (b"a\nb\n", 2),
        (b"a\nb", 2),
        (b"a\r\nb\r\n", 2),
        (b"\n\n\n", 3),
        (b"line0\nline1\nline2\nline3\nline4", 5),
    ]
    for idx, (content, expected) in enumerate(cases):
        path = tmp_path / f"case_{idx}.jsonl"
        path.write_bytes(content)
        assert BaseRequestProcessor._count_file_lines(str(path), chunk_size=7) == expected


def test_verify_existing_request_files_counts_without_trailing_newline(tmp_path):
    proc = _make_processor()
    proc.working_dir = str(tmp_path)
    (tmp_path / "requests_0.jsonl").write_text('{"a": 1}\n{"a": 2}', encoding="utf-8")
    (tmp_path / "metadata_0.json").write_text(json.dumps({"num_jobs": 2}), encoding="utf-8")

    ds = Dataset.from_list([{"text": "a"}, {"text": "b"}])
    assert proc._verify_existing_request_files(ds) == []


def test_acreate_request_file_multi_chunk_and_non_json_fallback(tmp_path):
    class _CustomValue:
        def __str__(self) -> str:
            return "custom-rendered"

    class _NonJsonPromptFormatter(_DummyPromptFormatter):
        def create_generic_request(self, row, idx, generation_params_per_row=False):
            orig = dict(row)
            if idx == 1:
                orig["custom"] = _CustomValue()
            elif idx == 2:
                orig["image"] = Image.new("RGB", (2, 2), color=(10, 20, 30))
            return GenericRequest(
                model="test-model",
                messages=[{"role": "user", "content": f"Prompt {idx}: {row['text']}" * 10}],
                original_row=orig,
                original_row_idx=idx,
                generation_params={"temperature": 0.5},
            )

    proc = _make_processor()
    proc.prompt_formatter = _NonJsonPromptFormatter()
    req_file = str(tmp_path / "requests_0.jsonl")
    meta_file = str(tmp_path / "metadata_0.json")

    ds = Dataset.from_list([{"text": f"row-{i}"} for i in range(10)])

    asyncio.run(proc.acreate_request_file(ds, req_file, meta_file))

    with open(req_file, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f]
    assert len(lines) == 10

    for idx, line in enumerate(lines):
        parsed = GenericRequest.model_validate_json(line)
        assert parsed.original_row_idx == idx

    assert GenericRequest.model_validate_json(lines[1]).original_row["custom"] == "custom-rendered"
    third = json.loads(lines[2])
    assert isinstance(third["original_row"]["image"], str)
    assert json.loads(open(meta_file, encoding="utf-8").read()) == {"num_jobs": 10}


def test_acreate_request_file_empty_dataset(tmp_path):
    proc = _make_processor()
    req_file = str(tmp_path / "requests_0.jsonl")
    meta_file = str(tmp_path / "metadata_0.json")
    ds = Dataset.from_dict({"text": []})

    asyncio.run(proc.acreate_request_file(ds, req_file, meta_file))

    assert open(req_file, "rb").read() == b""
    assert json.loads(open(meta_file, encoding="utf-8").read()) == {"num_jobs": 0}


def test_validate_existing_response_file_clean_skips_rewrite(tmp_path, monkeypatch):
    proc = _make_processor()
    resp_file = tmp_path / "responses_0.jsonl"
    lines = [_make_response_line(i, parsed_count=2 if i == 1 else 1) for i in range(4)]
    resp_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    original_stat = resp_file.stat()

    def _fail_replace(src, dst):
        raise AssertionError("os.replace should not be called when all lines are valid")

    monkeypatch.setattr(brp_module.os, "replace", _fail_replace)

    completed_ids, completed_parsed = proc.validate_existing_response_file(str(resp_file))
    assert completed_ids == {0, 1, 2, 3}
    assert completed_parsed == 5
    assert not (tmp_path / "responses_0.jsonl.temp").exists()
    after_stat = resp_file.stat()
    assert after_stat.st_ino == original_stat.st_ino
    assert after_stat.st_mtime_ns == original_stat.st_mtime_ns


def test_validate_existing_response_file_filters_prefix_middle_and_suffix_errors(tmp_path):
    proc = _make_processor()
    resp_file = tmp_path / "responses_0.jsonl"

    valid_0 = _make_response_line(0, parsed_count=1)
    valid_2 = _make_response_line(2, parsed_count=3)
    valid_5 = _make_response_line(5, parsed_count=0)
    valid_7 = _make_response_line(7, parsed_count=1)

    bad_bool_id = json.loads(_make_response_line(8))
    bad_bool_id["generic_request"]["original_row_idx"] = True

    raw_lines = [
        valid_0.encode("utf-8") + b"\n",
        _make_response_line(1, response_errors=["API Error 500"]).encode("utf-8") + b"\n",
        valid_2.encode("utf-8") + b"\n",
        _make_response_line(3, response_message=None).encode("utf-8") + b"\n",
        b'{"broken": \n',
        valid_5.encode("utf-8") + b"\n",
        b"\n",
        valid_7.encode("utf-8") + b"\n",
        b"\xff\xfeinvalid-utf8\n",
        json.dumps(bad_bool_id).encode("utf-8") + b"\n",
        json.dumps({"response_message": "missing-fields"}).encode("utf-8") + b"\n",
    ]
    resp_file.write_bytes(b"".join(raw_lines))

    completed_ids, completed_parsed = proc.validate_existing_response_file(str(resp_file))
    assert completed_ids == {0, 2, 5, 7}
    assert completed_parsed == 5
    assert not (tmp_path / "responses_0.jsonl.temp").exists()

    kept_lines = resp_file.read_text(encoding="utf-8").splitlines()
    assert kept_lines == [valid_0, valid_2, valid_5, valid_7]


def test_validate_existing_response_file_respects_subclass_override(tmp_path):
    calls = []

    class _CustomValidatorProcessor(_DummyProcessor):
        def _get_validated_response(self, line: str):
            calls.append(line)
            return super()._get_validated_response(line)

    proc = _CustomValidatorProcessor(RequestProcessorConfig(model="test-model"))
    proc.prompt_formatter = _DummyPromptFormatter()
    resp_file = tmp_path / "responses_0.jsonl"
    resp_file.write_text(_make_response_line(0) + "\n", encoding="utf-8")

    completed_ids, completed_parsed = proc.validate_existing_response_file(str(resp_file))
    assert completed_ids == {0}
    assert completed_parsed == 1
    assert len(calls) == 1
