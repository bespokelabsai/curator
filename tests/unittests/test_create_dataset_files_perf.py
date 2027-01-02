import datetime
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from bespokelabs.curator.llm.prompt_formatter import PromptFormatter
from bespokelabs.curator.request_processor.config import RequestProcessorConfig
from bespokelabs.curator.request_processor.online.anthropic_online_request_processor import AnthropicOnlineRequestProcessor
from bespokelabs.curator.types.generic_request import GenericRequest
from bespokelabs.curator.types.generic_response import GenericResponse


def _make_processor(working_dir: Path, parse_func=None, require_all_responses: bool = True):
    processor = object.__new__(AnthropicOnlineRequestProcessor)
    processor.working_dir = str(working_dir)
    processor.config = RequestProcessorConfig(model="test-model", require_all_responses=require_all_responses)
    processor._cost_processor = Mock()
    processor._viewer_client = AsyncMock()
    processor.prompt_formatter = PromptFormatter(
        model_name="test-model",
        prompt_func=lambda row: str(row["id"]),
        parse_func=parse_func if parse_func is not None else (lambda row, resp: {"id": row["id"], "summary": resp}),
    )
    return processor


def _write_synthetic_run(
    working_dir: Path,
    num_rows: int,
    pad_size: int = 0,
    failed_indices: set[int] | None = None,
    missing_indices: set[int] | None = None,
    extra_row_fields: dict[int, dict] | None = None,
) -> None:
    failed_indices = failed_indices or set()
    missing_indices = missing_indices or set()
    extra_row_fields = extra_row_fields or {}
    now = datetime.datetime(2027, 1, 2, 12, 0, 0)
    req_path = working_dir / "requests_0.jsonl"
    resp_path = working_dir / "responses_0.jsonl"
    pad_str = "x" * pad_size if pad_size else ""

    with req_path.open("w", encoding="utf-8") as fq, resp_path.open("w", encoding="utf-8") as fr:
        for i in range(num_rows):
            orig_row = {"id": i, "text": f"body {i}"}
            if i in extra_row_fields:
                orig_row.update(extra_row_fields[i])
            req = GenericRequest(
                model="test-model",
                messages=[{"role": "user", "content": f"prompt {i}"}],
                original_row=orig_row,
                original_row_idx=i,
            )
            fq.write(req.model_dump_json() + "\n")
            if i in missing_indices:
                continue
            raw_resp = {"id": f"resp-{i}"}
            if pad_str:
                raw_resp["fingerprint"] = pad_str
            if i in failed_indices:
                resp = GenericResponse(
                    response_message=None,
                    response_errors=["Provider failure"],
                    raw_response=raw_resp,
                    generic_request=req,
                    created_at=now,
                    finished_at=now,
                )
            else:
                resp = GenericResponse(
                    response_message=f"summary {i}",
                    raw_response=raw_resp,
                    generic_request=req,
                    created_at=now,
                    finished_at=now,
                )
            fr.write(resp.model_dump_json() + "\n")


def test_large_streaming_dataset_build_and_zero_failure_fast_path(tmp_path):
    # > 1 MiB response file triggers the multi-threaded pyarrow.json streaming path
    # and multi-batch ArrowWriter.write_table (> 4096 rows).
    _write_synthetic_run(tmp_path, num_rows=5500, pad_size=300)
    processor = _make_processor(tmp_path)

    dataset = processor.create_dataset_files("large-hash")

    assert len(dataset) == 5500
    assert dataset["id"] == list(range(5500))
    assert dataset["summary"] == [f"summary {i}" for i in range(5500)]
    assert (tmp_path / "failed_requests.jsonl").read_text(encoding="utf-8") == ""


def test_large_streaming_malformed_line_after_first_batch_raises_validation_error(tmp_path):
    # Place a malformed line past both the first 4 MiB / batch boundary and > 4096 rows.
    _write_synthetic_run(tmp_path, num_rows=6000, pad_size=1000)
    resp_path = tmp_path / "responses_0.jsonl"
    lines = resp_path.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[5000] = '{"broken":\n'
    resp_path.write_text("".join(lines), encoding="utf-8")

    processor = _make_processor(tmp_path)
    with pytest.raises(ValidationError):
        processor.create_dataset_files("broken-large")
    assert processor.attempt_loading_cached_dataset("broken-large") is None


def test_large_streaming_schema_drift_falls_back_without_duplicate_parse_calls(tmp_path):
    # File exceeds the 4 MiB Arrow JSON streaming block size; row 5800 switches
    # response_message from str to dict, forcing ArrowInvalid mid-stream. The
    # line-by-line fallback must resume cleanly without re-invoking parse_func.
    _write_synthetic_run(tmp_path, num_rows=6000, pad_size=750)
    resp_path = tmp_path / "responses_0.jsonl"
    assert resp_path.stat().st_size > 4 * 1024 * 1024
    lines = resp_path.read_text(encoding="utf-8").splitlines(keepends=True)
    parsed = json.loads(lines[5800])
    parsed["response_message"] = {"structured": "from-dict"}
    lines[5800] = json.dumps(parsed) + "\n"
    resp_path.write_text("".join(lines), encoding="utf-8")

    parse_calls = 0

    def counting_parse(row, resp):
        nonlocal parse_calls
        parse_calls += 1
        if isinstance(resp, dict):
            return {"id": row["id"], "summary": resp["structured"]}
        return {"id": row["id"], "summary": resp}

    processor = _make_processor(tmp_path, parse_func=counting_parse)
    dataset = processor.create_dataset_files("drift-hash")

    assert parse_calls == 6000
    assert len(dataset) == 6000
    assert dataset["summary"][5800] == "from-dict"
    assert dataset["summary"][0] == "summary 0"


def test_structured_dict_response_and_nested_original_row_idx_in_requests(tmp_path):
    now = datetime.datetime(2027, 1, 2, 12, 0, 0)
    req_path = tmp_path / "requests_0.jsonl"
    resp_path = tmp_path / "responses_0.jsonl"

    # Intentionally include a nested "original_row_idx" key inside original_row to verify
    # the failed-request extractor never confuses nested keys with top-level original_row_idx.
    for i in range(6):
        req = GenericRequest(
            model="test-model",
            messages=[{"role": "user", "content": f"q{i}"}],
            original_row={"id": i, "original_row_idx": 99999 if i == 2 else i},
            original_row_idx=i,
        )
        req_path.open("a", encoding="utf-8").write(req.model_dump_json() + "\n")
        if i == 2:
            resp = GenericResponse(
                response_message=None,
                response_errors=["timeout"],
                raw_response={},
                generic_request=req,
                created_at=now,
                finished_at=now,
            )
        else:
            resp = GenericResponse(
                response_message={"label": f"L{i}", "score": i},
                raw_response={"id": f"r{i}"},
                generic_request=req,
                created_at=now,
                finished_at=now,
            )
        resp_path.open("a", encoding="utf-8").write(resp.model_dump_json() + "\n")

    processor = _make_processor(
        tmp_path,
        parse_func=lambda row, resp: {"id": row["id"], "label": resp["label"]},
        require_all_responses=False,
    )
    dataset = processor.create_dataset_files("struct-hash")
    assert [row["id"] for row in dataset] == [0, 1, 3, 4, 5]
    assert [row["label"] for row in dataset] == ["L0", "L1", "L3", "L4", "L5"]

    failed_lines = (tmp_path / "failed_requests.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(failed_lines) == 1
    assert json.loads(failed_lines[0])["original_row_idx"] == 2


def test_subclass_override_process_response_remains_compatible(tmp_path):
    _write_synthetic_run(tmp_path, num_rows=10)
    seen_types = []

    class CustomProcessor(AnthropicOnlineRequestProcessor):
        def _process_response(self, data: GenericResponse):
            seen_types.append(type(data))
            return [{"id": data.generic_request.original_row["id"], "custom": data.response_message}]

    processor = object.__new__(CustomProcessor)
    processor.working_dir = str(tmp_path)
    processor.config = RequestProcessorConfig(model="test-model", require_all_responses=True)
    processor._cost_processor = Mock()
    processor._viewer_client = AsyncMock()
    processor.prompt_formatter = PromptFormatter(
        model_name="test-model",
        prompt_func=lambda row: str(row["id"]),
        parse_func=lambda row, resp: {"id": row["id"], "summary": resp},
    )

    dataset = processor.create_dataset_files("custom-hash")
    assert len(seen_types) == 10
    assert set(seen_types) == {GenericResponse}
    assert dataset["custom"] == [f"summary {i}" for i in range(10)]
