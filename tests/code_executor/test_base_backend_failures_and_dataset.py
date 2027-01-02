import os
from unittest.mock import Mock

import pytest

from bespokelabs.curator.code_executor.code_execution_backend.base_backend import BaseCodeExecutionBackend
from bespokelabs.curator.code_executor.code_formatter import CodeFormatter
from bespokelabs.curator.code_executor.tracker import CodeExecutionStatusTracker
from bespokelabs.curator.code_executor.types import CodeAPIRequest, CodeExecutionOutput, CodeExecutionRequest, CodeExecutionRequestParams, CodeExecutionResponse


class _StubCodeBackend(BaseCodeExecutionBackend):
    def __init__(self, config, handler):
        super().__init__(config)
        self._handler = handler
        self.total_requests = 0
        self.code_formatter = None

    @property
    def backend(self) -> str:
        return "stub"

    async def execute_request(self, request):
        return await self._handler(request)


def _make_code_response(tmp_path, row_idx: int = 0) -> CodeExecutionResponse:
    exec_req = CodeExecutionRequest(
        original_row_idx=row_idx,
        code=f"print({row_idx})",
        code_input="",
        original_row={"id": row_idx},
        execution_directory=str(tmp_path),
    )
    return CodeExecutionResponse(
        code_api_request=CodeAPIRequest(
            task_id=row_idx,
            execution_request=exec_req,
            attempts_left=0,
            code_formatter=None,
        ),
        exec_output=CodeExecutionOutput(message="success", stdout=f"{row_idx}\n"),
    )


def _make_config(max_retries: int = 1):
    cfg = Mock()
    cfg.max_retries = max_retries
    cfg.max_requests_per_minute = 10
    cfg.seconds_to_pause_on_rate_limit = 1
    cfg.require_all_responses = False
    return cfg


@pytest.mark.asyncio
async def test_process_requests_from_file_tracks_started_in_progress_and_failed_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("BESPOKE_CURATOR_TRACKER_DISABLED", "1")
    recorded_trackers = []
    orig_stop = CodeExecutionStatusTracker.stop_tracker

    def capture_stop(self):
        recorded_trackers.append((self.num_tasks_started, self.num_tasks_in_progress, self.num_tasks_succeeded, self.num_tasks_failed))
        return orig_stop(self)

    monkeypatch.setattr(CodeExecutionStatusTracker, "stop_tracker", capture_stop)

    async def always_fail(request):
        raise RuntimeError("sandbox crashed")

    backend = _StubCodeBackend(_make_config(max_retries=1), always_fail)
    backend.total_requests = 2
    req_file = tmp_path / "requests_0.jsonl"
    resp_file = tmp_path / "responses_0.jsonl"
    requests = [
        CodeExecutionRequest(
            original_row_idx=i,
            code=f"print({i})",
            code_input="",
            original_row={"id": i},
            execution_directory=str(tmp_path),
        )
        for i in range(2)
    ]
    req_file.write_text("\n".join(r.model_dump_json() for r in requests) + "\n")

    await backend.process_requests_from_file(str(req_file), str(resp_file))

    assert recorded_trackers == [(2, 0, 0, 2)]
    lines = [CodeExecutionResponse.model_validate_json(line) for line in resp_file.read_text().splitlines()]
    assert len(lines) == 2
    assert all(line.exec_output.error for line in lines)


@pytest.mark.asyncio
async def test_requests_to_responses_preserves_parent_directory_with_requests_prefix(tmp_path):
    async def succeed(request):
        return CodeExecutionOutput(message="success", stdout="ok", stderr="")

    backend = _StubCodeBackend(_make_config(max_retries=0), succeed)
    backend.total_requests = 1
    nested_dir = tmp_path / "custom_requests_dir"
    nested_dir.mkdir()
    req_file = nested_dir / "requests_0.jsonl"
    req_file.write_text(
        CodeExecutionRequest(
            original_row_idx=0,
            code="print(1)",
            code_input="",
            original_row={"id": 0},
            execution_directory=str(nested_dir),
        ).model_dump_json()
        + "\n"
    )

    backend.requests_to_responses([str(req_file)])

    expected_resp = nested_dir / "responses_0.jsonl"
    assert expected_resp.exists()


def test_create_dataset_files_removes_dataset_on_invalid_code_output(tmp_path):
    backend = _StubCodeBackend(_make_config(max_retries=0), None)
    backend.working_dir = str(tmp_path)
    backend.code_formatter = CodeFormatter(
        code=lambda r: r["code"],
        code_input=lambda r: "",
        code_output=lambda r, o: "not-a-dict",
        execution_params=CodeExecutionRequestParams(),
    )

    req_file = tmp_path / "requests_0.jsonl"
    resp_file = tmp_path / "responses_0.jsonl"
    req_file.write_text(
        CodeExecutionRequest(
            original_row_idx=0,
            code="print(0)",
            code_input="",
            original_row={"id": 0},
            execution_directory=str(tmp_path),
        ).model_dump_json()
        + "\n"
    )
    resp_file.write_text(_make_code_response(tmp_path, 0).model_dump_json() + "\n")

    with pytest.raises(ValueError, match="invalid row"):
        backend.create_dataset_files("bad_output_hash")

    assert not os.path.exists(os.path.join(tmp_path, "bad_output_hash.arrow"))


def test_create_dataset_files_allows_empty_filtered_output(tmp_path):
    backend = _StubCodeBackend(_make_config(max_retries=0), None)
    backend.working_dir = str(tmp_path)
    backend.code_formatter = CodeFormatter(
        code=lambda r: r["code"],
        code_input=lambda r: "",
        code_output=lambda r, o: [],
        execution_params=CodeExecutionRequestParams(),
    )

    req_file = tmp_path / "requests_0.jsonl"
    resp_file = tmp_path / "responses_0.jsonl"
    req_file.write_text(
        CodeExecutionRequest(
            original_row_idx=0,
            code="print(0)",
            code_input="",
            original_row={"id": 0},
            execution_directory=str(tmp_path),
        ).model_dump_json()
        + "\n"
    )
    resp_file.write_text(_make_code_response(tmp_path, 0).model_dump_json() + "\n")

    ds = backend.create_dataset_files("filtered_empty_hash")

    assert len(ds) == 0
    assert os.path.exists(os.path.join(tmp_path, "filtered_empty_hash.arrow"))


def test_create_dataset_files_does_not_publish_when_interrupted_mid_build(tmp_path, monkeypatch):
    backend = _StubCodeBackend(_make_config(max_retries=0), None)
    backend.working_dir = str(tmp_path)
    backend.code_formatter = CodeFormatter(
        code=lambda r: r["code"],
        code_input=lambda r: "",
        code_output=lambda r, o: {"out": o.stdout},
        execution_params=CodeExecutionRequestParams(),
    )

    req_file = tmp_path / "requests_0.jsonl"
    resp_file = tmp_path / "responses_0.jsonl"
    req_file.write_text(
        CodeExecutionRequest(
            original_row_idx=0,
            code="print(0)",
            code_input="",
            original_row={"id": 0},
            execution_directory=str(tmp_path),
        ).model_dump_json()
        + "\n"
    )
    resp_file.write_text(_make_code_response(tmp_path, 0).model_dump_json() + "\n")

    def boom(self):
        raise RuntimeError("interrupted before finalize")

    from datasets.arrow_writer import ArrowWriter

    monkeypatch.setattr(ArrowWriter, "finalize", boom)

    with pytest.raises(RuntimeError, match="interrupted before finalize"):
        backend.create_dataset_files("interrupted_hash")

    assert not os.path.exists(os.path.join(tmp_path, "interrupted_hash.arrow"))
