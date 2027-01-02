import asyncio
import datetime
from unittest.mock import AsyncMock, MagicMock

import litellm
import openai
import pytest
from httpx import Response as HttpxResponse
from openai.types.file_object import FileObject

from bespokelabs.curator.llm.prompt_formatter import PromptFormatter
from bespokelabs.curator.request_processor.batch.openai_batch_request_processor import OpenAIBatchRequestProcessor
from bespokelabs.curator.request_processor.config import BatchRequestProcessorConfig
from bespokelabs.curator.status_tracker.batch_status_tracker import BatchStatusTracker
from bespokelabs.curator.types.generic_batch import GenericBatch, GenericBatchRequestCounts
from bespokelabs.curator.types.generic_request import GenericRequest


class _FakeFileContent:
    def __init__(self, text: str):
        self.text = text


def _make_openai_processor(tmp_path, monkeypatch, **config_kwargs) -> OpenAIBatchRequestProcessor:
    cfg = BatchRequestProcessorConfig(model="custom-batch-model", api_key="test-api-key", **config_kwargs)
    processor = OpenAIBatchRequestProcessor(cfg)
    processor.semaphore = asyncio.Semaphore(10)
    processor._batch_objects_file_lock = asyncio.Lock()
    processor.batch_objects_file = str(tmp_path / "batch_objects.jsonl")
    processor.tracker = BatchStatusTracker(n_total_requests=1, model="custom-batch-model")
    monkeypatch.setattr(BatchStatusTracker, "update_display", lambda self: None)
    processor._viewer_client = AsyncMock()
    processor.prompt_formatter = PromptFormatter(model_name="custom-batch-model", prompt_func=lambda row: row["q"])
    processor._cost_processor = type("_CostStub", (), {"cost": lambda self, **kw: 0.0})()
    return processor


def _write_request_file(path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        GenericRequest(
            model="custom-batch-model",
            messages=[{"role": "user", "content": "hi"}],
            original_row={"q": "hi"},
            original_row_idx=0,
        ).model_dump_json()
        + "\n"
    )
    return str(path)


def _make_batch(
    request_file: str,
    *,
    batch_id: str = "batch_1",
    raw_status: str = "completed",
    input_file_id: str | None = "file_in",
    output_file_id: str | None = "file_out",
    error_file_id: str | None = None,
    errors=None,
    succeeded: int = 1,
    failed: int = 0,
) -> GenericBatch:
    now = datetime.datetime.now(datetime.timezone.utc)
    raw_batch = {
        "id": batch_id,
        "object": "batch",
        "endpoint": "/v1/chat/completions",
        "completion_window": "24h",
        "status": raw_status,
        "input_file_id": input_file_id,
        "output_file_id": output_file_id,
        "error_file_id": error_file_id,
        "errors": errors,
        "created_at": int(now.timestamp()),
        "completed_at": int(now.timestamp()) if raw_status == "completed" else None,
        "failed_at": int(now.timestamp()) if raw_status == "failed" else None,
        "cancelled_at": int(now.timestamp()) if raw_status == "cancelled" else None,
        "expired_at": int(now.timestamp()) if raw_status == "expired" else None,
        "request_counts": {"total": succeeded + failed, "completed": succeeded, "failed": failed},
    }
    return GenericBatch(
        request_file=request_file,
        id=batch_id,
        created_at=now,
        finished_at=now,
        status="finished",
        api_key_suffix="1234",
        request_counts=GenericBatchRequestCounts(
            failed=failed,
            succeeded=succeeded,
            total=succeeded + failed,
            raw_request_counts_object=raw_batch["request_counts"],
        ),
        raw_status=raw_status,
        raw_batch=raw_batch,
    )


def _file_deleted(file_id: str) -> FileObject:
    return FileObject(
        id=file_id,
        bytes=1,
        created_at=1,
        filename=f"{file_id}.jsonl",
        object="file",
        purpose="batch",
        status="processed",
        deleted=True,
    )


@pytest.mark.asyncio
async def test_download_batch_to_response_file_with_delete_successful_batch_files(tmp_path, monkeypatch):
    processor = _make_openai_processor(tmp_path, monkeypatch, delete_successful_batch_files=True)
    request_file = _write_request_file(tmp_path / "requests_dir" / "requests_0.jsonl")
    batch = _make_batch(request_file, succeeded=1, failed=0)
    processor.tracker.finished_batches[batch.id] = batch

    processor.client.files.content = AsyncMock(
        return_value=_FakeFileContent(
            '{"custom_id":"0","response":{"status_code":200,"body":{"choices":[{"message":{"content":"ok"},'
            '"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}}}\n'
        )
    )
    deleted_ids = []

    async def fake_delete(file_id: str):
        deleted_ids.append(file_id)
        return _file_deleted(file_id)

    processor.client.files.delete = AsyncMock(side_effect=fake_delete)
    try:
        response_file = await processor.download_batch_to_response_file(batch)
        assert response_file == str(tmp_path / "requests_dir" / "responses_0.jsonl")
        assert deleted_ids == ["file_in", "file_out"]
        assert batch.id in processor.tracker.downloaded_batches
    finally:
        await processor.client.close()


@pytest.mark.asyncio
async def test_download_batch_does_not_deadlock_on_single_permit_semaphore(tmp_path, monkeypatch):
    processor = _make_openai_processor(tmp_path, monkeypatch, delete_successful_batch_files=True)
    processor.semaphore = asyncio.Semaphore(1)
    request_file = _write_request_file(tmp_path / "requests_0.jsonl")
    batch = _make_batch(request_file, succeeded=1, failed=0)

    processor.client.files.content = AsyncMock(
        return_value=_FakeFileContent(
            '{"custom_id":"0","response":{"status_code":200,"body":{"choices":[{"message":{"content":"ok"},'
            '"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}}}\n'
        )
    )
    processor.client.files.delete = AsyncMock(side_effect=lambda fid: _file_deleted(fid))
    try:
        responses = await asyncio.wait_for(processor.download_batch(batch), timeout=1.0)
        assert len(responses) == 1
        assert processor.client.files.delete.await_count == 2
        assert processor.semaphore._value == 1
    finally:
        await processor.client.close()


@pytest.mark.asyncio
async def test_download_batch_handles_failed_batch_with_none_errors(tmp_path, monkeypatch):
    processor = _make_openai_processor(tmp_path, monkeypatch, delete_failed_batch_files=True)
    request_file = _write_request_file(tmp_path / "requests_0.jsonl")
    batch = _make_batch(request_file, raw_status="failed", output_file_id=None, errors=None, succeeded=0, failed=1)

    deleted_ids = []

    async def fake_delete(file_id: str):
        deleted_ids.append(file_id)
        return _file_deleted(file_id)

    processor.client.files.delete = AsyncMock(side_effect=fake_delete)
    try:
        responses = await processor.download_batch(batch)
        assert responses == []
        assert deleted_ids == ["file_in"]
    finally:
        await processor.client.close()


@pytest.mark.asyncio
async def test_download_batch_skips_none_file_ids_for_cancelled_batch(tmp_path, monkeypatch):
    processor = _make_openai_processor(tmp_path, monkeypatch, delete_successful_batch_files=True)
    request_file = _write_request_file(tmp_path / "requests_0.jsonl")
    batch = _make_batch(request_file, raw_status="cancelled", output_file_id=None, succeeded=0, failed=0)

    deleted_ids = []

    async def fake_delete(file_id: str):
        deleted_ids.append(file_id)
        return _file_deleted(file_id)

    processor.client.files.delete = AsyncMock(side_effect=fake_delete)
    try:
        responses = await processor.download_batch(batch)
        assert responses == []
        assert deleted_ids == ["file_in"]
    finally:
        await processor.client.close()


@pytest.mark.asyncio
async def test_cancel_batch_handles_missing_remote_batch_gracefully(tmp_path, monkeypatch):
    processor = _make_openai_processor(tmp_path, monkeypatch)
    request_file = _write_request_file(tmp_path / "requests_0.jsonl")
    batch = _make_batch(request_file, raw_status="in_progress")

    processor.client.batches.retrieve = AsyncMock(side_effect=openai.NotFoundError("not found", response=HttpxResponse(404, request=MagicMock()), body=None))
    try:
        result = await processor.cancel_batch(batch)
        assert result is None
    finally:
        await processor.client.close()


@pytest.mark.asyncio
async def test_cancel_batch_formats_uninitiated_error_with_response(tmp_path, monkeypatch, caplog):
    processor = _make_openai_processor(tmp_path, monkeypatch)
    request_file = _write_request_file(tmp_path / "requests_0.jsonl")
    batch = _make_batch(request_file, raw_status="in_progress")

    now = datetime.datetime.now(datetime.timezone.utc)
    running_batch = openai.types.Batch(
        id=batch.id,
        object="batch",
        endpoint="/v1/chat/completions",
        completion_window="24h",
        status="in_progress",
        input_file_id="file_in",
        created_at=int(now.timestamp()),
        request_counts=openai.types.BatchRequestCounts(total=1, completed=0, failed=0),
    )
    not_cancelling = running_batch.model_copy(update={"cancelling_at": None})
    processor.client.batches.retrieve = AsyncMock(return_value=running_batch)
    processor.client.batches.cancel = AsyncMock(return_value=not_cancelling)
    try:
        with caplog.at_level("ERROR"):
            result = await processor.cancel_batch(batch)
        assert result is not None
        assert "cancelling_at=None" in caplog.text
        assert "{response}" not in caplog.text
    finally:
        await processor.client.close()


@pytest.mark.asyncio
async def test_resubmit_batch_preserves_parent_directory_containing_requests_prefix(tmp_path, monkeypatch):
    processor = _make_openai_processor(tmp_path, monkeypatch)
    nested_dir = tmp_path / "my_requests_job"
    request_file = _write_request_file(nested_dir / "requests_0.jsonl")
    response_file = nested_dir / "responses_0.jsonl"
    response_file.write_text(
        '{"response_message":"ok","response_errors":null,"raw_response":{},"generic_request":'
        '{"model":"custom-batch-model","messages":[{"role":"user","content":"hi"}],'
        '"original_row":{"q":"hi"},"original_row_idx":0},"created_at":"2026-01-01T00:00:00Z",'
        '"finished_at":"2026-01-01T00:00:00Z"}\n'
    )
    (nested_dir / "metadata_0.json").write_text('{"num_jobs": 1}\n')
    batch = _make_batch(request_file, succeeded=0, failed=1)

    seen_files = []

    async def fake_submit(req_file, completed_ids, attempts_left=None):
        seen_files.append((req_file, completed_ids))
        return batch

    processor.submit_batch_from_request_file = fake_submit
    processor.tracker.to_resubmit_batches[batch.id] = batch
    try:
        await processor.resubmit_batch(batch)
        assert seen_files == [(request_file, {0})]
        assert response_file.exists()
    finally:
        await processor.client.close()


@pytest.mark.asyncio
async def test_set_model_cost_handles_none_pricing_in_litellm_model_cost(tmp_path, monkeypatch):
    processor = _make_openai_processor(tmp_path, monkeypatch)
    processor.prompt_formatter = PromptFormatter(model_name="none-pricing-model", prompt_func=lambda row: "hi")
    processor.tracker = BatchStatusTracker(model="none-pricing-model", n_total_requests=1)

    monkeypatch.setitem(litellm.model_cost, "none-pricing-model", {"input_cost_per_token": None, "output_cost_per_token": 2e-6})
    monkeypatch.setattr(BatchStatusTracker, "start_tracker", lambda self, console=None: None)
    try:
        processor.set_model_cost()
        assert processor.tracker.input_cost_per_million is None
        assert processor.tracker.output_cost_per_million == pytest.approx(1.0)
    finally:
        await processor.client.close()
