import asyncio
import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bespokelabs.curator.llm.prompt_formatter import PromptFormatter
from bespokelabs.curator.request_processor.batch.mistral_batch_request_processor import MistralBatchRequestProcessor
from bespokelabs.curator.request_processor.config import BatchRequestProcessorConfig
from bespokelabs.curator.status_tracker.batch_status_tracker import BatchStatusTracker
from bespokelabs.curator.types.generic_batch import GenericBatch, GenericBatchRequestCounts, GenericBatchStatus
from bespokelabs.curator.types.generic_request import GenericRequest


class _CostProcessorStub:
    def cost(self, **kwargs):
        return 0.0


class _FakeMistralBatchJob:
    def __init__(self, status: str = "RUNNING", completed_at=None, job_id: str = "batch-123"):
        self.id = job_id
        self.status = status
        self.created_at = datetime.datetime(2026, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
        self.completed_at = completed_at
        self.failed_requests = 0
        self.succeeded_requests = 0
        self.total_requests = 2

    def model_dump(self):
        return {
            "id": self.id,
            "status": self.status,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "failed_requests": self.failed_requests,
            "succeeded_requests": self.succeeded_requests,
            "total_requests": self.total_requests,
        }


def _make_processor(model: str = "mistral-small-latest") -> MistralBatchRequestProcessor:
    processor = MistralBatchRequestProcessor.__new__(MistralBatchRequestProcessor)
    processor.config = BatchRequestProcessorConfig(model=model, api_key="test-api-key-1234")
    processor.api_key = "test-api-key-1234"
    processor._tracker_console = None
    processor._cost_processor = _CostProcessorStub()
    processor.semaphore = asyncio.Semaphore(2)
    return processor


def _generic_request() -> GenericRequest:
    return GenericRequest(
        model="mistral-small-latest",
        messages=[{"role": "user", "content": "hello"}],
        original_row={},
        original_row_idx=0,
    )


def _generic_batch(status: str = GenericBatchStatus.FINISHED.value, raw_status: str = "SUCCESS", finished_at=None) -> GenericBatch:
    now = datetime.datetime(2026, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
    return GenericBatch(
        request_file="requests_0.jsonl",
        id="batch-123",
        created_at=now,
        finished_at=finished_at,
        status=status,
        api_key_suffix="1234",
        request_counts=GenericBatchRequestCounts(failed=0, succeeded=1, total=1, raw_request_counts_object={}),
        raw_batch={"id": "batch-123", "status": raw_status},
        raw_status=raw_status,
    )


@pytest.mark.parametrize(
    "raw_status,expected_status",
    [
        ("QUEUED", GenericBatchStatus.SUBMITTED.value),
        ("RUNNING", GenericBatchStatus.SUBMITTED.value),
        ("CANCELLATION_REQUESTED", GenericBatchStatus.SUBMITTED.value),
        ("SUCCESS", GenericBatchStatus.FINISHED.value),
        ("FAILED", GenericBatchStatus.FINISHED.value),
        ("TIMEOUT_EXCEEDED", GenericBatchStatus.FINISHED.value),
        ("CANCELLED", GenericBatchStatus.FINISHED.value),
    ],
)
def test_parse_api_specific_batch_object_sets_status_string(raw_status, expected_status):
    processor = _make_processor()
    job = _FakeMistralBatchJob(status=raw_status)

    batch = processor.parse_api_specific_batch_object(job, request_file="requests_0.jsonl")

    assert batch.status == expected_status
    assert type(batch.status) is str
    assert batch.raw_status == raw_status


@pytest.mark.parametrize(
    "raw_response,expected_error",
    [
        (
            {"response": {"status_code": 400}, "detail": {"msg": "invalid request payload"}},
            ["invalid request payload"],
        ),
        (
            {"response": {"status_code": 429}, "error": {"message": "rate limit exceeded"}},
            ["rate limit exceeded"],
        ),
        (
            {"response": {"status_code": 503}, "error": "service unavailable"},
            ["service unavailable"],
        ),
        (
            {"response": {"status_code": 500}},
            ["HTTP 500"],
        ),
    ],
)
def test_parse_api_specific_response_wraps_non_200_errors_as_list(raw_response, expected_error):
    processor = _make_processor()
    finished_at = datetime.datetime(2026, 1, 1, 0, 5, 0, tzinfo=datetime.timezone.utc)
    batch = _generic_batch(finished_at=finished_at)

    response = processor.parse_api_specific_response(
        raw_response=raw_response,
        generic_request=_generic_request(),
        batch=batch,
    )

    assert response.response_message is None
    assert response.response_errors == expected_error
    assert response.token_usage is None
    assert response.response_cost is None
    assert response.finished_at == finished_at


def test_parse_api_specific_response_handles_missing_batch_finished_at():
    processor = _make_processor()
    batch = _generic_batch(finished_at=None)
    raw_response = {
        "response": {
            "status_code": 200,
            "body": {
                "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            },
        }
    }

    response = processor.parse_api_specific_response(
        raw_response=raw_response,
        generic_request=_generic_request(),
        batch=batch,
    )

    assert isinstance(response.finished_at, datetime.datetime)
    assert response.response_message == "hello"


@pytest.mark.asyncio
async def test_cancel_batch_skips_already_finished_batch_without_reparsing():
    processor = _make_processor()
    processor.client = MagicMock()
    finished_batch = _generic_batch(status=GenericBatchStatus.FINISHED.value, raw_status="SUCCESS")

    result = await processor.cancel_batch(finished_batch)

    assert result is finished_batch
    processor.client.batch.jobs.cancel.assert_not_called()


@pytest.mark.asyncio
async def test_cancel_batch_cancels_running_batch_and_preserves_request_file():
    processor = _make_processor()
    cancelled_job = _FakeMistralBatchJob(status="CANCELLATION_REQUESTED", job_id="batch-123")
    processor.client = MagicMock()
    processor.client.batch.jobs.cancel.return_value = cancelled_job
    running_batch = _generic_batch(status=GenericBatchStatus.SUBMITTED.value, raw_status="RUNNING")

    result = await processor.cancel_batch(running_batch)

    processor.client.batch.jobs.cancel.assert_called_once_with(job_id="batch-123")
    assert result.id == "batch-123"
    assert result.request_file == "requests_0.jsonl"
    assert result.status == GenericBatchStatus.SUBMITTED.value
    assert result.raw_status == "CANCELLATION_REQUESTED"


@pytest.mark.asyncio
async def test_submit_batch_respects_semaphore():
    processor = _make_processor()
    processor.semaphore = asyncio.Semaphore(1)
    in_flight = 0
    max_in_flight = 0

    async def fake_create_batch(batch_file_id, metadata):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.02)
        job = _FakeMistralBatchJob(status="QUEUED", job_id=f"batch-{batch_file_id}")
        in_flight -= 1
        return job

    processor.upload_batch_file = AsyncMock(side_effect=[SimpleNamespace(id="0"), SimpleNamespace(id="1")])
    processor.create_batch = AsyncMock(side_effect=fake_create_batch)

    await asyncio.gather(
        processor.submit_batch([{"custom_id": "0", "body": {}}], {"request_file": "requests_0.jsonl"}),
        processor.submit_batch([{"custom_id": "1", "body": {}}], {"request_file": "requests_1.jsonl"}),
    )

    assert max_in_flight == 1


def test_set_model_cost_fallback_starts_tracker_only_once(monkeypatch):
    processor = _make_processor(model="unlisted-mistral-model")
    processor.prompt_formatter = PromptFormatter(model_name="unlisted-mistral-model", prompt_func=lambda row: "hi")
    processor.tracker = BatchStatusTracker(unsubmitted_request_files={"requests_0.jsonl"}, n_total_requests=1, model="unlisted-mistral-model")

    start_calls = []
    monkeypatch.setattr(BatchStatusTracker, "start_tracker", lambda self, console=None: start_calls.append(console))

    processor.set_model_cost()

    assert len(start_calls) == 1
