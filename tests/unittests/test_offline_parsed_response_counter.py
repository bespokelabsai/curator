import datetime
import json

from bespokelabs.curator.request_processor.offline.base_offline_request_processor import BaseOfflineRequestProcessor
from bespokelabs.curator.status_tracker.offline_status_tracker import OfflineStatusTracker
from bespokelabs.curator.types.generic_request import GenericRequest
from bespokelabs.curator.types.generic_response import GenericResponse


class _ViewerClient:
    def __init__(self):
        self.indices = []

    async def stream_response(self, response_data, idx):
        self.indices.append(idx)


class _OfflineProcessor(BaseOfflineRequestProcessor):
    """Offline processor with the model call and response parsing stubbed out."""

    def __init__(self, responses, parsed, completed_parsed_responses=0):
        self._viewer_client = _ViewerClient()
        self.model_class = object()
        self._responses = responses
        self._parsed = iter(parsed)
        self._completed_parsed_responses = completed_parsed_responses

    def validate_existing_response_file(self, response_file):
        return set(), self._completed_parsed_responses

    def process_requests(self, requests, status_tracker):
        return self._responses

    def _process_response(self, data):
        return next(self._parsed)


def _response(idx):
    now = datetime.datetime.now()
    request = GenericRequest(model="m", messages=[{"role": "user", "content": "hi"}], original_row={}, original_row_idx=idx)
    return GenericResponse(response_message="ok", raw_response={}, generic_request=request, created_at=now, finished_at=now)


def _run(tmp_path, parsed, completed_parsed_responses=0):
    processor = _OfflineProcessor([_response(i) for i in range(len(parsed))], parsed, completed_parsed_responses)
    processor.tracker = OfflineStatusTracker()
    request_file = tmp_path / "requests_0.jsonl"
    request_file.write_text("")
    response_file = tmp_path / "responses_0.jsonl"
    processor.process_requests_from_file(str(request_file), str(response_file))
    return processor, response_file


def _saved_parsed(response_file):
    return [json.loads(line)["parsed_response_message"] for line in response_file.read_text().splitlines()]


def test_one_parsed_row_per_response_streams_contiguous_indices(tmp_path):
    processor, response_file = _run(tmp_path, [[{"a": i}] for i in range(4)])

    assert processor.viewer_client.indices == [0, 1, 2, 3]
    assert processor.tracker.num_parsed_responses == 4
    assert _saved_parsed(response_file) == [[{"a": i}] for i in range(4)]


def test_variable_length_parsed_rows_advance_by_row_count(tmp_path):
    parsed = [[{"a": 0}, {"a": 1}, {"a": 2}], [{"a": 3}], [{"a": 4}, {"a": 5}]]
    processor, response_file = _run(tmp_path, parsed)

    assert processor.viewer_client.indices == [0, 3, 4]
    assert processor.tracker.num_parsed_responses == 6
    assert _saved_parsed(response_file) == parsed


def test_unparsed_and_filtered_responses_are_saved_but_not_streamed(tmp_path):
    processor, response_file = _run(tmp_path, [[{"a": 0}], None, [], [{"a": 1}]])

    assert processor.viewer_client.indices == [0, 1]
    assert processor.tracker.num_parsed_responses == 2
    assert _saved_parsed(response_file) == [[{"a": 0}], None, [], [{"a": 1}]]


def test_resumed_run_continues_from_cached_count(tmp_path):
    processor, _ = _run(tmp_path, [[{"a": 0}], [{"a": 1}, {"a": 2}], [{"a": 3}]], completed_parsed_responses=5)

    assert processor.viewer_client.indices == [5, 6, 8]
    assert processor.tracker.num_parsed_responses == 9
