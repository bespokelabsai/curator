import io
import json
from unittest.mock import patch

import litellm
from rich.console import Console

from bespokelabs.curator.client import Client
from bespokelabs.curator.status_tracker import batch_status_tracker as tracker_module
from bespokelabs.curator.status_tracker.batch_status_tracker import BatchStatusTracker


def test_batch_status_tracker_stop_without_start_in_non_rich_mode(monkeypatch):
    monkeypatch.setattr(tracker_module, "USE_RICH_DISPLAY", False)
    tracker = BatchStatusTracker(model="test-model", n_total_requests=5)

    tracker.stop_tracker()


def test_batch_status_tracker_stop_without_start_in_rich_mode(monkeypatch):
    monkeypatch.setattr(tracker_module, "USE_RICH_DISPLAY", True)
    buf = io.StringIO()
    test_console = Console(file=buf, width=200, force_terminal=True)
    monkeypatch.setattr(tracker_module, "_CONSOLE", test_console)
    tracker = BatchStatusTracker(model="test-model", n_total_requests=5)

    tracker.stop_tracker()

    assert "Final Curator Statistics" in buf.getvalue()


def test_batch_status_tracker_handles_partial_none_model_cost():
    with patch.dict(litellm.model_cost, {"partial-cost-model": {"input_cost_per_token": None, "output_cost_per_token": 2e-6}}):
        tracker = BatchStatusTracker(model="partial-cost-model")

    assert tracker.input_cost_per_million is None
    assert tracker.output_cost_per_million == 2.0


def test_batch_status_tracker_handles_missing_model_cost_key():
    with patch.dict(litellm.model_cost, {"empty-cost-model": {}}, clear=True):
        tracker = BatchStatusTracker(model="empty-cost-model")

    assert tracker.input_cost_per_million is None
    assert tracker.output_cost_per_million is None


def test_batch_status_tracker_model_dump_excludes_viewer_client():
    tracker = BatchStatusTracker(model="test-model", viewer_client=Client())

    dumped = tracker.model_dump()

    assert "viewer_client" not in dumped
    assert "pbar" not in dumped


def test_batch_status_tracker_model_dump_json_merges_caller_exclude():
    tracker = BatchStatusTracker(model="test-model", viewer_client=Client())

    raw = tracker.model_dump_json(exclude={"unsubmitted_request_files"})
    parsed = json.loads(raw)

    assert "viewer_client" not in parsed
    assert "unsubmitted_request_files" not in parsed
    assert parsed["model"] == "test-model"


def test_batch_status_tracker_model_dump_json_accepts_exclude_none():
    tracker = BatchStatusTracker(model="test-model", viewer_client=Client())

    raw = tracker.model_dump_json(exclude=None)
    parsed = json.loads(raw)

    assert "viewer_client" not in parsed
    assert parsed["model"] == "test-model"
