"""Tests for FinetuneStatusTracker."""

import io

from rich.console import Console, Group
from rich.panel import Panel

from bespokelabs.curator.finetune import status_tracker as fst_module
from bespokelabs.curator.finetune.status_tracker import FinetuneStatusTracker
from bespokelabs.curator.finetune.types import TrainingStats


def test_finetune_tracker_safe_before_start_and_idempotent_stop(monkeypatch):
    monkeypatch.setattr(fst_module, "USE_RICH_DISPLAY", True)
    buf = io.StringIO()
    monkeypatch.setattr(fst_module, "_CONSOLE", Console(file=buf, width=120, force_terminal=True))

    tracker = FinetuneStatusTracker(model="test-model", total_epochs=2, total_steps=10)
    stats = TrainingStats(
        current_epoch=1,
        total_epochs=2,
        current_step=1,
        total_steps=10,
        current_loss=0.0,
        tokens_processed=128,
        samples_processed=4,
        learning_rate=1e-4,
    )

    # Updating or stopping before start_tracker() must not raise AttributeError.
    tracker.update(stats)
    assert tracker.loss_history == [0.0]
    tracker.stop_tracker()
    output = buf.getvalue()
    assert "Fine-tuning Complete" in output
    assert "0.0000" in output

    # Calling stop_tracker() again must be a safe no-op (no duplicate final table).
    buf.seek(0)
    buf.truncate()
    tracker.stop_tracker()
    assert buf.getvalue() == ""


def test_finetune_tracker_rich_uses_group_panel_without_per_step_panel_replacement(monkeypatch):
    monkeypatch.setattr(fst_module, "USE_RICH_DISPLAY", True)
    buf = io.StringIO()
    console = Console(file=buf, width=120, force_terminal=True)

    tracker = FinetuneStatusTracker(model="test-model", total_epochs=3, total_steps=10, current_epoch=2, current_step=4)
    tracker.start_tracker(console=console)
    try:
        assert isinstance(tracker._live.renderable, Panel)
        assert isinstance(tracker._live.renderable.renderable, Group)
        panel_before = tracker._live.renderable

        tracker.update(
            TrainingStats(
                current_epoch=2,
                total_epochs=3,
                current_step=5,
                total_steps=10,
                current_loss=1.25,
                tokens_processed=256,
                samples_processed=8,
                learning_rate=5e-5,
            )
        )
        # Live keeps the same Panel(Group(...)) renderable rather than replacing it with a raw str.
        assert tracker._live.renderable is panel_before
        assert tracker.loss_history == [1.25]
    finally:
        tracker.stop_tracker()

    rendered = buf.getvalue()
    assert "1.2500" in rendered
    assert "Fine-tuning Complete" in rendered


def test_finetune_tracker_replaces_existing_live_display_on_shared_console(monkeypatch):
    monkeypatch.setattr(fst_module, "USE_RICH_DISPLAY", True)
    buf = io.StringIO()
    console = Console(file=buf, width=120, force_terminal=True)

    first = FinetuneStatusTracker(model="model-a", total_epochs=1, total_steps=5)
    first.start_tracker(console=console)

    second = FinetuneStatusTracker(model="model-b", total_epochs=1, total_steps=5)
    try:
        # Starting a second live display on the same console must cleanly stop the first.
        second.start_tracker(console=console)
        assert first._live is not None
        second.update(
            TrainingStats(
                current_epoch=1,
                total_epochs=1,
                current_step=2,
                total_steps=5,
                current_loss=0.5,
                tokens_processed=100,
                samples_processed=2,
                learning_rate=1e-4,
            )
        )
    finally:
        second.stop_tracker()
        first.stop_tracker()


def test_finetune_tracker_tqdm_mode_records_zero_loss_and_logs_final_stats(monkeypatch, caplog):
    monkeypatch.setattr(fst_module, "USE_RICH_DISPLAY", False)
    tracker = FinetuneStatusTracker(model="test-model", total_epochs=1, total_steps=2)
    tracker.start_tracker()
    tracker.update(
        TrainingStats(
            current_epoch=1,
            total_epochs=1,
            current_step=1,
            total_steps=2,
            current_loss=0.0,
            tokens_processed=64,
            samples_processed=2,
            learning_rate=1e-4,
        )
    )
    assert tracker.loss_history == [0.0]
    with caplog.at_level("INFO"):
        tracker.stop_tracker()
    assert "Fine-tuning Complete" in caplog.text
