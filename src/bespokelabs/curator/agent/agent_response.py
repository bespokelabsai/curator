import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from datasets import Dataset

from bespokelabs.curator.types.curator_response import CostInfo, PerformanceStats, RequestStats, TokenUsage
from bespokelabs.curator.types.generic_response import GenericResponse


@dataclass
class AgentResponse(GenericResponse):
    """A response from an agent in a multi-turn conversation.

    This class extends the GenericResponse class to include agent-specific information,
    particularly the name of the agent that generated the response.

    Attributes:
        name (str): The name of the agent that generated this response.
    """

    name: str


@dataclass
class MultiTurnResponse:
    """Response from a multi-turn conversation between agents.

    This class encapsulates all the information about a multi-turn conversation,
    including the dataset, conversation history, and various statistics.

    Attributes:
        dataset (Dataset): The conversation dataset.
        cache_dir (Optional[str]): Directory where conversation results are cached.
        conversation_history (list): List of message dictionaries containing role and content.
        seeder_model (str): Name of the model used by the seeder agent.
        partner_model (str): Name of the model used by the partner agent.
        token_usage (TokenUsage): Token usage statistics for both agents.
        cost_info (CostInfo): Cost information for both agents.
        request_stats (RequestStats): Request statistics for both agents.
        performance_stats (PerformanceStats): Performance statistics for the conversation.
        metadata (Dict[str, Any]): Additional metadata about the conversation.
    """

    # Core data
    dataset: Dataset
    cache_dir: Optional[str] = None
    conversation_history: list = field(default_factory=list)
    seeder_model: str = ""
    partner_model: str = ""

    # Statistics
    token_usage: TokenUsage = field(default_factory=lambda: TokenUsage(0, 0, 0))
    cost_info: CostInfo = field(default_factory=lambda: CostInfo(0.0, 0.0, 0.0, 0.0))
    request_stats: RequestStats = field(default_factory=lambda: RequestStats(0, 0, 0, 0, 0))
    performance_stats: PerformanceStats = field(default_factory=lambda: PerformanceStats(0.0, 0.0, 0.0, 0.0, 0))

    # Additional metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Post-initialization hook."""
        if self.metadata is None:
            self.metadata = {}

    @staticmethod
    def _effective_rate_per_million(
        rates: Any,
        seeder_tokens: int,
        partner_tokens: int,
    ) -> Optional[float]:
        """Collapse per-agent rate dicts into a single Optional[float] effective rate."""
        if rates is None or isinstance(rates, (int, float)):
            return float(rates) if rates is not None else None
        if not isinstance(rates, dict):
            return None

        seeder_rate = rates.get("seeder")
        partner_rate = rates.get("partner")
        total_tokens = seeder_tokens + partner_tokens
        if total_tokens > 0:
            if seeder_tokens > 0 and seeder_rate is None:
                return None
            if partner_tokens > 0 and partner_rate is None:
                return None
            weighted = (seeder_tokens * (seeder_rate or 0.0)) + (partner_tokens * (partner_rate or 0.0))
            return weighted / total_tokens

        known_rates = [float(r) for r in (seeder_rate, partner_rate) if r is not None]
        if not known_rates:
            return None
        return sum(known_rates) / len(known_rates)

    def update_tracker_stats(self, tracker) -> None:
        """Update the response with statistics from a tracker.

        Args:
            tracker: The tracker object containing statistics about the conversation.
        """
        if tracker is None:
            return

        # Update token usage safely when any _TokenUsage field is None.
        input_tokens = tracker.total_tokens.input or 0
        output_tokens = tracker.total_tokens.output or 0
        total_tokens = tracker.total_tokens.total if tracker.total_tokens.total is not None else input_tokens + output_tokens
        self.token_usage = TokenUsage(input=input_tokens, output=output_tokens, total=total_tokens)

        # Collapse per-agent pricing dicts into scalar Optional[float] rates for CostInfo
        # while preserving the raw per-agent breakdown in metadata.
        seeder_in = getattr(tracker, "_seeder_input_tokens", 0)
        seeder_out = getattr(tracker, "_seeder_output_tokens", 0)
        partner_in = getattr(tracker, "_partner_input_tokens", 0)
        partner_out = getattr(tracker, "_partner_output_tokens", 0)

        if isinstance(tracker.input_cost_per_million, dict) or isinstance(tracker.output_cost_per_million, dict):
            self.metadata["model_pricing"] = {
                "input_cost_per_million": tracker.input_cost_per_million,
                "output_cost_per_million": tracker.output_cost_per_million,
            }

        self.cost_info = CostInfo(
            total_cost=tracker.total_cost,
            input_cost_per_million=self._effective_rate_per_million(tracker.input_cost_per_million, seeder_in, partner_in),
            output_cost_per_million=self._effective_rate_per_million(tracker.output_cost_per_million, seeder_out, partner_out),
            projected_remaining_cost=0.0,  # AgentStatusTracker doesn't track this
        )

        # Update request statistics
        self.request_stats = RequestStats(
            total=tracker.max_turns,
            succeeded=tracker.num_responses,
            failed=tracker.num_errors,
            in_progress=0,  # AgentStatusTracker doesn't track this
            cached=0,  # AgentStatusTracker doesn't track this
        )

        # Update performance statistics
        elapsed_time = max(0.0, time.time() - tracker.start_time)
        elapsed_minutes = elapsed_time / 60
        self.performance_stats = PerformanceStats(
            total_time=elapsed_time,
            requests_per_minute=tracker.num_responses / max(0.001, elapsed_minutes),
            input_tokens_per_minute=input_tokens / max(0.001, elapsed_minutes),
            output_tokens_per_minute=output_tokens / max(0.001, elapsed_minutes),
            max_concurrent_requests=1,  # AgentStatusTracker doesn't track this
        )
