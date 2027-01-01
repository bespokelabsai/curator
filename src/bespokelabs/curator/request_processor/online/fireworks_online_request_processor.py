"""Fireworks chat completions with adaptive prompt and generation budgets."""

import asyncio
import math
import os
import random
import time

from bespokelabs.curator.request_processor.config import OnlineRequestProcessorConfig
from bespokelabs.curator.request_processor.online.base_online_request_processor import RateLimitError, RequestRejectedError
from bespokelabs.curator.request_processor.online.openai_online_request_processor import OpenAIOnlineRequestProcessor
from bespokelabs.curator.status_tracker.online_status_tracker import TokenLimitStrategy
from bespokelabs.curator.types.token_usage import _TokenUsage

_BASE_URL = "https://api.fireworks.ai/inference/v1"
# Use this only to select comparable history. Models can have different defaults.
_DEFAULT_LIMIT_HINT = 2048


def qualify_model(model: str) -> str:
    """Expand a short model ID and preserve qualified model and deployment paths."""
    model = model.removeprefix("fireworks_ai/").removeprefix("fireworks/")
    return model if model.startswith("accounts/") else f"accounts/fireworks/models/{model}"


class FireworksOnlineRequestProcessor(OpenAIOnlineRequestProcessor):
    """Use the OpenAI chat wire format and Fireworks-specific rate limit headers."""

    def __init__(self, config: OnlineRequestProcessorConfig):
        """Use Fireworks credentials exclusively, including when OpenAI is configured."""
        config.api_key = config.api_key or os.getenv("FIREWORKS_API_KEY") or os.getenv("FIREWORKS_AI_API_KEY")
        if not config.api_key:
            raise ValueError("Set FIREWORKS_API_KEY or pass api_key in backend_params")
        config.base_url = config.base_url or _BASE_URL
        config.model = qualify_model(config.model)
        super().__init__(config)
        self._limits = {}
        self._retry_at = 0.0
        self.header_based_max_concurrent_requests = 32
        if not config.max_tokens_per_minute:
            self.token_limit_strategy = TokenLimitStrategy.seperate
            self.default_max_tokens_per_minute = self._token_limits()

    @property
    def backend(self):
        """Return the Curator provider name."""
        return "fireworks"

    def get_header_based_rate_limits(self):
        """Learn limits from actual completions without a probe request."""
        return None, None

    def check_structured_output_support(self):
        """Fireworks accepts JSON schema response formats."""
        return True

    def create_api_specific_request_online(self, generic_request):
        """Send the fully qualified resource name."""
        body = super().create_api_specific_request_online(generic_request)
        body["model"] = self.config.model
        return body

    def _output_limits(self, params):
        # The formatter merges row parameters over global ones. An explicit
        # null asks for the model default, even if a global limit was set.
        defaults = self.config.generation_params
        source = params if "max_tokens" in params or "max_completion_tokens" in params else defaults
        limit = source.get("max_tokens")
        alias = source.get("max_completion_tokens")
        if alias is not None:
            if limit is not None:
                raise ValueError("Specify only one of max_tokens and max_completion_tokens")
            limit = alias
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
            raise ValueError("max_tokens or max_completion_tokens must be a positive integer")
        choices = params.get("n", defaults.get("n"))
        if choices is None:
            choices = 1
        if isinstance(choices, bool) or not isinstance(choices, int) or not 1 <= choices <= 128:
            raise ValueError("n must be an integer between 1 and 128")
        return limit, choices

    def _add_output_token_moving_window(self, tokens, request=None):
        # Usage is the sum across choices, while the limit applies to each one.
        params = request.generation_params if request is not None else self.config.generation_params
        limit, choices = self._output_limits(params)
        self._output_tokens_window.append((limit, tokens / choices))

    def _output_tokens_moving_average(self, limit=None):
        samples = [tokens for cap, tokens in self._output_tokens_window if cap == limit]
        if not samples:
            # A low cap can censor long completions. Only borrow history from
            # rows with at least as much room to generate.
            minimum = limit or _DEFAULT_LIMIT_HINT
            samples = [tokens for cap, tokens in self._output_tokens_window if cap is not None and cap >= minimum]
        return sum(samples) / len(samples) if samples else 0

    def estimate_output_tokens(self, params=None):
        """Bound the per-choice estimate, then reserve all requested choices."""
        try:
            limit, choices = self._output_limits(self.config.generation_params if params is None else params)
        except ValueError:
            # The per-row handler reports invalid limits without retrying.
            return 0
        average = self._output_tokens_moving_average(limit) or 512
        if limit is not None:
            average = min(limit, average)
        return math.ceil(choices * average)

    def estimate_request_tokens(self, request):
        """Leave invalid limits for the per-row handler without reserving tokens."""
        output = self.estimate_output_tokens(request.generation_params)
        if not output:
            return _TokenUsage()
        estimate = self.estimate_total_tokens(request.messages)
        return _TokenUsage(input=estimate.input, output=output)

    def _token_limits(self):
        # Assume a cold cache. Limits can arrive independently on different responses.
        prompt = [self._limits[key] for key in ("prompt", "uncached-prompt", "cache-adjusted-prompt") if key in self._limits]
        return _TokenUsage(
            input=self.config.max_input_tokens_per_minute or min(prompt, default=100_000),
            output=self.config.max_output_tokens_per_minute or self._limits.get("generated", 40_000),
        )

    def _update_limits(self, headers, tracker):
        if self.config.max_tokens_per_minute:
            return
        for metric in ("prompt", "uncached-prompt", "cache-adjusted-prompt", "generated"):
            value = headers.get(f"x-ratelimit-limit-tokens-{metric}")
            if value and value.isdecimal() and int(value) > 0:
                self._limits[metric] = int(value)
        self.header_based_max_tokens_per_minute = tracker.max_tokens_per_minute = self._token_limits()

    async def cool_down_if_rate_limit_error(self, status_tracker):
        """Share a Retry-After deadline across concurrent requests and retries."""
        while (remaining := self._retry_at - time.monotonic()) > 0:
            await asyncio.sleep(remaining)

    async def _fetch_response(self, request, session, status_tracker):
        try:
            self._output_limits(request.api_specific_request)
        except ValueError:
            request.attempts_left = 0
            raise
        async with session.post(
            self.url, headers={"Authorization": f"Bearer {self.api_key}"}, json=request.api_specific_request, timeout=self.config.request_timeout
        ) as response:
            self._update_limits(response.headers, status_tracker)
            if response.status in (429, 503):
                try:
                    delay = float(response.headers.get("Retry-After", ""))
                    if delay < 0 or not math.isfinite(delay):
                        raise ValueError
                except ValueError:
                    attempt = self.config.max_retries - request.attempts_left
                    delay = min(60, self.config.seconds_to_pause_on_rate_limit * 2 ** min(attempt, 6)) + random.random()
                self._retry_at = max(self._retry_at, time.monotonic() + delay)
                if response.status == 429:
                    status_tracker.num_rate_limit_errors += 1
                    status_tracker.time_of_last_rate_limit_error = time.time()
                    raise RateLimitError(f"Fireworks API error 429: {await response.text()}")
            if response.status != 200:
                # Only refund explicit rejections. A timeout may have consumed tokens.
                error = RequestRejectedError if response.status in (400, 401, 403, 404, 413, 422, 503) else RuntimeError
                raise error(f"Fireworks API error {response.status}: {await response.text()}")
            return await response.json()
