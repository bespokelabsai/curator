"""Base module for request processing functionality."""

import asyncio
import functools
import glob
import json
import os
import resource
import tempfile
import typing as t
from abc import ABC, abstractmethod
from math import ceil
from typing import TYPE_CHECKING, List, Optional

import aiofiles
import pyarrow
from datasets import Dataset
from pydantic import BaseModel, ValidationError

from bespokelabs.curator.constants import _CACHE_MSG, _INTERNAL_PROMPT_KEY
from bespokelabs.curator.cost import cost_processor_factory
from bespokelabs.curator.file_utilities import count_lines
from bespokelabs.curator.hf_card_template import HUGGINGFACE_CARD_TEMPLATE
from bespokelabs.curator.llm.prompt_formatter import PromptFormatter
from bespokelabs.curator.log import logger
from bespokelabs.curator.request_processor.config import BatchRequestProcessorConfig, RequestProcessorConfig
from bespokelabs.curator.request_processor.event_loop import run_in_event_loop
from bespokelabs.curator.types.generic_response import GenericResponse

if TYPE_CHECKING:
    from datasets import Dataset


class BaseRequestProcessor(ABC):
    """Base class for all request processors.

    Provides core functionality for processing requests through LLM APIs, including:
    - File descriptor limit management
    - Request file creation and caching
    - Response processing and dataset generation
    - Error handling and validation
    """

    def __init__(self, config: RequestProcessorConfig):
        """Initialize the request processor.

        Args:
            config: Configuration object containing processing parameters
        """
        # Increase the number of open file descriptors to avoid "Too many open files" errors
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        desired_limit = min(10_000_000, hard)
        logger.debug(f"Adjusting file descriptor limit from {soft} to {desired_limit} (hard limit: {hard})")
        resource.setrlimit(resource.RLIMIT_NOFILE, (desired_limit, hard))
        self._viewer_client = None
        self.config = config
        self._cost_processor = cost_processor_factory(config=self.config, backend=self.backend)
        self._is_cached_dataset = False

    @property
    @abstractmethod
    def backend(self) -> str:
        """Backend property."""
        return "base"

    @abstractmethod
    def validate_config(self):
        """Validate request processor configuration.

        Ensures that configuration parameters are set correctly.

        Raises:
            ValueError: If configuration parameters are invalid
        """
        pass

    @abstractmethod
    def requests_to_responses(self, generic_request_files: list[str]) -> None:
        """Process request files and generate responses.

        Args:
            generic_request_files: List of paths to request files to process
        """
        pass

    @property
    def viewer_client(self):
        """Return the viewer client for the request processor."""
        return self._viewer_client

    @viewer_client.setter
    def viewer_client(self, client):
        """Set the viewer client for the request processor."""
        self._viewer_client = client

    def check_structured_output_support(self) -> bool:
        """Check if the model supports structured output.

        Returns:
            bool: True if structured output is supported, False otherwise
        """
        return True

    def run(
        self,
        dataset: "Dataset",
        working_dir: str,
        parse_func_hash: str,
        prompt_formatter: PromptFormatter,
    ) -> "Dataset":
        """Uses the API to completing the specific map by calling the LLM.

        Args:
            dataset: Dataset that is being mapped over
            working_dir: Working directory to save files (requests.jsonl, responses.jsonl, dataset.arrow)
            parse_func_hash: Hash of the parse function for caching
            prompt_formatter: Formatter for generating prompts from dataset rows

        Returns:
            Dataset: Completed dataset with LLM responses

        Raises:
            ValueError: If model doesn't support structured output but it's requested
        """
        self.prompt_formatter = prompt_formatter
        self.working_dir = working_dir
        self.total_requests = len(dataset) if dataset is not None else 1

        # load from already completed dataset
        output_dataset = self.attempt_loading_cached_dataset(parse_func_hash)
        if output_dataset is not None:
            self._is_cached_dataset = True
            return output_dataset
        logger.info(f"Running {self.__class__.__name__} completions with model: {self.config.model}")

        self.validate_config()
        self.prompt_formatter = prompt_formatter
        if self.prompt_formatter.response_format:
            if not self.check_structured_output_support():
                raise ValueError(f"Model {self.config.model} does not support structured output, response_format: {self.prompt_formatter.response_format}")
        generic_request_files = self.create_request_files(dataset)

        self.requests_to_responses(generic_request_files)
        return self.create_dataset_files(parse_func_hash)

    def _verify_existing_request_files(self, dataset: Optional["Dataset"]) -> List[int]:
        """Verify integrity of the cache and identify files needing regeneration.

        Checks that each request file has associated metadata and correct number of rows.

        Args:
            dataset: The dataset to create requests from

        Returns:
            List of indices for request files that need to be regenerated
        """
        if isinstance(self.config, BatchRequestProcessorConfig) and dataset is not None:
            if self.config.batch_size == "auto":
                logger.warning("Batch size is set to auto, batch size is dynamically calculated, hence could not verify request files.")
                expected_num_files = len(glob.glob(os.path.join(self.working_dir, "requests_*.jsonl")))
                if expected_num_files == 0:
                    return [1]
            else:
                expected_num_files = ceil(len(dataset) / self.config.batch_size)
        else:
            expected_num_files = 1

        try:
            incomplete_files = []
            for i in range(expected_num_files):
                req_f = os.path.join(self.working_dir, f"requests_{i}.jsonl")
                meta_f = os.path.join(self.working_dir, f"metadata_{i}.json")

                if not os.path.exists(req_f):
                    incomplete_files.append(i)
                    continue

                if not os.path.exists(meta_f):
                    logger.warning(f"Cache missing metadata file {meta_f} for request file {req_f}")
                    incomplete_files.append(i)
                    continue

                num_jobs = self._count_file_lines(req_f)

                with open(meta_f, "r") as f:
                    metadata = json.load(f)

                expected_num_jobs = metadata["num_jobs"]
                if num_jobs != expected_num_jobs:
                    logger.warning(f"Request file {req_f} has {num_jobs} jobs, but metadata file {meta_f} has {expected_num_jobs} jobs")
                    incomplete_files.append(i)
            return incomplete_files

        except Exception as e:
            logger.warning(f"Cache verification failed due to {e} - regenerating all request files.")
            incomplete_files = list(range(expected_num_files))
            return incomplete_files

    @property
    def _multimodal_prompt_supported(self) -> bool:
        return False

    def create_request_files(self, dataset: Optional["Dataset"]) -> list[str]:
        """Creates request files if they don't exist or uses existing ones.

        Args:
            dataset: The dataset to be processed

        Returns:
            List of paths to the request files
        """
        os.makedirs(self.working_dir, exist_ok=True)
        request_files = glob.glob(os.path.join(self.working_dir, "requests_*.jsonl"))

        # By default use existing requests in working_dir
        incomplete_files = self._verify_existing_request_files(dataset)

        if len(incomplete_files) == 0:
            logger.info(f"Using cached requests. {_CACHE_MSG}")
            # count existing jobs in file and print first job
            with open(request_files[0], "r") as f:
                # Count lines and store first job
                first_job = None
                num_jobs = 0
                for i, line in enumerate(f):
                    if i == 0:
                        first_job = json.loads(line)
                    num_jobs = i + 1

                if num_jobs > 0:
                    logger.debug(
                        f"There are {num_jobs} existing requests in {request_files[0]}\n"
                        f"Example request in {request_files[0]}:\n{json.dumps(first_job, default=str, indent=2)}"
                    )
                    return request_files

        # Create new requests file
        logger.info(f"Preparing request file(s) in {self.working_dir}")
        request_file = os.path.join(self.working_dir, "requests_0.jsonl")
        request_files = [request_file]

        metadata_file = os.path.join(self.working_dir, "metadata_0.json")
        metadata_files = [metadata_file]

        if dataset is None:
            with open(request_file, "w") as f:
                generic_request = self.prompt_formatter.create_generic_request(dict(), 0)  # noqa: C408
                if generic_request.is_multimodal_prompt is True:
                    assert self._multimodal_prompt_supported, "Requested processor does not support multimodal prompts."

                generic_request.generation_params = self.config.generation_params
                f.write(json.dumps(generic_request.model_dump(), default=str) + "\n")

            metadata_dict = {"num_jobs": 1}
            with open(metadata_file, "w") as f:
                f.write(json.dumps(metadata_dict, indent=4) + "\n")
            return request_files

        if isinstance(self.config, BatchRequestProcessorConfig):
            batch_size = self.config.batch_size

            def _get_optimal_batch_size(start_idx: int) -> int:
                batch_size = self.max_requests_per_batch
                end_idx = min(start_idx + batch_size, len(dataset))
                current_dataset = dataset.select(range(start_idx, end_idx))
                batch_size_bytes = 0
                for idx, dataset_row in enumerate(current_dataset):
                    dataset_row_idx = idx + start_idx
                    request = self.prompt_formatter.create_generic_request(dataset_row, dataset_row_idx, False)
                    request_size = len(json.dumps(request.model_dump(), default=str).encode())
                    if batch_size_bytes + request_size >= self.max_bytes_per_batch:
                        batch_size = idx
                        break
                    else:
                        batch_size_bytes += request_size

                return batch_size

            if batch_size == "auto":

                async def create_all_request_files():
                    tasks = []
                    start_idx = 0
                    idx = 0
                    while True:
                        batch_size = _get_optimal_batch_size(start_idx)
                        request_file = os.path.join(self.working_dir, f"requests_{idx}.jsonl")
                        metadata_file = os.path.join(self.working_dir, f"metadata_{idx}.json")
                        tasks.append(self.acreate_request_file(dataset, request_file, metadata_file, start_idx=start_idx, batch_size=batch_size))
                        start_idx += batch_size
                        idx += 1
                        if start_idx >= len(dataset):
                            break
                    await asyncio.gather(*tasks)

            else:
                num_batches = ceil(len(dataset) / batch_size)
                request_files = [os.path.join(self.working_dir, f"requests_{i}.jsonl") for i in range(num_batches)]
                metadata_files = [os.path.join(self.working_dir, f"metadata_{i}.json") for i in range(num_batches)]

                async def create_all_request_files():
                    tasks = [
                        self.acreate_request_file(
                            dataset,
                            request_files[i],
                            metadata_files[i],
                            start_idx=i * batch_size,
                        )
                        for i in range(num_batches)
                        if i in incomplete_files
                    ]
                    await asyncio.gather(*tasks)

            run_in_event_loop(create_all_request_files())
        else:
            run_in_event_loop(self.acreate_request_file(dataset, request_file, metadata_file))

        return request_files

    async def acreate_request_file(
        self,
        dataset: "Dataset",
        request_file: str,
        metadata_file: str,
        start_idx: int = 0,
        batch_size: int = None,
    ) -> None:
        """Asynchronously create a request file and its metadata.

        Args:
            dataset: Dataset to create requests from
            request_file: Path to save request file
            metadata_file: Path to save metadata file
            start_idx: Starting index in dataset for this batch
            batch_size: Batch size to use for this request file
        """
        if isinstance(self.config, BatchRequestProcessorConfig):
            batch_size = batch_size or self.config.batch_size
            end_idx = min(start_idx + batch_size, len(dataset))
            dataset = dataset.select(range(start_idx, end_idx))
        else:
            end_idx = len(dataset)

        # Check if we need to vary generation_params per row
        generation_params_per_row = "generation_params" in dataset.column_names
        if self.prompt_formatter.generation_params and generation_params_per_row:
            logger.warning("Found both default and row-level generation_params. Collided keys will follow values in row-level config.")
        chunk_parts: list[str] = []
        chunk_size = 0
        write_chunk_size = 512 * 1024
        async with aiofiles.open(request_file, "w") as f:
            for idx, dataset_row in enumerate(dataset):
                dataset_row_idx = idx + start_idx
                # Get the generic request from the map function
                request = self.prompt_formatter.create_generic_request(dataset_row, dataset_row_idx, generation_params_per_row)
                try:
                    serialized = request.model_dump_json()
                except (TypeError, ValueError):
                    serialized = json.dumps(request.model_dump(), default=str)
                chunk_parts.append(serialized)
                chunk_size += len(serialized) + 1
                if chunk_size >= write_chunk_size:
                    await f.write("\n".join(chunk_parts) + "\n")
                    chunk_parts.clear()
                    chunk_size = 0

            if chunk_parts:
                await f.write("\n".join(chunk_parts) + "\n")

        num_requests = end_idx - start_idx
        metadata_dict = {"num_jobs": num_requests}
        async with aiofiles.open(metadata_file, "w") as f:
            await f.write(json.dumps(metadata_dict, indent=4) + "\n")

        logger.info(f"Wrote {num_requests} requests to {request_file}.")
        return batch_size

    def attempt_loading_cached_dataset(self, parse_func_hash: str) -> Optional["Dataset"]:
        """Attempt to load a cached dataset file.

        Args:
            parse_func_hash: Hash identifying the specific dataset

        Returns:
            Cached dataset if available and valid, None otherwise
        """
        dataset_file = os.path.join(self.working_dir, f"{parse_func_hash}.arrow")
        if os.path.exists(dataset_file):
            logger.debug(f"Loading dataset from {dataset_file}")
            try:
                logger.info(f"Using cached output dataset. {_CACHE_MSG}")
                return self._load_from_dataset_file(dataset_file)
            except pyarrow.lib.ArrowInvalid:
                os.remove(dataset_file)
                logger.warning(
                    f"Failed to load dataset from {dataset_file}, "
                    "which was likely corrupted by a failed previous run. "
                    "Deleted file and attempting to regenerate dataset from cached LLM responses."
                )

    def _process_response(self, data: GenericResponse) -> List | None:
        try:
            data.response_message = self.prompt_formatter.response_to_response_format(data.response_message)
        except (json.JSONDecodeError, ValidationError):
            logger.warning("Skipping response due to error parsing response message into response format")
            return

        # parse_func can return a single row or a list of rows
        responses = None
        if self.prompt_formatter.parse_func:
            try:
                if _INTERNAL_PROMPT_KEY in data.generic_request.original_row:
                    row = data.generic_request.original_row[_INTERNAL_PROMPT_KEY]
                else:
                    row = data.generic_request.original_row
                responses = self.prompt_formatter.parse_func(
                    row,
                    data.response_message,
                )
            except Exception as e:
                logger.warning(f"Skipping response due to error in `parse_func` :: {e}")
                return

            if not isinstance(responses, list):
                responses = [responses]
        else:
            # Convert response to dict before adding to dataset
            response_value = data.response_message
            if hasattr(response_value, "model_dump"):
                response_value = response_value.model_dump()
            elif hasattr(response_value, "__dict__"):
                response_value = response_value.__dict__
            responses = [{"response": response_value}]
        return responses

    def create_dataset_files(
        self,
        parse_func_hash: str,
    ) -> "Dataset":
        """Creates dataset from response files.

        Args:
            parse_func_hash: Hash identifying the dataset version

        Returns:
            Dataset containing processed responses

        Raises:
            ValueError: If no responses found or processing fails
        """
        responses_files = glob.glob(os.path.join(self.working_dir, "responses_*.jsonl"))
        if len(responses_files) == 0:
            raise ValueError(f"No responses files found in {self.working_dir}")

        error_help = (
            "Please check your `parse_func` is returning a valid row (dict) "
            "or list of rows (list of dicts) and re-run. "
            "Dataset will be regenerated from cached LLM responses."
        )

        # Process all response files
        total_responses_count = 0
        failed_responses_count = 0
        output_rows_count = 0
        successful_indices = set()
        error_sample = []
        dataset_file = os.path.join(self.working_dir, f"{parse_func_hash}.arrow")
        from datasets.arrow_writer import ArrowWriter

        # Only publish a finalized, validated dataset. Interrupted builds must not
        # leave a loadable partial file at the cache path. Staging beside the cache
        # keeps os.replace on the same filesystem for an atomic publication.
        with tempfile.TemporaryDirectory(dir=self.working_dir, prefix=".curator-dataset-") as staging_dir:
            staged_dataset_file = os.path.join(staging_dir, "dataset.arrow")
            with ArrowWriter(path=staged_dataset_file) as writer:
                for responses_file in responses_files:
                    with open(responses_file, "r") as f_in:
                        for generic_response_string in f_in:
                            total_responses_count += 1
                            response = GenericResponse.model_validate_json(generic_response_string)

                            if response.response_errors is not None:
                                failed_responses_count += 1
                                if len(error_sample) < 10:
                                    error_sample.append(str(response.response_errors))
                                continue

                            # TODO: Find a way to not process responses that have already been processed
                            # We cannot just check if parsed_response_message is not None because it could be from cached previous run
                            # response.
                            response.parsed_response_message = self._process_response(response)
                            if response.parsed_response_message is None:
                                failed_responses_count += 1
                                continue

                            for row in response.parsed_response_message:
                                if isinstance(row, BaseModel):
                                    row = row.model_dump()

                                if not isinstance(row, dict):
                                    raise ValueError(
                                        f"Got invalid row {row} of type {type(row)} from `parse_func`. This should be type <class 'dict'>. {error_help}"
                                    )
                                if not row:
                                    raise ValueError(f"Got empty row {row} from `parse_func`. {error_help}")
                                # Add the original row index to the row so that we can sort by it later.
                                row["__original_row_idx"] = response.generic_request.original_row_idx
                                writer.write(row)
                                output_rows_count += 1

                            # An empty list intentionally filters a successful response.
                            successful_indices.add(response.generic_request.original_row_idx)

                logger.info(f"Read {total_responses_count} responses.")
                error_sample_str = "\n".join(error_sample)
                error_sample_msg = f"Sample of the first {len(error_sample)} errors encountered: \n {error_sample_str}"
                if failed_responses_count == total_responses_count:
                    writer.write({"error": "All requests failed"})
                    writer.finalize()
                    raise ValueError(f"All requests failed. {error_sample_msg}")
                else:
                    logger.info("Finalizing writer")
                    if output_rows_count == 0:
                        # No output rows means Arrow cannot infer a schema. Keep
                        # the internal sort column until the empty dataset loads.
                        writer.write_table(pyarrow.table({"__original_row_idx": pyarrow.array([], type=pyarrow.int64())}))
                    writer.finalize()

                if failed_responses_count > 0:
                    logger.warning(f"{failed_responses_count} requests failed.")
                    if self.config.require_all_responses:
                        raise ValueError(f"Some requests failed and require_all_responses is True. {error_sample_msg}")
                # Create a file with all failed requests
                logger.info("Creating a file with all failed requests")
                failed_requests_file = os.path.join(self.working_dir, "failed_requests.jsonl")

                # Get all request files
                request_files = glob.glob(os.path.join(self.working_dir, "requests_*.jsonl"))

                # Write requests whose responses failed or are missing, excluding intentional filters.
                with open(failed_requests_file, "w") as failed_file:
                    for request_file in request_files:
                        with open(request_file, "r") as f:
                            for line in f:
                                try:
                                    request_data = json.loads(line.strip())
                                    original_idx = request_data.get("original_row_idx")
                                    if original_idx is not None and original_idx not in successful_indices:
                                        failed_file.write(line)
                                except json.JSONDecodeError:
                                    continue

                logger.info(f"Created file with failed requests at {failed_requests_file}")

                # number of responses matches number of requests
                request_files = glob.glob(os.path.join(self.working_dir, "requests_*.jsonl"))
                n_requests = 0
                for request_file in request_files:
                    n_requests += count_lines(request_file)

                if n_requests != total_responses_count:
                    logger.warning(
                        f"{n_requests - total_responses_count} requests do not have responses. "
                        f"n_requests is {n_requests} and n_responses is {total_responses_count}"
                    )
                    if self.config.require_all_responses:
                        raise ValueError("Some requests do not have responses and require_all_responses is True.")

            os.replace(staged_dataset_file, dataset_file)

        return self._load_from_dataset_file(dataset_file)

    def _load_from_dataset_file(self, dataset_file: str) -> "Dataset":
        from datasets import Dataset

        d = Dataset.from_file(dataset_file)
        d = d.sort("__original_row_idx")
        d = d.remove_columns("__original_row_idx")

        push_to_hub = functools.partial(BaseRequestProcessor.push_to_hub, dataset=d, _push_to_hub=d.push_to_hub)
        d.push_to_hub = push_to_hub

        return d

    @staticmethod
    def push_to_hub(repo_id: str, dataset=None, _push_to_hub=None, **kwargs):
        """Push the dataset to the hub and create a dataset card."""
        from huggingface_hub import DatasetCard

        _push_to_hub(repo_id, **kwargs)
        card = DatasetCard(
            HUGGINGFACE_CARD_TEMPLATE.format(
                dataset_name=repo_id.split("/")[-1],
                repo_id=repo_id,
                sample=json.dumps(dataset[0], indent=4),
            )
        )
        card.push_to_hub(repo_id)

    def _get_validated_response(self, line: str) -> tuple[GenericResponse | None, bool]:
        """Check if a response is valid or has errors.

        Args:
            line: The line to process into a GenericResponse.

        Returns:
            response: The response if it is valid, None otherwise.
            is_valid: True if the response is valid, False otherwise.
        """
        response = None
        try:
            response = GenericResponse.model_validate_json(line)
            row_id = response.generic_request.original_row_idx
            if response.response_errors:
                logger.debug(f"Request {row_id} previously failed due to errors: {response.response_errors}, removing from output and will retry")
                return None, False
            if response.response_message is None:
                logger.debug(f"Request {row_id} previously failed due to no response. Removing from output and will retry.")
                return None, False
        except (json.JSONDecodeError, ValidationError):
            logger.warning(f"Skipping response due to error parsing line: {line}")
            return None, False

        return response, True

    @staticmethod
    def _count_file_lines(filepath: str, chunk_size: int = 1024 * 1024) -> int:
        """Count lines in a file using fixed-size binary chunks."""
        total_bytes = 0
        newline_count = 0
        last_byte = None
        with open(filepath, "rb") as f:
            while chunk := f.read(chunk_size):
                total_bytes += len(chunk)
                newline_count += chunk.count(b"\n")
                last_byte = chunk[-1]
        if total_bytes == 0:
            return 0
        return newline_count if last_byte == 10 else newline_count + 1

    @staticmethod
    def _validate_response_line_fast(raw_line: bytes) -> tuple[bool, int | None, int]:
        """Validate a serialized GenericResponse JSONL line without constructing full Pydantic models."""
        if not raw_line.strip():
            return False, None, 0
        try:
            payload = json.loads(raw_line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return False, None, 0

        if not isinstance(payload, dict):
            return False, None, 0

        if (
            "response_message" not in payload
            or "response_errors" not in payload
            or "raw_response" not in payload
            or "generic_request" not in payload
            or "created_at" not in payload
            or "finished_at" not in payload
        ):
            return False, None, 0

        raw_response = payload["raw_response"]
        if raw_response is not None and not isinstance(raw_response, dict):
            return False, None, 0

        response_errors = payload["response_errors"]
        if response_errors is not None and not isinstance(response_errors, list):
            return False, None, 0

        for ts_field in ("created_at", "finished_at"):
            ts = payload[ts_field]
            if not isinstance(ts, str) and (isinstance(ts, bool) or not isinstance(ts, (int, float))):
                return False, None, 0

        generic_request = payload["generic_request"]
        if not isinstance(generic_request, dict):
            return False, None, 0

        if (
            not isinstance(generic_request.get("model"), str)
            or not isinstance(generic_request.get("messages"), list)
            or not isinstance(generic_request.get("original_row"), dict)
        ):
            return False, None, 0

        row_id = generic_request.get("original_row_idx")
        if isinstance(row_id, bool) or not isinstance(row_id, int):
            return False, None, 0

        parsed = payload.get("parsed_response_message")
        if parsed is not None and not isinstance(parsed, list):
            return False, None, 0

        if response_errors or payload["response_message"] is None:
            return False, None, 0

        return True, row_id, len(parsed) if parsed else 0

    @staticmethod
    def _copy_prefix_bytes(src_path: str, dst_file, num_bytes: int, chunk_size: int = 1024 * 1024) -> None:
        """Copy the leading num_bytes from src_path into an open binary dst_file."""
        if num_bytes <= 0:
            return
        with open(src_path, "rb") as prefix_file:
            remaining = num_bytes
            while remaining > 0:
                chunk = prefix_file.read(min(chunk_size, remaining))
                if not chunk:
                    break
                dst_file.write(chunk)
                remaining -= len(chunk)

    def validate_existing_response_file(self, response_file: str) -> t.Union[set[int], int]:
        """Parse an existing response file to identify completed requests and removes failed requests.

        Args:
            response_file: Path to the response file to parse

        Returns:
            set[int]: Set of completed request IDs that were already successfully processed
            int: Number of completed parsed responses
        """
        if not os.path.exists(response_file):
            return set(), 0

        completed_request_ids = set()
        failed_request_ids = set()
        completed_parsed_responses = 0
        parsing_error_responses = 0
        logger.info(f"Resuming progress by reading existing file: {response_file}")
        logger.debug(f"Removing all failed requests from {response_file} so they can be retried")
        temp_filepath = response_file + ".temp"

        use_fast_path = type(self)._get_validated_response is BaseRequestProcessor._get_validated_response
        needs_rewrite = False
        output_file = None
        io_chunk_size = 1024 * 1024
        try:
            with open(response_file, "rb") as input_file:
                line_offset = 0
                while raw_line := input_file.readline():
                    next_offset = line_offset + len(raw_line)
                    if use_fast_path:
                        is_valid, row_id, parsed_count = self._validate_response_line_fast(raw_line)
                        if is_valid:
                            completed_request_ids.add(row_id)
                            completed_parsed_responses += parsed_count
                            if output_file is not None:
                                output_file.write(raw_line)
                        else:
                            parsing_error_responses += 1
                            needs_rewrite = True
                    else:
                        line = raw_line.decode("utf-8", errors="replace")
                        response, is_valid = self._get_validated_response(line)
                        if not response:
                            parsing_error_responses += 1
                            needs_rewrite = True
                        else:
                            row_id = response.generic_request.original_row_idx
                            if response.parsed_response_message:
                                completed_parsed_responses += len(response.parsed_response_message)
                            if is_valid:
                                completed_request_ids.add(row_id)
                                if output_file is not None:
                                    output_file.write(raw_line)
                            else:
                                failed_request_ids.add(row_id)
                                needs_rewrite = True

                    if needs_rewrite and output_file is None:
                        output_file = open(temp_filepath, "wb", buffering=io_chunk_size)
                        self._copy_prefix_bytes(response_file, output_file, line_offset, io_chunk_size)
                    line_offset = next_offset

            if needs_rewrite and output_file is not None:
                output_file.close()
                output_file = None
                os.replace(temp_filepath, response_file)
        finally:
            if output_file is not None:
                output_file.close()
                if os.path.exists(temp_filepath):
                    os.remove(temp_filepath)

        logger.info(
            f"Found {len(completed_request_ids)} successful requests and {len(failed_request_ids)} "
            f"previously failed requests and {parsing_error_responses} parsing errors in {response_file}"
        )

        return completed_request_ids, completed_parsed_responses

    def read_metadata_file(self, request_file: str) -> int:
        """Read the number of jobs from the metadata file.

        Args:
            request_file: Path to the request file to get metadata for

        Returns:
            int: Number of total batch requests

        Raises:
            ValueError: If metadata file is missing or invalid
        """
        metadata_file = request_file.replace("requests_", "metadata_").replace(".jsonl", ".json")

        if not os.path.exists(metadata_file):
            raise ValueError(f"Metadata file not found: {metadata_file}")

        try:
            with open(metadata_file, "r") as f:
                metadata = json.load(f)
                return metadata
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in metadata file: {metadata_file}. Delete cache directory 'rm -rf {self.working_dir}' and try again.") from e
