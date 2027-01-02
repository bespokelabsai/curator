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

                with open(req_f, "r") as f:
                    data = f.read()
                num_jobs = len(data.splitlines())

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
        async with aiofiles.open(request_file, "w") as f:
            for idx, dataset_row in enumerate(dataset):
                dataset_row_idx = idx + start_idx
                # Get the generic request from the map function
                request = self.prompt_formatter.create_generic_request(dataset_row, dataset_row_idx, generation_params_per_row)
                await f.write(json.dumps(request.model_dump(), default=str) + "\n")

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
        use_fast_response_path = type(self)._process_response is BaseRequestProcessor._process_response
        write_batch_size = 4096
        with tempfile.TemporaryDirectory(dir=self.working_dir, prefix=".curator-dataset-") as staging_dir:
            staged_dataset_file = os.path.join(staging_dir, "dataset.arrow")
            with ArrowWriter(path=staged_dataset_file) as writer:
                row_batch: list[dict] = []
                for responses_file in responses_files:
                    if use_fast_response_path:
                        record_iter = self._iter_response_records_fast(responses_file)
                        for original_row_idx, original_row, response_message, response_errors in record_iter:
                            total_responses_count += 1

                            if response_errors is not None:
                                failed_responses_count += 1
                                if len(error_sample) < 10:
                                    error_sample.append(str(response_errors))
                                continue

                            parsed_rows = self._process_response_fields(original_row, response_message)
                            if parsed_rows is None:
                                failed_responses_count += 1
                                continue

                            for row in parsed_rows:
                                if isinstance(row, BaseModel):
                                    row = row.model_dump()

                                if not isinstance(row, dict):
                                    raise ValueError(
                                        f"Got invalid row {row} of type {type(row)} from `parse_func`. This should be type <class 'dict'>. {error_help}"
                                    )
                                if not row:
                                    raise ValueError(f"Got empty row {row} from `parse_func`. {error_help}")
                                # Add the original row index to the row so that we can sort by it later.
                                row["__original_row_idx"] = original_row_idx
                                row_batch.append(row)
                                output_rows_count += 1

                            if len(row_batch) >= write_batch_size:
                                writer.write_table(pyarrow.Table.from_pylist(row_batch))
                                row_batch.clear()

                            # An empty list intentionally filters a successful response.
                            successful_indices.add(original_row_idx)
                    else:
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
                                    row_batch.append(row)
                                    output_rows_count += 1

                                if len(row_batch) >= write_batch_size:
                                    writer.write_table(pyarrow.Table.from_pylist(row_batch))
                                    row_batch.clear()

                                # An empty list intentionally filters a successful response.
                                successful_indices.add(response.generic_request.original_row_idx)

                if row_batch:
                    writer.write_table(pyarrow.Table.from_pylist(row_batch))
                    row_batch.clear()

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
                n_requests = sum(count_lines(request_file) for request_file in request_files)

                # Skip scanning request lines when every request completed without errors.
                if failed_responses_count == 0 and n_requests == len(successful_indices):
                    open(failed_requests_file, "wb").close()
                else:
                    self._write_failed_requests_and_count(request_files, successful_indices, failed_requests_file)

                logger.info(f"Created file with failed requests at {failed_requests_file}")

                # number of responses matches number of requests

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

        with open(response_file, "r") as input_file, open(temp_filepath, "w") as output_file:
            for line in input_file:
                response, is_valid = self._get_validated_response(line)
                if not response:
                    parsing_error_responses += 1
                    continue
                row_id = response.generic_request.original_row_idx
                if response.parsed_response_message:
                    completed_parsed_responses += len(response.parsed_response_message)
                if is_valid:
                    completed_request_ids.add(row_id)
                    output_file.write(line)
                else:
                    failed_request_ids.add(row_id)

        logger.info(
            f"Found {len(completed_request_ids)} successful requests and {len(failed_request_ids)} "
            f"previously failed requests and {parsing_error_responses} parsing errors in {response_file}"
        )
        os.replace(temp_filepath, response_file)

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

    def _process_response_fields(self, original_row: dict, response_message: t.Any) -> list | None:
        """Parse response fields directly using the same logic as _process_response without Pydantic model churn."""
        try:
            parsed_message = self.prompt_formatter.response_to_response_format(response_message)
        except (json.JSONDecodeError, ValidationError):
            logger.warning("Skipping response due to error parsing response message into response format")
            return None

        if self.prompt_formatter.parse_func:
            try:
                if _INTERNAL_PROMPT_KEY in original_row:
                    row = original_row[_INTERNAL_PROMPT_KEY]
                else:
                    row = original_row
                responses = self.prompt_formatter.parse_func(row, parsed_message)
            except Exception as e:
                logger.warning(f"Skipping response due to error in `parse_func` :: {e}")
                return None

            if not isinstance(responses, list):
                responses = [responses]
        else:
            response_value = parsed_message
            if hasattr(response_value, "model_dump"):
                response_value = response_value.model_dump()
            elif hasattr(response_value, "__dict__"):
                response_value = response_value.__dict__
            responses = [{"response": response_value}]
        return responses

    @staticmethod
    def _decode_response_dict_fast(raw_line: bytes | str) -> tuple[int, dict, t.Any, list | None]:
        """Decode a single GenericResponse JSONL line via stdlib json with exact Pydantic ValidationError fallback."""
        try:
            payload = json.loads(raw_line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            response = GenericResponse.model_validate_json(raw_line)
            return (
                response.generic_request.original_row_idx,
                response.generic_request.original_row,
                response.response_message,
                response.response_errors,
            )

        if not isinstance(payload, dict) or not (
            "response_message" in payload
            and "response_errors" in payload
            and "raw_response" in payload
            and "generic_request" in payload
            and "created_at" in payload
            and "finished_at" in payload
        ):
            response = GenericResponse.model_validate_json(raw_line)
            return (
                response.generic_request.original_row_idx,
                response.generic_request.original_row,
                response.response_message,
                response.response_errors,
            )

        generic_request = payload["generic_request"]
        response_errors = payload["response_errors"]
        if (
            not isinstance(generic_request, dict)
            or not isinstance(generic_request.get("original_row"), dict)
            or (response_errors is not None and not isinstance(response_errors, list))
        ):
            response = GenericResponse.model_validate_json(raw_line)
            return (
                response.generic_request.original_row_idx,
                response.generic_request.original_row,
                response.response_message,
                response.response_errors,
            )

        row_idx = generic_request.get("original_row_idx")
        if isinstance(row_idx, bool) or not isinstance(row_idx, int):
            response = GenericResponse.model_validate_json(raw_line)
            return (
                response.generic_request.original_row_idx,
                response.generic_request.original_row,
                response.response_message,
                response.response_errors,
            )

        return row_idx, generic_request["original_row"], payload["response_message"], response_errors

    @staticmethod
    def _infer_arrow_type_from_samples(samples: list[t.Any]) -> pyarrow.DataType | None:
        """Infer a PyArrow type from up to N sampled JSON values, returning None if heterogeneous or unsupported."""
        inferred: pyarrow.DataType | None = None
        for value in samples:
            if value is None:
                continue
            if isinstance(value, bool):
                candidate = pyarrow.bool_()
            elif isinstance(value, int):
                candidate = pyarrow.int64()
            elif isinstance(value, float):
                candidate = pyarrow.float64()
            elif isinstance(value, str):
                candidate = pyarrow.string()
            else:
                return None
            if inferred is None:
                inferred = candidate
            elif inferred != candidate:
                if {inferred, candidate} == {pyarrow.int64(), pyarrow.float64()}:
                    inferred = pyarrow.float64()
                else:
                    return None
        return inferred if inferred is not None else pyarrow.null()

    @classmethod
    def _infer_response_arrow_schema(cls, sample_payloads: list[dict]) -> pyarrow.Schema | None:
        """Infer an explicit PyArrow schema covering only fields needed by create_dataset_files."""
        row_field_samples: dict[str, list[t.Any]] = {}
        for payload in sample_payloads:
            msg = payload.get("response_message")
            if msg is not None and not isinstance(msg, str):
                return None
            errs = payload.get("response_errors")
            if errs is not None and (not isinstance(errs, list) or not all(isinstance(e, str) for e in errs)):
                return None
            gr = payload.get("generic_request")
            if not isinstance(gr, dict):
                return None
            orig = gr.get("original_row")
            if not isinstance(orig, dict):
                return None
            for k, v in orig.items():
                row_field_samples.setdefault(k, []).append(v)

        orig_fields = []
        for k, samples in row_field_samples.items():
            arrow_type = cls._infer_arrow_type_from_samples(samples)
            if arrow_type is None:
                return None
            orig_fields.append(pyarrow.field(k, arrow_type, nullable=True))

        orig_struct = pyarrow.struct(orig_fields) if orig_fields else pyarrow.struct([])
        return pyarrow.schema(
            [
                pyarrow.field("response_message", pyarrow.string(), nullable=True),
                pyarrow.field("response_errors", pyarrow.list_(pyarrow.string()), nullable=True),
                pyarrow.field("created_at", pyarrow.string(), nullable=True),
                pyarrow.field("finished_at", pyarrow.string(), nullable=True),
                pyarrow.field(
                    "generic_request",
                    pyarrow.struct(
                        [
                            pyarrow.field("original_row", orig_struct, nullable=False),
                            pyarrow.field("original_row_idx", pyarrow.int64(), nullable=False),
                        ]
                    ),
                    nullable=False,
                ),
            ]
        )

    @classmethod
    def _iter_response_lines_direct(cls, responses_file: str, skip_lines: int = 0) -> t.Iterator[tuple[int, dict, t.Any, list | None]]:
        """Stream response records line-by-line using stdlib json with exact Pydantic fallback."""
        loads = json.loads
        decode_fallback = GenericResponse.model_validate_json
        with open(responses_file, "rb") as f_in:
            for _ in range(skip_lines):
                if not f_in.readline():
                    return
            for raw_line in f_in:
                try:
                    payload = loads(raw_line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    response = decode_fallback(raw_line)
                    yield (
                        response.generic_request.original_row_idx,
                        response.generic_request.original_row,
                        response.response_message,
                        response.response_errors,
                    )
                    continue

                if (
                    isinstance(payload, dict)
                    and "response_message" in payload
                    and "response_errors" in payload
                    and "raw_response" in payload
                    and "generic_request" in payload
                    and "created_at" in payload
                    and "finished_at" in payload
                ):
                    gr = payload["generic_request"]
                    errs = payload["response_errors"]
                    if isinstance(gr, dict):
                        orig_row = gr.get("original_row")
                        row_idx = gr.get("original_row_idx")
                        if (
                            isinstance(orig_row, dict)
                            and not isinstance(row_idx, bool)
                            and isinstance(row_idx, int)
                            and (errs is None or isinstance(errs, list))
                        ):
                            yield row_idx, orig_row, payload["response_message"], errs
                            continue

                response = decode_fallback(raw_line)
                yield (
                    response.generic_request.original_row_idx,
                    response.generic_request.original_row,
                    response.response_message,
                    response.response_errors,
                )

    def _iter_response_records_fast(self, responses_file: str) -> t.Iterator[tuple[int, dict, t.Any, list | None]]:
        """Yield (row_idx, original_row, response_message, response_errors) using multi-threaded Arrow JSON streaming for large files."""
        threshold_bytes = 1024 * 1024
        try:
            if os.path.getsize(responses_file) < threshold_bytes:
                yield from self._iter_response_lines_direct(responses_file)
                return
        except OSError:
            yield from self._iter_response_lines_direct(responses_file)
            return

        sample_payloads: list[dict] = []
        sample_end_offset = 0
        can_use_arrow_json = True
        with open(responses_file, "rb") as probe_f:
            for _ in range(32):
                raw_line = probe_f.readline()
                if not raw_line:
                    break
                try:
                    payload = json.loads(raw_line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    can_use_arrow_json = False
                    break
                if not isinstance(payload, dict) or "raw_response" not in payload:
                    can_use_arrow_json = False
                    break
                gr = payload.get("generic_request")
                if not isinstance(gr, dict) or isinstance(gr.get("original_row_idx"), bool) or not isinstance(gr.get("original_row_idx"), int):
                    can_use_arrow_json = False
                    break
                sample_payloads.append(payload)
                sample_end_offset = probe_f.tell()

        if not can_use_arrow_json or not sample_payloads:
            yield from self._iter_response_lines_direct(responses_file)
            return

        arrow_schema = self._infer_response_arrow_schema(sample_payloads)
        if arrow_schema is None:
            yield from self._iter_response_lines_direct(responses_file)
            return

        rows_yielded = 0
        for payload in sample_payloads:
            gr = payload["generic_request"]
            rows_yielded += 1
            yield gr["original_row_idx"], gr["original_row"], payload.get("response_message"), payload.get("response_errors")

        if rows_yielded < len(sample_payloads) or sample_end_offset == 0:
            return

        import pyarrow.json as paj

        need_fallback = False
        try:
            with open(responses_file, "rb") as stream_f:
                stream_f.seek(sample_end_offset)
                if not stream_f.peek(1):
                    return
                msg_idx = arrow_schema.get_field_index("response_message")
                err_idx = arrow_schema.get_field_index("response_errors")
                gr_idx = arrow_schema.get_field_index("generic_request")
                reader = paj.open_json(
                    pyarrow.PythonFile(stream_f, mode="r"),
                    read_options=paj.ReadOptions(use_threads=True, block_size=4 * 1024 * 1024),
                    parse_options=paj.ParseOptions(explicit_schema=arrow_schema, unexpected_field_behavior="ignore"),
                )
                for batch in reader:
                    if batch.num_rows == 0:
                        continue
                    gr_col = batch.column(gr_idx)
                    if gr_col.null_count > 0 or not pyarrow.types.is_struct(gr_col.type):
                        need_fallback = True
                        break
                    orig_row_col = gr_col.field("original_row")
                    orig_idx_col = gr_col.field("original_row_idx")
                    if orig_row_col.null_count > 0 or orig_idx_col.null_count > 0:
                        need_fallback = True
                        break
                    msgs = batch.column(msg_idx).to_pylist()
                    errs = batch.column(err_idx).to_pylist()
                    orig_rows = orig_row_col.to_pylist()
                    orig_idxs = orig_idx_col.to_pylist()
                    for orig_idx, orig_row, msg, err in zip(orig_idxs, orig_rows, msgs, errs):
                        rows_yielded += 1
                        yield orig_idx, orig_row, msg, err
        except pyarrow.ArrowException:
            need_fallback = True

        if need_fallback:
            yield from self._iter_response_lines_direct(responses_file, skip_lines=rows_yielded)

    @staticmethod
    def _write_failed_requests_and_count(
        request_files: list[str],
        successful_indices: set[int],
        failed_requests_file: str,
    ) -> int:
        """Count total request lines and write failed/missing requests in a single pass."""
        n_requests = 0
        failed_out = None
        key = b'"original_row_idx"'
        loads = json.loads
        tail_window = 256
        try:
            for request_file in request_files:
                with open(request_file, "rb") as f:
                    for raw in f:
                        n_requests += 1
                        raw_len = len(raw)
                        search_start = raw_len - tail_window if raw_len > tail_window else 0
                        pos = raw.rfind(key, search_start)
                        if pos != -1:
                            # Fast path: GenericRequest serializes original_row_idx as an integer
                            # immediately followed by ,"generation_params": or ,"is_multimodal_prompt": or }.
                            j = pos + len(key)
                            n = raw_len
                            while j < n and raw[j] in (32, 9):
                                j += 1
                            if j < n and raw[j] == 58:  # ':'
                                j += 1
                                while j < n and raw[j] in (32, 9):
                                    j += 1
                                num_start = j
                                if j < n and raw[j] == 45:  # '-'
                                    j += 1
                                digit_start = j
                                while j < n and 48 <= raw[j] <= 57:
                                    j += 1
                                if j > digit_start:
                                    # Verify top-level position after original_row_idx value
                                    if j < n and raw[j] == 44:  # ','
                                        suffix = raw[j : j + 26]
                                        if suffix.startswith(b',"generation_params":') or suffix.startswith(b',"is_multimodal_prompt":'):
                                            idx_val = int(raw[num_start:j])
                                            if idx_val in successful_indices:
                                                continue
                                    elif (
                                        j < n
                                        and raw[j] == 125
                                        and (j + 1 == n or (j + 2 == n and raw[j + 1] == 10) or (j + 3 == n and raw[j + 1] == 13 and raw[j + 2] == 10))
                                    ):
                                        idx_val = int(raw[num_start:j])
                                        if idx_val in successful_indices:
                                            continue

                        try:
                            request_data = loads(raw)
                        except (json.JSONDecodeError, UnicodeDecodeError):
                            continue
                        if isinstance(request_data, dict):
                            original_idx = request_data.get("original_row_idx")
                            if original_idx is not None and original_idx not in successful_indices:
                                if failed_out is None:
                                    failed_out = open(failed_requests_file, "wb")
                                failed_out.write(raw)

            if failed_out is None:
                open(failed_requests_file, "wb").close()
        finally:
            if failed_out is not None:
                failed_out.close()

        return n_requests
