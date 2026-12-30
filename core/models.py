from datetime import datetime
from typing import Any, Dict, Optional

import json

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.artifacts import ToolArtifact
from core.protocol.enums import AsyncJobStatus


TOOL_RESULT_MARKER = "<tool_result_json>"

class ToolSerializableModel(BaseModel):
    """Base model for tool payloads that need summary + JSON output."""

    display: str | None = None
    error_code: str | None = None
    error_details: dict[str, Any] | None = None
    artifacts: tuple[ToolArtifact, ...] = Field(default_factory=tuple)

    @staticmethod
    def _default_display_from_payload(payload: dict[str, Any], summary: str) -> str:
        data = payload.get("data")
        data_dict = data if isinstance(data, dict) else {}

        entries = payload.get("entries")
        if not isinstance(entries, list):
            entries = data_dict.get("entries")
        if isinstance(entries, list):
            path = str(payload.get("path", "") or data_dict.get("path", "") or ".")
            if not entries:
                return f"No files found under {path}."
            lines = "\n".join(f"- {entry}" for entry in entries)
            return f"Files under {path}:\n{lines}"

        content = payload.get("content")
        if not isinstance(content, str):
            content = data_dict.get("content")
        if isinstance(content, str):
            path_label = str(payload.get("path", "") or data_dict.get("path", "") or "file")
            return f"Contents of {path_label}:\n{content}"

        if {"prompt_tokens", "completion_tokens", "total_tokens"}.issubset(data_dict.keys()):
            prompt = data_dict.get("prompt_tokens", 0)
            completion = data_dict.get("completion_tokens", 0)
            total = data_dict.get("total_tokens", 0)
            return f"Token usage: {prompt} prompt tokens, {completion} completion tokens ({total} total)"

        if "formatted" in data_dict:
            return f"The current time is: {data_dict.get('formatted', '')}"

        if {"model", "context_window", "workspace"}.issubset(data_dict.keys()):
            model = data_dict.get("model", "unknown")
            context = data_dict.get("context_window", "unknown")
            workspace = data_dict.get("workspace", "unknown")
            return f"Agent info: Model={model}, Context window={context}, Workspace={workspace}"

        if summary and data is not None:
            if isinstance(data, str):
                return f"{summary}\nData: {data}"
            if isinstance(data, (dict, list)):
                return f"{summary}\nData:\n{json.dumps(data, indent=2, ensure_ascii=True)}"
        return summary

    def to_tool_output(self) -> str:
        summary = getattr(self, "message", self.__class__.__name__)
        payload = self.model_dump(mode="json")
        if not isinstance(payload.get("display"), str) or not str(payload.get("display") or "").strip():
            payload["display"] = self._default_display_from_payload(payload, str(summary))
        return f"{summary}\n{TOOL_RESULT_MARKER}\n{json.dumps(payload, ensure_ascii=True)}"


class TokenUsage(BaseModel):
    """Validated token usage values from an LLM response."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    @classmethod
    def from_response_metadata(cls, metadata: dict | None) -> "TokenUsage":
        metadata = metadata or {}
        prompt_tokens = int(metadata.get("prompt_eval_count") or metadata.get("prompt_tokens") or 0)
        completion_tokens = int(metadata.get("eval_count") or metadata.get("completion_tokens") or 0)
        return cls(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )


class CurrentTimeRequest(BaseModel):
    """Read the clock, optionally measuring elapsed time from an explicit offset."""

    model_config = ConfigDict(extra="forbid", strict=True)

    format: str = Field(default="%Y-%m-%d %H:%M:%S", description="Optional strftime display format.")
    reference_time: str | None = Field(
        default=None, description="ISO-8601 datetime with an explicit UTC offset (or Z); never infer a timezone.",
    )


class NexFolioMEventsRequest(BaseModel):
    """Optional filters supported by the local NexFolioM events endpoint."""

    model_config = ConfigDict(extra="forbid", strict=True)

    accountId: int | None = Field(
        default=None, ge=1, le=9007199254740991,
        description="Filter by positive NexFolioM account ID.",
    )
    from_: str | None = Field(default=None, alias="from", description="Inclusive start filter accepted by the API.")
    to: str | None = Field(default=None, description="End filter accepted by the API.")


class WriteFileRequest(BaseModel):
    """Validated arguments for the write_file tool."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    content: str
    overwrite: bool = True


MAX_WEB_FETCH_CHARS = 200_000


class WebFetchRequest(BaseModel):
    """Bounded single-page observation; no search or continuation arguments."""

    model_config = ConfigDict(extra="forbid", strict=True)

    url: str = Field(min_length=1, max_length=8192, description="Known public HTTP/HTTPS page URL.")
    max_chars: int = Field(
        default=50_000, ge=1, le=MAX_WEB_FETCH_CHARS,
        description="Maximum extracted text characters; excess text is explicitly truncated.",
    )


class RenderedWebFetchRequest(WebFetchRequest):
    """Independent rendered observation; retains strict public URL input shape."""


class SourceListRequest(BaseModel):
    """List saved baselines in the runtime-owned store."""

    model_config = ConfigDict(extra="forbid", strict=True)


class SourceUrlRequest(BaseModel):
    """Known-source identity only; storage and transport remain runtime-owned."""

    model_config = ConfigDict(extra="forbid", strict=True)

    url: str = Field(min_length=1, max_length=8192, description="Known public HTTP/HTTPS page URL.")


class WriteFileResult(ToolSerializableModel):
    """Structured write_file tool output."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    message: str
    path: str
    characters_written: int = Field(default=0, ge=0)


class ApplyPatchRequest(BaseModel):
    """Exact replacement arguments; never coerce counts or normalize text."""

    model_config = ConfigDict(extra="forbid", strict=True)

    path: str = Field(min_length=1, description="Existing UTF-8 text file inside the workspace.")
    old_text: str = Field(min_length=1, description="Exact text to replace, including whitespace.")
    new_text: str = Field(description="Literal replacement text; empty text deletes the match.")
    expected_occurrences: int = Field(
        default=1, ge=1, description="Required exact, non-overlapping match count; mismatch makes no edit.",
    )


class AsyncToolResult(ToolSerializableModel):
    """Tool result base that validates optional provider async-job evidence."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    message: str
    data: dict[str, Any] | list[Any] | str | None = None
    is_async_job: bool = False
    async_job_id: str | None = None
    async_job_status: AsyncJobStatus | None = None
    async_terminal: bool = False
    async_observed_at_utc: datetime | None = None

    @model_validator(mode="after")
    def validate_async_job_fields(self) -> "ToolOutputEnvelope":
        if not self.is_async_job:
            if any((self.async_job_id, self.async_job_status, self.async_terminal, self.async_observed_at_utc)):
                raise ValueError("async fields require is_async_job=True")
            return self

        if not self.async_job_id:
            raise ValueError("async_job_id is required for async jobs")
        if self.async_job_status is None:
            raise ValueError("async_job_status is required for async jobs")

        is_terminal_status = self.async_job_status in {
            AsyncJobStatus.COMPLETED,
            AsyncJobStatus.FAILED,
            AsyncJobStatus.CANCELLED,
        }
        if self.async_terminal != is_terminal_status:
            raise ValueError("async_terminal must match async_job_status terminality")
        return self


class ToolOutputEnvelope(AsyncToolResult):
    """Generic structured response envelope for tools."""

    @staticmethod
    def split_tool_output(raw: str) -> tuple[str | None, str]:
        if TOOL_RESULT_MARKER not in raw:
            return None, raw

        summary, payload = raw.split(TOOL_RESULT_MARKER, 1)
        return summary.strip() or None, payload.strip()

    @classmethod
    def try_parse(cls, raw: Any) -> "ToolOutputEnvelope | None":
        if isinstance(raw, cls):
            return raw

        try:
            if isinstance(raw, dict):
                return cls.model_validate(raw)

            if isinstance(raw, str):
                _, payload = cls.split_tool_output(raw)
                return cls.model_validate_json(payload)

        except Exception:
            pass

        return None

    @classmethod
    def unwrap_tool_output(
        cls,
        raw: Any,
    ) -> dict[str, Any] | list[Any] | str | None:

        if isinstance(raw, (dict, list)):
            return raw

        parsed = cls.try_parse(raw)
        if parsed is not None:
            return parsed.model_dump()

        if not isinstance(raw, str):
            return None

        summary, payload = cls.split_tool_output(raw)

        try:
            value = json.loads(payload)
        except Exception:
            return (
                {
                    "success": True,
                    "message": summary,
                    "data": None,
                }
                if summary
                else raw
            )

        if isinstance(value, dict):
            return value

        return {
            "success": True,
            "message": summary or "Tool output",
            "data": value,
        }

    # @staticmethod
    # def split_tool_output(raw: str) -> tuple[str | None, str]:
    #     """Split summary + payload format, falling back to raw payload only."""
    #     if TOOL_RESULT_MARKER in raw:
    #         summary, payload = raw.split(TOOL_RESULT_MARKER, 1)
    #         return summary.strip() or None, payload.strip()
    #     return None, raw

    # @classmethod
    # def try_parse(cls, raw: Any) -> "ToolResult | None":
    #     """Best-effort parse for tool outputs that may or may not be structured JSON."""
    #     if isinstance(raw, cls):
    #         return raw
    #     if isinstance(raw, dict):
    #         try:
    #             return cls.model_validate(raw)
    #         except Exception:
    #             return None
    #     if isinstance(raw, str):
    #         _, candidate = cls.split_tool_output(raw)
    #         try:
    #             return cls.model_validate_json(candidate)
    #         except Exception:
    #             return None
    #     return None

    # @staticmethod
    # def unwrap_tool_output(raw: Any) -> dict[str, Any] | list[Any] | str | None:
    #     """Return a parsed Python payload from tool output when possible."""
    #     if isinstance(raw, (dict, list)):
    #         return raw
    #     if isinstance(raw, ToolResult):
    #         return raw.model_dump()
    #     if isinstance(raw, str):
    #         summary, candidate = ToolResult.split_tool_output(raw)
    #         try:
    #             parsed = json.loads(candidate)
    #             if isinstance(parsed, dict):
    #                 return parsed
    #             return {
    #                 "success": True,
    #                 "message": summary or "Tool output",
    #                 "data": parsed,
    #             }
    #         except Exception:
    #             if summary:
    #                 return {"success": True, "message": summary, "data": None}
    #             return raw
    #     return None

    def to_pretty_text(self) -> str:
        """Human-readable rendering for console output."""
        lines = [f"Success: {self.success}", f"Message: {self.message}"]
        if self.error_code:
            lines.append(f"Error code: {self.error_code}")
        if self.data is not None:
            if isinstance(self.data, str):
                lines.append(f"Data: {self.data}")
            else:
                lines.append("Data:")
                lines.append(json.dumps(self.data, indent=2, ensure_ascii=True))
        if self.error_details is not None:
            lines.append("Error details:")
            lines.append(json.dumps(self.error_details, indent=2, ensure_ascii=True))
        return "\n".join(lines)


class ListFilesRequest(BaseModel):
    """Validated arguments for the list_files tool."""

    model_config = ConfigDict(extra="forbid")

    path: str = "."


class ListFilesResult(ToolSerializableModel):
    """Structured list_files tool output."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    message: str
    path: str
    entries: list[str] = Field(default_factory=list)
    is_file: bool = False


class ComputeEvidenceInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    evidence_ref: str = Field(min_length=1, description="Currently displayed evidence_ref.")
    path: list[str | int] = Field(min_length=2, max_length=32, description="Canonical path under result.data.")


class ComputePythonRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    code: str
    inputs: dict[str, ComputeEvidenceInput] | None = Field(
        default=None, min_length=1, max_length=32,
        description="Named complete evidence values delivered as one JSON object via json.load(sys.stdin).",
    )


class ReadFileRequest(BaseModel):
    """Validated arguments for the read_file tool."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, description="Relative path to the file inside the workspace.")
    offset: int = Field(default=0, ge=0, description="Character offset to start reading from.")
    limit: int = Field(default=10000, gt=0, description="Maximum number of characters to read.")


class ReadFileResult(ToolSerializableModel):
    """Structured read_file tool output."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    message: str
    path: str
    content: str = ""
    total_chars: int = 0
    offset: int = 0
    read_chars: int = 0
    is_truncated: bool = False
    error_code: str = ""
    error_details: dict = Field(default_factory=dict)

class MakeDirectoryRequest(BaseModel):
    """Validated arguments for the make_directory tool."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)


class MakeDirectoryResult(ToolSerializableModel):
    """Structured make_directory tool output."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    message: str
    path: str

class ComfyPromptRequest(BaseModel):
    """Validated arguments for queueing a ComfyUI prompt workflow."""

    model_config = ConfigDict(extra="forbid")

    workflow: str = Field(
        min_length=1,
        description="Raw JSON string of the workflow OR relative path to a JSON file inside workspace.",
    )
    client_id: str | None = Field(
        default=None,
        description="Optional unique identifier for WebSocket client session.",
    )


class ComfyPromptResult(AsyncToolResult):
    """Structured run_comfy_workflow tool output."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    message: str
    prompt_id: str | None = None
    node_errors: dict[str, Any] | None = None


class ComfyHistoryRequest(BaseModel):
    """Validated arguments for fetching ComfyUI prompt execution history."""

    model_config = ConfigDict(extra="forbid")

    prompt_id: str = Field(min_length=1)


class ComfyHistoryResult(AsyncToolResult):
    """Structured get_comfy_history tool output."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    message: str
    prompt_id: str
    completed: bool = False
    filenames: list[str] = []
    primary_filename: str | None = None
    outputs: dict[str, Any] | None = None
    status_details: dict[str, Any] | None = None


class ComfyDownloadImageRequest(BaseModel):
    """Validated arguments for downloading an output image from ComfyUI."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1)
    subfolder: str = ""
    folder_type: str = "output"
    save_path: str = "generated_image.png"


class ComfyDownloadImageResult(ToolSerializableModel):
    """Structured download_comfy_output_image tool output."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    message: str
    save_path: str

class ComfyGenerationParams(BaseModel):
    """LLM-safe image-generation values without workflow structure or model choice."""

    model_config = ConfigDict(extra="forbid")

    positive_prompt: str = Field(
        min_length=1,
        description="Positive image-generation prompt.",
    )
    negative_prompt: str = Field(
        default="",
        description="Optional negative image-generation prompt.",
    )
    seed: int = Field(description="Deterministic image-generation seed.")
    steps: int = Field(
        gt=0,
        description="Number of sampling steps; must be positive.",
    )
    cfg: float = Field(
        gt=0,
        description="Classifier-free guidance scale; must be positive.",
    )
    width: int = Field(
        gt=0,
        description="Output image width in pixels; must be positive.",
    )
    height: int = Field(
        gt=0,
        description="Output image height in pixels; must be positive.",
    )
    filename_prefix: str = Field(
        default="CortexNode",
        min_length=1,
        description="ComfyUI output filename prefix.",
    )

    @field_validator("positive_prompt", "filename_prefix")
    @classmethod
    def _require_non_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("seed", "steps", "cfg", "width", "height", mode="before")
    @classmethod
    def _reject_boolean_numbers(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("must be a number, not a boolean")
        return value


class ComfyWorkflowParams(ComfyGenerationParams):
    """Internal typed values used to construct the fixed ComfyUI workflow.

    The workflow graph itself is intentionally not part of this contract.  The
    application owns both the template and checkpoint selection.
    """

    checkpoint: str = Field(
        min_length=1,
        description="Application-selected ComfyUI checkpoint filename.",
    )

    @field_validator("checkpoint")
    @classmethod
    def _require_non_blank_checkpoint(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

class RunWorkflowRequest(ComfyGenerationParams):
    """LLM-facing request for queueing a fixed ComfyUI workflow template."""

    client_id: Optional[str] = Field(
        default="cortex_node_agent",
        description="Unique identifier for the client session."
    )
    prompt_id: Optional[str] = Field(
        default=None,
        min_length=1,
        description=(
            "Optional caller-generated provider ID used to reconcile ambiguous "
            "submission outcomes."
        ),
    )
