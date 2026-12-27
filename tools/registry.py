"""Explicit executable inventory. Lookup never grants execution authority."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Literal

from pydantic import BaseModel, Field

from core.models import (
    ApplyPatchRequest, CurrentTimeRequest, ListFilesRequest, NexFolioMEventsRequest,
    ReadFileRequest, SourceListRequest, SourceUrlRequest, WebFetchRequest, RenderedWebFetchRequest,
)
from tools.sql_ops import SqlQueryRequest


@dataclass(frozen=True)
class ToolEntry:
    name: str
    tool: object


class ToolRegistry:
    def __init__(self, entries: Iterable[ToolEntry]):
        by_name = {}
        for entry in entries:
            if not isinstance(entry.name, str) or not entry.name.strip():
                raise ValueError("Tool name must be a nonempty string")
            if getattr(entry.tool, "name", None) != entry.name:
                raise ValueError(f"Tool name mismatch: {entry.name}")
            if entry.name in by_name:
                raise ValueError(f"Duplicate tool name: {entry.name}")
            by_name[entry.name] = entry.tool
        self.by_name = MappingProxyType(by_name)

    @classmethod
    def from_tools(cls, tools: Iterable[object]):
        return cls(ToolEntry(getattr(tool, "name", None), tool) for tool in tools)

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self.by_name)

    def resolve(self, names: Iterable[str]) -> list[object]:
        """Resolve an explicit selection in registration order; reject unknown names."""
        selected = frozenset(names)
        unknown = selected - self.names
        if unknown:
            raise ValueError(f"Unregistered tool names: {', '.join(sorted(unknown))}")
        return [tool for name, tool in self.by_name.items() if name in selected]


@dataclass(frozen=True)
class CapabilitySemantics:
    """Explicit planning facts, not an argument schema or execution authority.

    Inputs describe essential needs; executable schemas still validate arguments.
    Outputs describe evidence on success, never a guarantee that a call succeeds.
    Collection shape belongs in outputs; exact coverage remains Controller policy.
    Brain uses selection guidance when choosing tools. It grants no authority.
    """

    purpose: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    limits: tuple[str, ...] = ()
    pagination: str | None = None
    async_kind: Literal["submission", "poll"] | None = None
    use_when: str | None = None
    avoid_when: str | None = None


class CapabilityMetadataError(ValueError):
    """An authorized name lacks explicit planning semantics."""


@dataclass(frozen=True)
class ExactCollectionOutput:
    """Trusted collection location relative only to normalized ToolResult.data.

    Capability, not answer-bearing status. Never projected into Planner cards.
    """

    data_path: tuple[str, ...]

    def __post_init__(self):
        if not isinstance(self.data_path, tuple) or not self.data_path or any(
            not isinstance(part, str) or not part for part in self.data_path
        ):
            raise ValueError("Exact collection output requires a nonempty field path")


class FindFilesTarget(ListFilesRequest):
    """Collection identity excludes page controls and includes all filters."""

    pattern: str = "*"
    recursive: bool = True


class SearchTextTarget(ListFilesRequest):
    query: str = Field(min_length=1)
    file_pattern: str = "*"
    regex: bool = False
    recursive: bool = True


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    family: str
    mutating: bool = False
    enabled_by_default: bool = False
    requires_knowledge: bool = False
    args_schema: type | None = None
    planning: CapabilitySemantics | None = None
    # Maximum independent synchronous native calls; never grants authorization.
    max_batch_calls: int = 1
    exact_collection_outputs: tuple[ExactCollectionOutput, ...] = ()
    collection_target_schema: type[BaseModel] | None = None

    def collection_target(self, values: dict, *, from_request: bool = False) -> tuple:
        """Normalize selectors without executing a tool or changing its arguments."""
        schema = self.collection_target_schema
        if schema is None:
            raise ValueError("This producer has no collection selectors")
        if from_request and self.planning and self.planning.pagination:
            values = {k: v for k, v in values.items() if k not in ("offset", "limit")}
        target = schema.model_validate(values, strict=True).model_dump(by_alias=True)
        return tuple(sorted(target.items()))


# One production manifest, including explicit deployment defaults. A new
# definition is disabled unless its deployment default is deliberately enabled.
TOOL_DEFINITIONS = (
    ToolDefinition("list_files", "workspace", enabled_by_default=True, max_batch_calls=24,
        collection_target_schema=ListFilesRequest,
        exact_collection_outputs=(ExactCollectionOutput(("entries",)),), planning=CapabilitySemantics(
        "List immediate workspace children or identify a file", (),
        ("path, entries: immediate child names; is_file",), ("Not recursive; no file content or sizes",),
        use_when="Inspect the immediate children of a known directory.",
        avoid_when="Recursive discovery or content-based search is needed.")),
    ToolDefinition("read_file", "workspace", enabled_by_default=True, args_schema=ReadFileRequest, max_batch_calls=24,
        planning=CapabilitySemantics(
            "Read workspace text", ("path: required workspace text file",),
            ("content; total_chars even on partial reads",),
            ("UTF-8 only; total_chars counts decoded characters, not byte size",),
            pagination="offset/limit in characters; continue truncated content",
            use_when="Read a known workspace text file, continuing partial reads when needed.",
            avoid_when="The path still needs discovery or the target is not a text file.")),
    ToolDefinition("write_file", "workspace", mutating=True, enabled_by_default=True, max_batch_calls=24,
        planning=CapabilitySemantics(
            "Write workspace text", ("path and content: required",),
            ("path, characters_written",),
            ("Creates parents; replaces existing content by default", "Write receipt does not independently verify content"))),
    ToolDefinition("apply_patch", "workspace", mutating=True, enabled_by_default=True,
        args_schema=ApplyPatchRequest, planning=CapabilitySemantics(
            "Apply a small exact text replacement to an existing workspace file", ("path, old_text, new_text: required",),
            ("path, replacements, character counts, before/after SHA-256",),
            ("UTF-8 text only; exact match count required; never creates files",),
            use_when="The file and exact target text are known and a localized edit is safer than rewriting it.",
            avoid_when="Discovery is needed, target text or match count is uncertain, or a new file should be created.")),
    ToolDefinition("make_directory", "workspace", mutating=True, enabled_by_default=True, planning=CapabilitySemantics(
        "Create a workspace directory", ("path: required workspace directory",),
        ("path, creation receipt",), ("Creates parents; existing directories allowed",))),
    ToolDefinition("read_knowledge_file", "general", enabled_by_default=True, requires_knowledge=True,
        planning=CapabilitySemantics("Read a knowledge-folder text document", ("path: required knowledge-relative file",),
            ("content",), ("Knowledge folder only; not live workspace evidence",),
            use_when="Read a known knowledge-relative text document directly.",
            avoid_when="The target belongs to the workspace or still requires topic-based discovery.")),
    ToolDefinition("compute_python", "general", mutating=False, enabled_by_default=False,
    planning=CapabilitySemantics(
        "Compute exact results from supplied data in isolated read-only WASI Python",
        ("code: inline Python source, print the result",),
        ("stdout, stderr, exit_code, elapsed_ms",),
        ("Standard library only, no host files or network, fixed clocks and predictable randomness",
         "16 KiB source and stdout, 4 KiB stderr, 64 MiB memory, 2 seconds"),
        use_when=(
            "Perform verified calculations, test hypotheses and validate algorithms. "
            "Use deterministic operation counts or analytical reasoning for complexity analysis."
        ),
        avoid_when=(
            "Never benchmark using guest clocks such as time.time() or perf_counter(). "
            "Guest clocks are fixed. Printing an assertion does not verify its correctness."
        ),
    )),
    ToolDefinition("run_python", "workspace", mutating=True, enabled_by_default=True, planning=CapabilitySemantics(
        "Run an existing workspace Python script", ("path: required .py script",),
        ("exit_code, stdout, stderr",), ("Script-defined side effects; exit success does not prove task success",))),
    ToolDefinition("install_package", "workspace", mutating=True, enabled_by_default=True, planning=CapabilitySemantics(
        "Install into the active Python environment", ("package_name: required pip specifier",),
        ("package, bounded pip stdout",), ("Changes interpreter environment; needs package access",))),
    ToolDefinition("git_status", "workspace", enabled_by_default=True, planning=CapabilitySemantics(
        "Inspect repository status", (), ("short status and branch",),
        ("Requires a Git repository; no file content",),
        use_when="Obtain a concise current repository and branch overview.",
        avoid_when="Structured changed-file records or patch content are needed.")),
    ToolDefinition("git_diff", "workspace", enabled_by_default=True, planning=CapabilitySemantics(
        "Read unstaged textual diff", (),
        ("unstaged patch text",), ("No staged or untracked file content",),
        use_when="Inspect current unstaged textual changes, optionally for one path.",
        avoid_when="Staged changes, untracked content, or committed patch content are required.")),
    ToolDefinition("git_log", "workspace", enabled_by_default=True, planning=CapabilitySemantics(
        "Inspect recent commit history", (),
        ("commit hash, date, author, subject",), ("1..50 commits; no file content",),
        use_when="Discover recent commits and their basic metadata.",
        avoid_when="Current workspace state or one revision's file statistics are required.")),
    ToolDefinition("git_show", "workspace", enabled_by_default=True, planning=CapabilitySemantics(
        "Inspect revision summary (default HEAD)", (),
        ("revision statistics and summary",), ("--stat only; no patch or full file content",),
        use_when="Inspect a revision's summary and file-change statistics.",
        avoid_when="Patch text, full historical file content, or current workspace content are required.")),
    ToolDefinition("agent_info", "general", enabled_by_default=True, planning=CapabilitySemantics(
        "Inspect runtime configuration", (), ("model, workspace, context_window, max_steps, token_usage",),
        ("Configuration/last known usage, not workspace content",))),
    ToolDefinition("token_usage", "general", enabled_by_default=True, planning=CapabilitySemantics(
        "Inspect recorded token usage", (), ("prompt/completion/total token counts",),
        ("May be unavailable before any response",))),
    ToolDefinition("current_time", "general", enabled_by_default=True, args_schema=CurrentTimeRequest,
        planning=CapabilitySemantics(
            "Read the offset-aware local system clock and optionally calculate elapsed time from an offset-aware ISO timestamp",
            (),
            ("iso, formatted, utc_iso, utc_offset", "when reference_time is supplied: reference_time, elapsed_seconds"),
            ("reference_time must include an explicit timezone offset (or Z)", "Never infer timezone for naive timestamps",
             "For elapsed-time questions, pass reference_time and use tool-calculated elapsed_seconds"))),
    ToolDefinition("web_fetch", "general", enabled_by_default=True, max_batch_calls=8, args_schema=WebFetchRequest,
        planning=CapabilitySemantics(
            "Read text content from a known public web URL", ("url: required public page URL",),
            ("final URL, page title, extracted text, retrieval metadata",),
            ("Public HTTP/HTTPS only; HTML only; not a search engine",
             "JavaScript-rendered content may be incomplete",
             "Text may be truncated; no continuation; response limited to 2 MiB"),
            use_when="A specific web page URL is known and the user only needs its current content. Preferred cheap path for ordinary/static pages; choose rendered_web_fetch explicitly when JavaScript rendering is required.",
            avoid_when="Reading saved baseline metadata (source_status), saving/comparing a source baseline, URL discovery, PDF/binary files, or browser interaction/JavaScript execution is required.")),
    ToolDefinition("rendered_web_fetch", "general", enabled_by_default=True, max_batch_calls=2, args_schema=RenderedWebFetchRequest,
        planning=CapabilitySemantics(
            "Read rendered text from one known public JavaScript-dependent HTML page",
            ("url: required public HTTP/HTTPS page URL",),
            ("final URL, title, text, capture status, completion reason, truncation and timing",),
            ("Optional Playwright/Chromium installation; expensive isolated browser call",
             "No interactions, login, downloads, persistent state or continuation",
             "GET/HEAD only; bounded settling does not prove complete content",
             "Public-address checks are not socket-pinned SSRF protection"),
            use_when="JavaScript rendering is known to be required, including after an explicitly insufficient static fetch.",
            avoid_when="Prefer web_fetch for ordinary/static pages. Not for URL discovery, private URLs, browser interaction or source baselines.")),
    ToolDefinition("source_snapshot", "general", mutating=True, enabled_by_default=True, args_schema=SourceUrlRequest,
        planning=CapabilitySemantics(
            "Save the current complete text of a known public web source as a baseline for future comparisons",
            ("url: required public page URL",), ("baseline created/replaced, final URL, title, retrieval time, text hash and character count",),
            ("Public HTTP/HTTPS HTML only; incomplete extraction is rejected", "Explicitly replaces an existing baseline",),
            use_when="The user asks to start tracking a page, save its current state, establish a baseline, or reset/update the baseline.",
            avoid_when="The user only wants to read/summarize the current page, asks what changed since an existing baseline, or wants saved baseline metadata (source_status).")),
    ToolDefinition("source_diff", "general", enabled_by_default=True, args_schema=SourceUrlRequest,
        planning=CapabilitySemantics(
            "Compare the current complete text of a tracked public web source with its saved baseline",
            ("url: required previously tracked public page URL",), ("changed/unchanged text, bounded unified diff, baseline/current hashes and retrieval metadata",),
            ("Requires a complete saved baseline and complete HTTP/HTTPS HTML extraction",
             "Diff evidence may be truncated; never advances the baseline", "Compares extracted text, not raw HTML or rendered JavaScript",),
            use_when="The user asks whether a tracked source changed or what changed since the saved baseline.",
            avoid_when="No baseline has been established, the user wants only current content, the user explicitly wants to replace the baseline, or only saved baseline metadata is needed (source_status).")),
    ToolDefinition("source_list", "general", enabled_by_default=True, args_schema=SourceListRequest,
        exact_collection_outputs=(ExactCollectionOutput(("sources",)),),
        planning=CapabilitySemantics(
            "List websites tracked for changes by enumerating saved source baselines",
            (), ("sources: canonical URL, page title, UTC retrieval time and character count per saved page",
                 "valid and returned counts, invalid records and truncation flag"),
            ("No arguments or known URL needed; reads local metadata without fetching or changing pages",
             "Saved baselines do not imply automatic monitoring; incomplete inventories are flagged"),
            use_when="Which websites am I monitoring for changes? List tracked URLs, saved sources or baselines.",
            avoid_when="For one known URL use source_status for metadata, source_diff for changes or source_snapshot to save.")),
    ToolDefinition("source_status", "general", enabled_by_default=True, args_schema=SourceUrlRequest,
        planning=CapabilitySemantics(
            "Read saved baseline metadata for a tracked public web source",
            ("url: required previously tracked public page URL",),
            ("saved retrieved_at, title, final_url, content_type, content_hash, total_chars; canonical_url, baseline_exists",),
            ("Requires an existing saved baseline; reads persistent baseline metadata only",
             "Does not fetch current web content or compare changes; does not modify or advance the baseline",
             "Runtime metadata is authoritative over conversation history or Planner memory, which may be stale after baseline replacement",
             "For baseline age, pass saved retrieved_at to current_time(reference_time=...) for tool-calculated elapsed_seconds"),
            use_when="The user asks about the saved baseline itself: when it was captured, its hash, title, saved character count, or saved URL metadata. Read persistent runtime evidence for these facts.",
            avoid_when="Current page content: web_fetch; save/replace a baseline: source_snapshot; whether content changed: source_diff.")),
    ToolDefinition("rag_search", "general", enabled_by_default=True, planning=CapabilitySemantics(
        "Search indexed knowledge", ("query: required",),
        ("ranked chunks and sources",), ("Can be stale; not live workspace discovery",),
        use_when="Retrieve relevant knowledge chunks by topic or semantic similarity.",
        avoid_when="Current workspace facts, exhaustive matching, or a complete known document are required.")),
    ToolDefinition("rag_refresh_index", "general", mutating=True, enabled_by_default=True, planning=CapabilitySemantics(
        "Rebuild the in-memory knowledge index", (), ("chunks_indexed",),
        ("Changes index, not source documents",),
        use_when="Refresh the knowledge index after source changes or when index freshness is explicitly required.",
        avoid_when="Ordinary retrieval is sufficient and no freshness problem is established.")),
    ToolDefinition("query_abap_table", "sap", enabled_by_default=True, planning=CapabilitySemantics(
        "Query SAP table stub", ("table_name: required",),
        ("mock record collection",),
        ("Placeholder: no live SAP connection or actual filtering",))),
    ToolDefinition("execute_abap_report", "sap", mutating=True, enabled_by_default=True, planning=CapabilitySemantics(
        "Invoke ABAP report stub", ("report_name: required",),
        ("mock report output",), ("Placeholder: no actual execution or live SAP effects",))),
    ToolDefinition("lookup_material", "sap", enabled_by_default=True, planning=CapabilitySemantics(
        "Look up SAP material stub", ("material_id: required",),
        ("mock material/plant data",), ("Placeholder: cannot establish live material facts",))),
    ToolDefinition("get_report_data", "sap", enabled_by_default=True, planning=CapabilitySemantics(
        "Read report-export stub", ("report_name: required",),
        ("mock record collection",),
        ("Placeholder: no live report or exported file; csv/xlsx labels do not create files",))),
    ToolDefinition("scada_status", "general", enabled_by_default=True, planning=CapabilitySemantics(
        "Report SCADA integration availability", (), ("planned_modules",),
        ("Placeholder: no live telemetry or device status",))),
    ToolDefinition("describe_image", "general", enabled_by_default=True, planning=CapabilitySemantics(
        "Describe a workspace image", ("image_path: required workspace image file",),
        ("model-generated description",), ("Requires local llava; not deterministic measurement",),
        use_when="Visually inspect an existing workspace image.",
        avoid_when="Image generation, job status, text reading, or deterministic measurement is required.")),
    ToolDefinition("run_comfy_workflow", "comfy", mutating=True, enabled_by_default=True, planning=CapabilitySemantics(
        "Submit image generation with fixed workflow", ("positive_prompt, seed, steps, cfg, width, height: required",),
        ("prompt_id, job status, submission receipt",),
        ("Needs fixed template/installed checkpoint", "Submission is not completion; poll history for outputs"), async_kind="submission",
        use_when="Submit a new image-generation job.",
        avoid_when="Only an existing job's status or output is needed.")),
    ToolDefinition("download_comfy_output_image", "comfy", mutating=True, enabled_by_default=True, planning=CapabilitySemantics(
        "Download generated image into workspace", ("filename: required server image name",),
        ("workspace save receipt",), ("Needs output identity from generation history",),
        use_when="Save a known Comfy output image into the workspace.",
        avoid_when="The output identity is unknown or generation/status inspection is still needed.")),
    ToolDefinition("get_comfy_history", "comfy", enabled_by_default=True, planning=CapabilitySemantics(
        "Observe submitted generation and discover outputs", ("prompt_id: required submitted job identity",),
        ("job status/completed, filenames collection, outputs",),
        ("May be queued/running; absent history is not success", "Does not download outputs"), async_kind="poll",
        use_when="Inspect a submitted Comfy job using a known prompt ID and discover its outputs.",
        avoid_when="No job identity exists or the output image itself must be downloaded.")),
    ToolDefinition("get_nexfoliom_events", "general", enabled_by_default=True,
        collection_target_schema=NexFolioMEventsRequest,
        args_schema=NexFolioMEventsRequest,
        exact_collection_outputs=(ExactCollectionOutput(("data", "rows")),), planning=CapabilitySemantics(
        "Retrieve normalized financial event rows from the local NexFolioM API",
        ("optional positive accountId, from, to filters",),
        ("Event rows and API truncation indicator",),
        ("Read-only local HTTP API request; no financial event type reinterpretation",),
        use_when="Retrieve NexFolioM event rows with optional API-supported filters.",
        avoid_when=(
            "Entity/account ownership, institution membership, exhaustive account inventory, "
            "or person/institution relationships are required; use the SQL datasource instead."
        ))),
    ToolDefinition("sql_get_schema", "general", enabled_by_default=True,
        planning=CapabilitySemantics("Retrieve the active SQL datasource schema", (), ("schema object",),
        ("Read-only datasource request",), use_when="Inspect available SQL data structures.")),
    ToolDefinition("sql_query", "general", enabled_by_default=True,
        args_schema=SqlQueryRequest,
        exact_collection_outputs=(ExactCollectionOutput(("rows",)),),
        planning=CapabilitySemantics("Run a read-only SQL query through the active datasource", ("sql: query string",),
        ("rows and datasource metadata",), ("Datasource validates and executes the query",),
        use_when=(
            "Retrieve rows from the active datasource, especially for relational/entity questions "
            "requiring joins, grouping, distinct values, counts, ownership, persons, accounts, "
            "institutions, or other database-level relationships."
        ))),
    ToolDefinition("find_files", "workspace", enabled_by_default=True, max_batch_calls=24,
        collection_target_schema=FindFilesTarget,
        exact_collection_outputs=(ExactCollectionOutput(("files",)),), planning=CapabilitySemantics(
        "Discover workspace paths by basename glob, optionally recursive", (),
        ("files: sorted workspace-relative path collection",),
        ("No file content or sizes", "Case-sensitive; excludes file/directory links", "limit must be 1..100"),
        pagination="offset/limit over sorted paths",
        use_when="Discover workspace files by basename glob, optionally recursively.",
        avoid_when="Selection depends on file content or Git change status.")),
    ToolDefinition("search_text", "workspace", enabled_by_default=True,
        collection_target_schema=SearchTextTarget,
        exact_collection_outputs=(ExactCollectionOutput(("matches",)),), planning=CapabilitySemantics(
        "Search workspace text and discover matching paths, optionally recursive", ("query: required literal text or regex",),
        ("matches: path, line_number, text snippet",),
        ("Case-sensitive UTF-8; invalid bytes replaced", "Snippets can truncate; not full-file content", "limit must be 1..100"),
        pagination="offset/limit over matches ordered by path then line",
        use_when="Locate implementation, symbols, literals, or regex matches inside workspace text.",
        avoid_when="The target path is already known and only complete file content is needed.")),
    ToolDefinition("git_changed_files", "workspace", enabled_by_default=True,
        exact_collection_outputs=(ExactCollectionOutput(("changed_files",)),), planning=CapabilitySemantics(
        "Discover changed repository paths", (),
        ("changed_files: path/status collection with staged and worktree flags; branch/upstream",),
        ("No file content; requires repository; ignored files omitted", "limit must be 1..100"), pagination="offset/limit over sorted changed paths",
        use_when="Enumerate changed paths with staged, worktree, and untracked status.",
        avoid_when="File content, patch text, or historical changes are required.")),
)


def get_tool_definition(name: str) -> ToolDefinition | None:
    """Look up production metadata without granting execution authority."""
    return next((definition for definition in TOOL_DEFINITIONS if definition.name == name), None)


def planning_capability_projection(names: Iterable[str]) -> tuple[dict, ...]:
    """Expose feasibility facts for authorized tools. Brain retains selection guidance."""
    summaries = []
    for name in sorted(set(names)):
        definition = get_tool_definition(name)
        if definition is None or definition.planning is None:
            raise CapabilityMetadataError(f"Planning semantics unavailable for authorized capability '{name}'")
        semantics = definition.planning
        card = {"name": definition.name, "purpose": semantics.purpose, "outputs": semantics.outputs}
        if semantics.limits:
            card["limits"] = semantics.limits
        if semantics.inputs:
            card["inputs"] = semantics.inputs
        card["mutating"] = definition.mutating
        if definition.exact_collection_outputs:
            card["exact_enumeration"] = True
            if definition.collection_target_schema:
                card["target_fields"] = tuple(
                    field.alias or key for key, field in definition.collection_target_schema.model_fields.items()
                )
        if semantics.pagination:
            card["pagination"] = True
        if semantics.async_kind:
            card["async_kind"] = semantics.async_kind
        summaries.append(card)
    return tuple(summaries)


def get_tool_argument_schema(name: str, *, registry: ToolRegistry | None = None):
    """Read the registered executable schema, or its production declaration.

    Production declarations support construction and standalone validation.
    Composed validation uses registered executable schemas, including inferred
    schemas. An explicit registry never falls back when an executable or its
    schema is missing.
    """
    if registry is None:
        definition = get_tool_definition(name)
        return definition.args_schema if definition is not None else None
    executable = registry.by_name.get(name)
    if executable is None:
        return None
    schema = getattr(executable, "args_schema", None)
    if schema is None and callable(getattr(executable, "get_input_schema", None)):
        schema = executable.get_input_schema()
    return schema


def build_tool_registry(workspace_root, knowledge_root, rag_service, model, *, resource_coordinator=None, sql_datasource=None):
    # Imports are construction-time only; the inventory and generic registry do
    # not initialize tools or register anything as an import side effect.
    from tools.comfy_ops import get_comfy_tools
    from tools.discovery_ops import get_discovery_tools
    from tools.exec_ops import get_exec_tools
    from tools.compute_ops import compute_python
    from tools.file_ops import get_file_tools
    from tools.git_ops import get_git_tools
    from tools.info_ops import get_info_tools
    from tools.nexfoliom_ops import get_nexfoliom_tools
    from tools.sql_ops import get_sql_tools
    if sql_datasource is None:
        from datasource.nexfoliom_http import NexFolioMHttpDataSource
        sql_datasource = NexFolioMHttpDataSource()
    from tools.rag_ops import get_rag_tools
    from tools.sap_ops import get_sap_tools
    from tools.scada_ops import get_scada_tools
    from tools.vision_ops import get_vision_tools
    from tools.web_ops import get_web_tools
    from tools.rendered_web_ops import get_rendered_web_tools
    from tools.source_ops import get_source_tools

    registry = ToolRegistry.from_tools([
        *get_file_tools(workspace_root, knowledge_dir=knowledge_root),
        *get_exec_tools(workspace_root),
        compute_python,
        *get_git_tools(workspace_root),
        *get_info_tools(model=model, workspace_dir=workspace_root),
        *get_nexfoliom_tools(),
        *get_sql_tools(sql_datasource),
        *get_rag_tools(rag_service),
        *get_sap_tools(workspace_root),
        *get_scada_tools(workspace_root),
        *get_vision_tools(workspace_root),
        *get_comfy_tools(workspace_root, resource_coordinator=resource_coordinator),
        *get_discovery_tools(workspace_root),
        *get_web_tools(),
        *get_rendered_web_tools(),
        *get_source_tools(workspace_root, knowledge_root),
    ])
    definitions = {definition.name for definition in TOOL_DEFINITIONS}
    if len(definitions) != len(TOOL_DEFINITIONS):
        raise ValueError("Duplicate production tool definition")
    expected = {definition.name for definition in TOOL_DEFINITIONS
                if knowledge_root or not definition.requires_knowledge}
    if registry.names != expected:
        raise ValueError(f"Production tool inventory mismatch: {sorted(registry.names ^ expected)}")
    return registry


def default_enabled_tools(registry: ToolRegistry, *, enable_compute_python: bool = False) -> list[object]:
    """Deployment projection, independent of any Controller execution ceiling."""
    enabled = {definition.name for definition in TOOL_DEFINITIONS if definition.enabled_by_default}
    if enable_compute_python is True:
        enabled.add("compute_python")
    return registry.resolve(enabled & registry.names)
