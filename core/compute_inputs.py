"""Bind visible compute inputs and revalidate against durable history at dispatch."""

import json

from core.brain.evidence import step_records
from core.brain.inspection import EvidenceInspection
from core.completion import _complete_pages, _successful
from core.models import ComputePythonRequest
from core.protocol.completion_identity import accepted_step, fingerprint
from core.protocol.models import ToolExecutionRecord
from tools.compute_wasi import STDIN_BYTES


def _check_source(record, path):
    if path[:2] != ["result", "data"]:
        raise ValueError("compute inputs require a result.data path")
    data = record.result.data
    integrity = record.result.integrity
    if (data is None or not _successful(record) or not _complete_pages((record,))
            or integrity.original_bytes > integrity.captured_bytes):
        raise ValueError("compute inputs require complete successful captures")
    if record.tool_name == "read_file":
        # A final page can omit the prefix even when no truncation marker remains.
        if (not isinstance(data, dict) or not isinstance(data.get("content"), str)
                or data.get("offset") != 0 or record.arguments.get("offset", 0) != 0
                or data.get("read_chars") != data.get("total_chars")
                or data.get("read_chars") != len(data["content"])):
            raise ValueError("compute inputs require a complete file")


def _encoded_parts(values):
    remaining = STDIN_BYTES
    encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for part in encoder.iterencode(values):
        if len(part) > remaining:
            raise ValueError("compute inputs exceed 1 MiB")
        chunk = part.encode("utf-8")
        remaining -= len(chunk)
        if remaining < 0:
            raise ValueError("compute inputs exceed 1 MiB")
        yield chunk


def bind_compute_inputs(arguments, inspection):
    """Replace the ephemeral alias before duplicate checks and request hashing."""
    request = ComputePythonRequest.model_validate(arguments)
    bound, values = {}, {}
    for name, source in request.inputs.items():
        snapshot, value = inspection.resolve(source.evidence_ref, source.path)
        record = ToolExecutionRecord.model_validate(snapshot)
        _check_source(record, source.path)
        digest = fingerprint([snapshot, name, source.path])
        bound[name] = {"evidence_ref": f"{record.result.request_id}:{digest}", "path": source.path}
        values[name] = value
    # Check size while native argument correction is available, without retaining stdin.
    for _ in _encoded_parts(values):
        pass
    return {"code": request.code, "inputs": bound}


def compute_stdin(arguments, context):
    """Recheck the pending selection against current state, including after restore."""
    step = accepted_step(context.active_plan, context.active_step, context.cursor)
    if step.status != "active" or "compute_python" not in (context.active_plan.available_tools or ()):
        raise ValueError("compute_python is not authorized for this step")
    request = ComputePythonRequest.model_validate(arguments)
    records = {}
    for record in step_records(context):
        key = record.result.request_id
        records[key] = record if key not in records else None
    values = {}
    for name, source in request.inputs.items():
        request_id, _, digest = source.evidence_ref.rpartition(":")
        record = records.get(request_id)
        if record is None:
            raise ValueError("compute input outside current evidence scope")
        _check_source(record, source.path)
        snapshot = record.model_dump(mode="json")
        if fingerprint([snapshot, name, source.path]) != digest:
            raise ValueError("compute input changed since binding")
        values[name] = EvidenceInspection.resolve_path(snapshot, source.path)
    payload = bytearray()
    for chunk in _encoded_parts(values):
        payload.extend(chunk)
    return bytes(payload)
