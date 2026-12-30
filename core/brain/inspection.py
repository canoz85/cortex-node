"""Dispatch-local access to displayed captured evidence; never execution state.

Paths address the canonical record, not compact display aliases. String/list
ranges are zero-based and end-exclusive; null bounds select a whole small value.
Character budgets measure JSON-serialized selected values (including escaping);
item budgets count selected top-level list members. Errors consume rounds too.
"""

import json
from copy import deepcopy
from itertools import count

from core.brain.evidence import displayed_records, step_records


INSPECT_ACTION = "brain_inspect_evidence"
MAX_INSPECTION_ROUNDS = 4
MAX_SLICE_CHARS = 4096
MAX_SLICE_ITEMS = 32
MAX_DETAIL_CHARS = 16384
MAX_DETAIL_ITEMS = 128

INSPECTION_SCHEMA = {
    "type": "function", "function": {
        "name": INSPECT_ACTION,
        "description": (
            "Inspect necessary captured detail locally, without executing a tool. Use the displayed evidence_ref "
            "and a canonical record path (for example result, data, body). Ranges are zero-based, end-exclusive. "
            "Use null bounds for a whole small value. "
            f"At most {MAX_INSPECTION_ROUNDS} inspection requests per cycle; identical requests are rejected. "
            f"Each selected value may contain at most {MAX_SLICE_CHARS} JSON-serialized characters and "
            f"{MAX_SLICE_ITEMS} top-level list items; cumulative limits are {MAX_DETAIL_CHARS} characters "
            f"and {MAX_DETAIL_ITEMS} items. Inspection cannot recover content the tool did not capture."
        ),
        "parameters": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "evidence_ref": {"type": "string"},
                "path": {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
                "start": {"type": ["integer", "null"]},
                "end": {"type": ["integer", "null"]},
            },
            "required": ["evidence_ref", "path", "start", "end"],
        },
    },
}


# Never reuse an alias during this process, including across expired snapshots.
_REFERENCE_IDS = count(1)


class InspectionLimit(ValueError):
    pass


class EvidenceInspection:
    def __init__(self, brain_input):
        # Copies are owned by this dispatch; no reference resolves against live state.
        step = brain_input.active_step
        groups = displayed_records(step_records(brain_input), step.step_id if step else None)
        records = [r for group in groups for r in group]
        self._records = {f"ev{next(_REFERENCE_IDS)}": r.model_dump(mode="json") for r in records}
        self._display_refs = dict(zip((f"ev{i + 1}" for i in range(len(records))), self._records))
        self._paths = {ref: [] for ref in self._records}
        self._seen = set()
        self._visible_pages = set()
        self.rounds = self.characters = self.items = 0

    def bind_messages(self, messages):
        """Bind short display aliases to this provider cycle only."""
        visible_refs = set()
        for index, message in enumerate(messages):
            if message.type != "system" or not message.content.startswith("Execution evidence v1:"):
                continue
            heading, encoded = message.content.split("\n", 1)
            payload = json.loads(encoded)
            for group in ("current_attempts", "prior_facts", "prior_failures"):
                for item in payload[group]:
                    ref = item.get("evidence_ref")
                    if ref in self._display_refs:
                        bound = self._display_refs[ref]
                        item["evidence_ref"] = bound
                        visible_refs.add(bound)
                        self._paths[bound] = [entry["path"] for entry in item.get("inspectable", [])]
                        if (item.get("pagination", {}).get("has_more") and "evidence" in item
                                and item["evidence"] == self._records[bound]["result"]["data"]):
                            self._visible_pages.add(bound)
            messages[index] = message.model_copy(update={"content": heading + "\n" + json.dumps(payload, ensure_ascii=True, separators=(",", ":"))})
        self._records = {ref: record for ref, record in self._records.items() if ref in visible_refs}

    def inspect(self, arguments):
        if self.rounds >= MAX_INSPECTION_ROUNDS:
            raise InspectionLimit("evidence_inspection_round_limit")
        self.rounds += 1  # Invalid and repeated requests also consume a round.
        try:
            return self._select(arguments)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            return self.address_error(exc, arguments)

    def address_error(self, exc, arguments):
        """Shared snapshot-only addressing feedback for local evidence actions."""
        detail = {"ok": False, "error": str(exc)}
        if str(exc) == "unknown_or_stale_evidence_ref":
            detail.update(message="invalid evidence_ref; use one of the currently displayed evidence_ref values exactly",
                          valid_evidence_refs=list(self._records))
        elif str(exc) == "invalid_evidence_path":
            ref = arguments["evidence_ref"]
            detail.update(message=f"invalid path; valid inspectable paths for {ref} are supplied in valid_inspectable_paths",
                          valid_inspectable_paths=deepcopy(self._paths[ref]))
        return detail

    def resolve(self, ref, path):
        """Resolve only against the dispatch-owned canonical snapshot."""
        if not isinstance(ref, str) or ref not in self._records:
            raise ValueError("unknown_or_stale_evidence_ref")
        record = self._records[ref]
        return record, self.resolve_path(record, path)

    @staticmethod
    def resolve_path(record, path):
        if not isinstance(path, list) or len(path) > 32:
            raise ValueError("invalid_evidence_path")
        value = record
        for part in path:
            if isinstance(value, dict) and isinstance(part, str) and part in value:
                value = value[part]
            elif isinstance(value, list) and type(part) is int and 0 <= part < len(value):
                value = value[part]
            else:
                raise ValueError("invalid_evidence_path")
        return value

    def searchable_paths(self, ref):
        """Advertise string paths only from this record's displayed hidden values."""
        return [deepcopy(path) for path in self._paths[ref]
                if isinstance(self.resolve(ref, path)[1], str)]

    def _select(self, args):
        if not isinstance(args, dict) or set(args) != {"evidence_ref", "path", "start", "end"}:
            raise ValueError("invalid_inspection_arguments")
        ref, path, start, end = (args[k] for k in ("evidence_ref", "path", "start", "end"))
        record, value = self.resolve(ref, path)
        if ref in self._visible_pages and not any(self._paths.values()) and path[:2] == ["result", "data"]:
            return {"ok": False, "error": "captured_page_already_displayed",
                    "source_pagination": record["result"]["pagination"],
                    "message": "The captured page is fully visible. Missing pages require tool continuation."}
        sequence = isinstance(value, (str, list))
        total = len(value) if sequence else 1
        if start is None and end is None:
            first, last = 0, total
        elif (sequence and type(start) is int and type(end) is int
              and 0 <= start < end <= total):
            first, last = start, end
        else:
            raise ValueError("invalid_evidence_range")
        # Normalize whole-value bounds without blocking precise follow-up slices.
        key = (ref, tuple(path), first, last)
        if key in self._seen:
            raise ValueError("repeated_evidence_inspection")
        selected = value[first:last] if sequence else value
        count = last - first
        encoded_size = len(json.dumps(selected, ensure_ascii=True))
        items = count if isinstance(value, list) else 0
        if (encoded_size > MAX_SLICE_CHARS or items > MAX_SLICE_ITEMS):
            raise ValueError("evidence_slice_limit")
        if self.characters + encoded_size > MAX_DETAIL_CHARS or self.items + items > MAX_DETAIL_ITEMS:
            raise ValueError("evidence_detail_budget")
        self._seen.add(key)
        self.characters += encoded_size
        self.items += items
        return {
            "ok": True, "evidence_ref": ref,
            "path": path, "requested_range": {"start": start, "end": end},
            "returned_range": {"start": first, "end": last}, "returned_count": count,
            "captured_count": total, "has_more_before": first > 0, "has_more_after": last < total,
            "value": deepcopy(selected), "display_compacted": False,
            "source_integrity": record["result"]["integrity"],
            "source_pagination": record["result"]["pagination"],
            "visibility": "captured context only; inspection grants no completion provenance",
        }
