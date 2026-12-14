"""Bounded literal location search over one existing inspection snapshot."""

import json
import re


SEARCH_ACTION = "brain_search_evidence"
MAX_SEARCH_ROUNDS = 4
MAX_QUERY_CHARS = 128
MAX_SEARCH_MATCHES = 8
DEFAULT_SEARCH_MATCHES = 3
MAX_PREVIEW_CHARS = 160
MAX_SEARCH_RESULT_CHARS = 8192

SEARCH_SCHEMA = {
    "type": "function", "function": {
        "name": SEARCH_ACTION,
        "description": (
            "Locate case-insensitive literal terms in an already captured string. Copy the displayed evidence_ref "
            "and canonical path exactly. Matches are non-overlapping and ordered by canonical character offset; "
            "end offsets are exclusive. Previews locate content only; inspect the relevant region for exact evidence. "
            f"Limits per cycle: {MAX_SEARCH_ROUNDS} requests, {MAX_QUERY_CHARS} query characters, "
            f"{MAX_SEARCH_MATCHES} matches per request, {MAX_PREVIEW_CHARS} characters per preview, "
            f"{MAX_SEARCH_RESULT_CHARS} JSON-serialized response characters total. Identical searches are rejected."
        ),
        "parameters": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "evidence_ref": {"type": "string"},
                "path": {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
                "query": {"type": "string", "minLength": 1, "maxLength": MAX_QUERY_CHARS},
                "max_matches": {"type": "integer", "minimum": 1, "maximum": MAX_SEARCH_MATCHES,
                                "default": DEFAULT_SEARCH_MATCHES,
                                "description": f"Optional preview count. Defaults to {DEFAULT_SEARCH_MATCHES}."},
            },
            "required": ["evidence_ref", "path", "query"],
        },
    },
}


class SearchLimit(ValueError):
    pass


def literal_matches(value, query, limit):
    """Match original text directly so Unicode casing cannot shift offsets."""
    matches, count = [], 0
    for match in re.finditer(re.escape(query), value, flags=re.IGNORECASE):
        count += 1
        if len(matches) >= limit:
            continue
        start, end = match.span()
        # The query fits within the preview; spend remaining space on context.
        first = max(0, start - (MAX_PREVIEW_CHARS - (end - start)) // 2)
        last = min(len(value), first + MAX_PREVIEW_CHARS)
        matches.append({"start": start, "end": end, "preview_start": first,
                        "preview_end": last, "preview": value[first:last]})
    return count, matches


class EvidenceSearch:
    def __init__(self, inspection):
        self.inspection = inspection
        self.rounds = self.characters = 0
        self._seen = set()

    def search(self, arguments):
        if self.rounds >= MAX_SEARCH_ROUNDS:
            raise SearchLimit("evidence_search_round_limit")
        self.rounds += 1  # Errors and repeats consume the same bounded allowance.
        try:
            detail = self._search(arguments)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            code = str(exc)
            if code in {"invalid_evidence_path", "non_searchable_evidence_value"}:
                message = ('Invalid path. For tool data, start with ["result", "data"] and select a string field.'
                           if code == "invalid_evidence_path" else
                           "This value is not text. Select a string field within the record.")
                detail = {"ok": False, "error": code, "message": message,
                          "valid_searchable_paths": self.inspection.searchable_paths(arguments["evidence_ref"])}
            else:
                detail = self.inspection.address_error(exc, arguments)
        size = len(json.dumps(detail, ensure_ascii=True))
        if self.characters + size > MAX_SEARCH_RESULT_CHARS:
            raise SearchLimit("evidence_search_output_budget")
        self.characters += size
        return detail

    def _search(self, args):
        params = SEARCH_SCHEMA["function"]["parameters"]
        if not isinstance(args, dict) or args.keys() - params["properties"].keys():
            return {"ok": False, "error": "invalid_search_arguments",
                    "message": "Supply only evidence_ref, path, query and optional max_matches."}
        missing = [key for key in params["required"] if key not in args]
        if missing:
            return {"ok": False, "error": "invalid_search_arguments", "missing": missing,
                    "message": "Supply missing arguments: " + ", ".join(missing)}
        ref, path, query = args["evidence_ref"], args["path"], args["query"]
        limit = args.get("max_matches", DEFAULT_SEARCH_MATCHES)
        _, value = self.inspection.resolve(ref, path)
        if not isinstance(value, str):
            raise ValueError("non_searchable_evidence_value")
        if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_CHARS:
            return {"ok": False, "error": "invalid_search_query",
                    "message": f"Use nonblank text up to {MAX_QUERY_CHARS} characters."}
        if type(limit) is not int or not 1 <= limit <= MAX_SEARCH_MATCHES:
            return {"ok": False, "error": "invalid_search_max_matches",
                    "message": f"Omit max_matches or use an integer from 1 to {MAX_SEARCH_MATCHES}."}
        key = (ref, tuple(path), query.casefold())
        if key in self._seen:
            return {"ok": False, "error": "repeated_evidence_search",
                    "message": "Use the previous matches or search a different term or string."}
        self._seen.add(key)
        count, matches = literal_matches(value, query, limit)
        return {"ok": True, "evidence_ref": ref, "path": path, "query": query,
                "captured_chars": len(value), "match_count": count, "matches": matches,
                "omitted_match_count": count - len(matches),
                "visibility": "Location hints only; inspect exact captured content for semantic claims. "
                              "No new completion provenance."}
