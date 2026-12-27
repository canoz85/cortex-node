import re


def normalize_line_endings(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def remove_page_furniture(text: str) -> str:
    # Require a page break and either an RFC header or the end of the file.
    signatures = set(re.findall(r"(?m)^([^\n\f]*?)[ \t]{2,}\[Page [0-9]+\][ \t]*\n[ \t\n]*\f", text))
    pattern = (r"(?m)^[^\n\f]+[ \t]{2,}\[Page [0-9]+\][ \t]*\n"
               r"[ \t\n]*\f[ \t\n]*(?:RFC [0-9]+[ \t]{2,}[^\n]+\n|\Z)")
    text = re.sub(pattern, "\n", text)
    final = re.search(r"(?m)^([^\n\f]*?)[ \t]{2,}\[Page [0-9]+\][ \t]*\n?[ \t\n]*\Z", text)
    if final and final.group(1) in signatures:
        text = text[:final.start()]
    return text


def remove_table_of_contents(text: str) -> str:
    start = re.search(r"(?m)^Table of Contents[ \t]*$", text)
    if not start:
        return text
    # The first entry must match the first unindented body heading. Reject
    # the entire candidate if any intervening line is not a contents entry.
    rest = text[start.end():]
    entry = re.search(r"(?m)^[ \t]+1\.[ \t]+(.+?)(?:[ \t]*\.{3,}[0-9]+)?[ \t]*$", rest)
    if not entry or rest[:entry.start()].strip():
        return text
    title = re.sub(r"[ \t]*\.{3,}[0-9]+$", "", entry.group(1)).strip()
    end = re.search(r"(?m)^1\.[ \t]+" + re.escape(title) + r"[ \t]*$", rest[entry.end():])
    if not end:
        return text
    end_pos = entry.end() + end.start()
    contents = rest[:end_pos]
    lines = [line for line in contents.splitlines() if line.strip()]
    entry_pattern = r"^[ \t]+(?:(?:[0-9]+(?:\.[0-9]+)*\.?|[A-Z](?:\.[0-9]+)*\.|Appendix [A-Z]\.)[ \t]+.+|(?:Contributors|Acknowledgments|Author(?:'s|s') Address(?:es)?)(?:[ \t]*\.{3,}[0-9]+)?[ \t]*)$"
    if len(lines) < 2 or any(not re.match(entry_pattern, line) for line in lines):
        return text
    return text[:start.start()] + rest[end_pos:]


def normalize_blank_lines(text: str) -> str:
    # Do not alter blank lines inside Markdown fenced code blocks.
    lines = text.splitlines(keepends=True)
    output = []
    fence = None
    blanks = 0
    for line in lines:
        marker = re.match(r"^[ \t]{0,3}(`{3,}|~{3,})", line)
        if marker:
            token = marker.group(1)
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = None
        if not line.strip() and fence is None:
            blanks += 1
            if blanks > 2:
                continue
        else:
            blanks = 0
        output.append(line)
    return "".join(output)


def clean_document(text: str) -> str:
    text = normalize_line_endings(text).removeprefix("\ufeff")
    text = remove_page_furniture(text)
    text = text.replace("\f", "")
    text = remove_table_of_contents(text)
    return normalize_blank_lines(text)
