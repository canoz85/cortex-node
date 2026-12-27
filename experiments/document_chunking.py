import re


def split_into_sections(text: str) -> list[str]:
    """Split at unindented RFC-style numbered and appendix headings."""
    pattern = (
        r"(?m)^(?:"
        r"\d+(?:\.\d+)*\."
        r"|Appendix [A-Z]\."
        r"|[A-Z](?:\.\d+)+\."
        r")[ \t]+\S"
    )

    sections: list[str] = []
    start = 0

    for match in re.finditer(pattern, text):
        end = match.start()
        section = text[start:end]

        if section:
            sections.append(section)

        start = end

    section = text[start:]

    if section:
        sections.append(section)

    return sections

def chunk_section(
    section: str,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    if not section:
        return []

    chunks: list[str] = []
    start = 0

    while start < len(section):
        end = min(start + chunk_size, len(section))

        if end < len(section):
            # Keep original separators and choose only boundaries that advance
            # past the overlap. Blank lines may contain spaces or CRLF.
            paragraphs = list(re.finditer(r"\r?\n[ \t]*\r?\n", section[start:end]))
            boundary = start + paragraphs[-1].end() if paragraphs else -1

            if boundary > start + overlap:
                end = boundary
            else:
                # Fall back to line boundaries.
                boundary = section.rfind("\n", start, end)

                if boundary > start + overlap:
                    end = boundary + 1
                else:
                    # Fall back to word boundaries.
                    boundary = max(section.rfind(" ", start, end), section.rfind("\t", start, end))

                    if boundary > start + overlap:
                        end = boundary + 1

        chunk = section[start:end]

        chunks.append(chunk)

        if end == len(section):
            break

        start = end - overlap

    return chunks

def structure_aware_chunk_text(
    text: str,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks: list[str] = []

    for section in split_into_sections(text):
        chunks.extend(
            chunk_section(section, chunk_size, overlap)
        )

    return chunks
