import pytest

from experiments.document_chunking import chunk_section, split_into_sections, structure_aware_chunk_text


def test_section_detection_preserves_preamble_and_appendices():
    text = "  \n1.  Intro\n  value\n2.1.  Detail\ntext\nAppendix A.  Vectors\nA.1.  Test\n  00 ff\n"
    sections = split_into_sections(text)
    assert "".join(sections) == text
    assert len(sections) == 5
    assert sections[1].startswith("1.  Intro")
    assert sections[-1] == "A.1.  Test\n  00 ff\n"


def test_fallback_and_indented_numbered_content_are_preserved():
    text = "Preamble\n  1.  a list item\n  +--+\n  |x |\n  +--+\n"
    assert split_into_sections(text) == [text]
    assert structure_aware_chunk_text(text, 1200, 160) == [text]


@pytest.mark.parametrize("overlap", [0, 1, 5, 19])
def test_chunks_are_exact_slices_with_exact_overlap_and_progress(overlap):
    text = "  First paragraph.\r\n  data\r\n \r\n  second paragraph\n  | +--+ |\n" + "x" * 100
    chunks = chunk_section(text, 20, overlap)
    assert all(0 < len(chunk) <= 20 for chunk in chunks)
    rebuilt = chunks[0]
    for previous, chunk in zip(chunks, chunks[1:]):
        assert previous[-overlap:] == chunk[:overlap] if overlap else True
        rebuilt += chunk[overlap:]
    assert rebuilt == text


def test_paragraph_preference_and_line_word_hard_fallbacks():
    assert chunk_section("abc\n\ndefghijklm", 9, 0)[0] == "abc\n\n"
    assert chunk_section("abc\ndefghijklm", 9, 0)[0] == "abc\n"
    assert chunk_section("abc defghijklm", 9, 0)[0] == "abc "
    assert chunk_section("abc\tdefghijklm", 9, 0)[0] == "abc\t"
    assert chunk_section("abcdefghijklm", 9, 0)[0] == "abcdefghi"


def test_whitespace_and_structured_block_not_discarded():
    assert "".join(chunk_section(" " * 25, 8, 0)) == " " * 25
    block = "   struct {\n       uint8 x;\n   };\n\n   +---+\n   | x |\n   +---+\n"
    assert structure_aware_chunk_text(block, 100, 10) == [block]


@pytest.mark.parametrize("size,overlap", [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)])
def test_invalid_parameters_rejected_even_for_empty_text(size, overlap):
    with pytest.raises(ValueError):
        structure_aware_chunk_text("", size, overlap)
    with pytest.raises(ValueError):
        chunk_section("", size, overlap)
