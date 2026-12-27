from pathlib import Path

from experiments.document_preprocessing import clean_document, remove_table_of_contents


def test_page_breaks_final_footer_and_indentation():
    text = ("\ufeffTitle\r\n\r\n  +---+\r\n  | x |\r\n  +---+\r\n"
            "Author  Standards Track  [Page 1]\r\n\f\r\nRFC 1234  Title  2020\r\n"
            "1.  Heading\r\n   struct {\r\n       int x;\r\n   };\r\n"
            "Author  Standards Track  [Page 2]\r\n\f\r\n")
    result = clean_document(text)
    assert "[Page" not in result and "RFC 1234" not in result
    assert "  | x |" in result and "       int x;" in result
    assert "1.  Heading" in result and "\r" not in result and "\f" not in result
    assert clean_document(result) == result


def test_unconfirmed_contents_is_preserved():
    text = "Table of Contents\n\n   1. Introduction\n\nTechnical data\n\n1.  Introduction\n"
    assert remove_table_of_contents(text) == text


def test_contents_formats_and_final_footer_without_form_feed():
    for entry in ("   1. Introduction ...........1", "   1.  Introduction"):
        text = ("Table of Contents\n\n" + entry + "\n   2.  References\n\n"
                "1.  Introduction\n\n   Technical text.\n")
        result = clean_document(text)
        assert "Table of Contents" not in result
        assert "1.  Introduction\n\n   Technical text." in result
    text = ("x\nAuthor  Track  [Page 1]\n\f\nRFC 1234  Title  2020\n"
            "data\nAuthor  Track  [Page 2]\n")
    assert "[Page" not in clean_document(text)


def test_code_fence_and_residual_form_feed():
    text = "```\n  x\n\n\n\n  y\n```\n\n\n\n\nprose\f\n"
    result = clean_document(text)
    assert "  x\n\n\n\n  y" in result
    assert "```\n\n\nprose\n" in result
    assert clean_document(result) == result


def test_technical_content_is_preserved():
    text = ("4.2.  Extensions\n\n   [RFC8446] Reference.\n\n"
            "   Value  Description\n   0x01   example\n\n"
            "   +--------+\n   |  bits  |\n   +--------+\n\n"
            "   struct {\n       uint16 value;\n   };\n")
    assert clean_document(text) == text


def test_corpus_contents_and_idempotency():
    root = Path(__file__).resolve().parents[1] / "knowledge" / "cryptography"
    if not root.exists():
        return
    for name in ("rfc5869.md", "rfc8446.md", "rfc9325.md"):
        path = root / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        result = clean_document(text)
        assert "Table of Contents" not in result
        assert "1.  Introduction" in result
        assert "[Page " not in result and "\f" not in result
        assert clean_document(result) == result
