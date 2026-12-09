"""Regression tests for KnowledgeService PDF text extraction."""
import io
import pytest
from fastapi import HTTPException

from src.services.knowledge_service import KnowledgeService


def test_extract_text_handles_plain_text_saved_as_pdf():
    svc = object.__new__(KnowledgeService)
    raw = (
        "SARANS HOSPITALS\n"
        "Inbound AI Receptionist Script\n"
        "Departments: General Medicine, Cardiology, Pediatrics.\n"
    ).encode("utf-8")
    extracted = svc._extract_text("script.pdf", raw, "PDF")
    assert "SARANS HOSPITALS" in extracted
    assert "General Medicine" in extracted


def test_extract_text_rejects_corrupt_binary_without_pdf_header():
    svc = object.__new__(KnowledgeService)
    corrupt = b"\x00\x01\x02\x03\xff\xfe\xfd\x80\x90"
    with pytest.raises(HTTPException) as exc_info:
        svc._extract_text("corrupt.pdf", corrupt, "PDF")
    assert exc_info.value.status_code == 400


def test_extract_text_parses_real_pdf_bytes():
    import pypdf
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    pdf_bytes = buf.getvalue()

    svc = object.__new__(KnowledgeService)
    # Blank page yields empty string without raising Stream has ended unexpectedly
    extracted = svc._extract_text("blank.pdf", pdf_bytes, "PDF")
    assert isinstance(extracted, str)
