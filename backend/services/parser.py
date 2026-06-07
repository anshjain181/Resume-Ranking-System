from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Optional

import docx
import pdfplumber


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def extract_text_from_upload(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix}. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")

    if suffix == ".pdf":
        return _extract_pdf(content)
    if suffix == ".docx":
        return _extract_docx(content)
    return content.decode("utf-8", errors="ignore")



def _extract_pdf(content: bytes) -> str:
    texts = []
    with pdfplumber.open(BytesIO(content)) as pdf:
        for page in pdf.pages:
            texts.append(page.extract_text() or "")
    return "\n".join(texts).strip()



def _extract_docx(content: bytes) -> str:
    document = docx.Document(BytesIO(content))
    return "\n".join(paragraph.text for paragraph in document.paragraphs).strip()



def extract_text_from_path(path: str | Path) -> str:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return extract_text_from_upload(path.name, path.read_bytes())
