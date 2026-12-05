from pathlib import Path
from typing import List, Dict, Any
from pypdf import PdfReader


def load_pdf(file_path: str | Path) -> List[Dict[str, Any]]:
    """Extract text per page from a PDF file along with source metadata."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    reader = PdfReader(path)
    pages: List[Dict[str, Any]] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        cleaned = text.strip()
        if cleaned:
            pages.append(
                {
                    "text": cleaned,
                    "source": path.name,
                    "page": page_number,
                }
            )

    return pages


def load_documents(directory: str | Path = "documents") -> List[Dict[str, Any]]:
    """Load all PDF files from the given directory."""
    dir_path = Path(directory)
    if not dir_path.exists():
        raise FileNotFoundError(f"Documents directory not found: {directory}")

    pdf_files = sorted(dir_path.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {directory}")

    all_pages: List[Dict[str, Any]] = []
    for pdf_file in pdf_files:
        all_pages.extend(load_pdf(pdf_file))

    return all_pages
