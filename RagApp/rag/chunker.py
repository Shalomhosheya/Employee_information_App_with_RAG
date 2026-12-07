from typing import List, Dict, Any


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[str]:
    """Split text into overlapping chunks, preferring natural boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            # Prefer breaking on paragraph, newline, sentence, or space
            split_at = -1
            for sep in ("\n\n", "\n", ". ", " "):
                pos = cleaned.rfind(sep, start + chunk_size // 2, end)
                if pos != -1:
                    split_at = pos + len(sep)
                    break
            if split_at != -1:
                end = split_at

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        next_start = end - chunk_overlap
        start = max(next_start, start + 1)

    return chunks


def chunk_documents(
    pages: List[Dict[str, Any]],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Dict[str, Any]]:
    """Chunk extracted PDF pages while preserving source and page metadata."""
    chunked_docs: List[Dict[str, Any]] = []

    for page_doc in pages:
        page_chunks = chunk_text(
            page_doc["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for idx, chunk in enumerate(page_chunks):
            chunked_docs.append(
                {
                    "id": f"{page_doc['source']}:p{page_doc['page']}:c{idx}",
                    "text": chunk,
                    "metadata": {
                        "source": page_doc["source"],
                        "page": page_doc["page"],
                        "chunk_index": idx,
                    },
                }
            )

    return chunked_docs
