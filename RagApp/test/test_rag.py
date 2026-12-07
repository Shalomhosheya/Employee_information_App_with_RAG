from types import SimpleNamespace
import pytest

from rag.loader import load_pdf
from rag.chunker import chunk_text, chunk_documents
from rag.vector_store import VectorStore
from rag.pipeline import RAGPipeline


def test_chunk_text_splits_with_overlap():
    text = " ".join(f"word{i}" for i in range(100))
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)


def test_chunk_text_invalid_params():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=100, chunk_overlap=100)


def test_chunk_documents_preserves_metadata():
    pages = [
        {"text": "Alpha beta gamma. " * 20, "source": "doc.pdf", "page": 2}
    ]
    chunks = chunk_documents(pages, chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 1
    for idx, chunk in enumerate(chunks):
        assert chunk["id"] == f"doc.pdf:p2:c{idx}"
        assert chunk["metadata"]["source"] == "doc.pdf"
        assert chunk["metadata"]["page"] == 2
        assert chunk["metadata"]["chunk_index"] == idx


def test_load_pdf_reads_employee_handbook():
    pages = load_pdf("documents/Employee-Handbook.pdf")
    assert len(pages) > 0
    assert pages[0]["source"] == "Employee-Handbook.pdf"
    assert pages[0]["page"] >= 1
    assert len(pages[0]["text"]) > 0


def test_pipeline_with_mocked_openai(tmp_path):
    class FakeEmbeddings:
        def create(self, model, input):
            data = [
                SimpleNamespace(embedding=[float(len(t) % 10 + 1), 0.5, 0.25])
                for t in input
            ]
            return SimpleNamespace(data=data)

    class FakeCompletions:
        def create(self, model, messages, temperature):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Employees get 15 days of leave [handbook.pdf, page 1]."
                        )
                    )
                ]
            )

    fake_openai = SimpleNamespace(
        embeddings=FakeEmbeddings(),
        chat=SimpleNamespace(completions=FakeCompletions()),
    )

    store = VectorStore(
        persist_dir=str(tmp_path / "chroma"),
        collection_name="test_collection",
        openai_client=fake_openai,
    )
    pipeline = RAGPipeline(openai_client=fake_openai, vector_store=store)

    chunks = chunk_documents(
        [
            {
                "text": "Full-time employees receive 15 days of paid leave annually.",
                "source": "handbook.pdf",
                "page": 1,
            }
        ]
    )
    count = store.index_chunks(chunks)
    assert count == 1
    assert store.count() == 1

    result = pipeline.ask("How many days of leave do employees get?")
    assert "15 days" in result["answer"]
    assert result["sources"][0]["source"] == "handbook.pdf"
    assert result["sources"][0]["page"] == 1


def test_pipeline_detects_gemini_api_key(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    pipeline = RAGPipeline(persist_dir=str(tmp_path / "chroma"))
    assert pipeline.provider == "gemini"
    assert pipeline.use_local is False
    assert pipeline.chat_model == "gemini-2.5-flash"
    assert pipeline.vector_store.embedding_model == "gemini-embedding-001"
    assert pipeline.vector_store.collection_name == "rag_documents_gemini"
