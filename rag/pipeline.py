from typing import Dict, Any, List, Optional
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, AuthenticationError

from .loader import load_documents
from .chunker import chunk_documents
from .vector_store import VectorStore


SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions strictly based on the "
    "provided document context. If the answer cannot be found in the context, "
    "say clearly that the provided documents do not contain that information. "
    "Cite sources inline using [source, page X] when referencing facts."
)


class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation pipeline."""

    def __init__(
        self,
        persist_dir: str = "chroma_db",
        collection_name: str = "rag_documents",
        embedding_model: str = "text-embedding-3-small",
        chat_model: str = "gpt-4o-mini",
        openai_client: Optional[OpenAI] = None,
        vector_store: Optional[VectorStore] = None,
        use_local: bool = False,
    ):
        load_dotenv()
        self.use_local = use_local
        self.openai_client = openai_client or OpenAI()
        self.chat_model = chat_model
        self.vector_store = vector_store or VectorStore(
            persist_dir=persist_dir,
            collection_name=collection_name,
            embedding_model=embedding_model,
            openai_client=self.openai_client,
            use_local=use_local,
        )

    def ingest(
        self,
        documents_dir: str = "documents",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        rebuild: bool = False,
    ) -> int:
        """Load PDFs from documents_dir, chunk them, and index them."""
        if rebuild:
            self.vector_store.reset()

        pages = load_documents(documents_dir)
        chunks = chunk_documents(
            pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        return self.vector_store.index_chunks(chunks)

    def _extractive_fallback(
        self, matches: List[Dict[str, Any]]
    ) -> str:
        excerpts: List[str] = []
        for match in matches:
            meta = match["metadata"]
            source = meta.get("source", "unknown")
            page = meta.get("page", "?")
            excerpts.append(f"[{source}, page {page}]\n{match['text']}")
        return (
            "OpenAI API generation is unavailable (no credits/local mode). "
            "Most relevant excerpts:\n\n" + "\n\n---\n\n".join(excerpts)
        )

    def ask(self, question: str, top_k: int = 4) -> Dict[str, Any]:
        """Retrieve relevant context and generate a grounded answer."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty")

        matches = self.vector_store.query(cleaned_question, top_k=top_k)
        if not matches:
            return {
                "answer": "No indexed documents found. Please ingest documents first.",
                "sources": [],
            }

        context_blocks: List[str] = []
        sources: List[Dict[str, Any]] = []
        for match in matches:
            meta = match["metadata"]
            source = meta.get("source", "unknown")
            page = meta.get("page", "?")
            context_blocks.append(f"[{source}, page {page}]\n{match['text']}")
            sources.append(
                {
                    "source": source,
                    "page": page,
                    "distance": match.get("distance"),
                }
            )

        if self.use_local or self.vector_store.use_local:
            return {
                "answer": self._extractive_fallback(matches),
                "sources": sources,
            }

        context_str = "\n\n---\n\n".join(context_blocks)
        user_prompt = (
            f"Context:\n{context_str}\n\n"
            f"Question: {cleaned_question}\n\n"
            "Answer based on the context above:"
        )

        try:
            response = self.openai_client.chat.completions.create(
                model=self.chat_model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
            )
            answer = (response.choices[0].message.content or "").strip()
        except (RateLimitError, AuthenticationError) as exc:
            print(
                f"Warning: OpenAI chat completion unavailable ({exc}). "
                "Returning retrieved excerpts."
            )
            answer = self._extractive_fallback(matches)

        return {
            "answer": answer,
            "sources": sources,
        }
