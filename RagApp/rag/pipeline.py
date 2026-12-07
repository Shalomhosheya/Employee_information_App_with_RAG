import os
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError, RateLimitError, AuthenticationError, NotFoundError

from .loader import load_documents
from .chunker import chunk_documents
from .vector_store import VectorStore


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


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
        embedding_model: Optional[str] = None,
        chat_model: Optional[str] = None,
        openai_client: Optional[OpenAI] = None,
        vector_store: Optional[VectorStore] = None,
        use_local: bool = False,
    ):
        load_dotenv()
        self.use_local = use_local
        self.provider = "local" if use_local else "openai"

        if openai_client is not None:
            self.openai_client = openai_client
            embedding_model = embedding_model or "text-embedding-3-small"
            chat_model = chat_model or "gpt-4o-mini"
        elif self.use_local:
            self.openai_client = None
            embedding_model = embedding_model or "text-embedding-3-small"
            chat_model = chat_model or "gpt-4o-mini"
        elif os.getenv("OPENAI_API_KEY"):
            self.openai_client = OpenAI()
            embedding_model = embedding_model or "text-embedding-3-small"
            chat_model = chat_model or "gpt-4o-mini"
        elif os.getenv("GEMINI_API_KEY"):
            self.provider = "gemini"
            self.openai_client = OpenAI(
                api_key=os.getenv("GEMINI_API_KEY"),
                base_url=GEMINI_BASE_URL,
            )
            collection_name = f"{collection_name}_gemini"
            embedding_model = embedding_model or "gemini-embedding-001"
            chat_model = chat_model or "gemini-2.5-flash"
        else:
            print(
                "Warning: Neither OPENAI_API_KEY nor GEMINI_API_KEY is set. "
                "Falling back to local mode."
            )
            self.openai_client = None
            self.use_local = True
            self.provider = "local"
            embedding_model = embedding_model or "text-embedding-3-small"
            chat_model = chat_model or "gpt-4o-mini"

        self.chat_model = chat_model
        self.vector_store = vector_store or VectorStore(
            persist_dir=persist_dir,
            collection_name=collection_name,
            embedding_model=embedding_model,
            openai_client=self.openai_client,
            use_local=self.use_local,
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

        if self.use_local or self.openai_client is None:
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
        except NotFoundError as exc:
            answer = self._retry_with_available_model(
                user_prompt, matches, exc
            )
        except (RateLimitError, AuthenticationError, OpenAIError) as exc:
            print(
                f"Warning: LLM chat completion unavailable ({exc}). "
                "Returning retrieved excerpts."
            )
            answer = self._extractive_fallback(matches)

        return {
            "answer": answer,
            "sources": sources,
        }

    def _retry_with_available_model(
        self,
        user_prompt: str,
        matches: List[Dict[str, Any]],
        original_exc: Exception,
    ) -> str:
        """Discover an available chat model from the provider and retry once."""
        try:
            models = [
                m.id
                for m in self.openai_client.models.list()
                if "embedding" not in m.id.lower()
                and "imagen" not in m.id.lower()
                and "veo" not in m.id.lower()
                and "tts" not in m.id.lower()
                and m.id != self.chat_model
            ]
            # Prefer flash models first
            flash_models = [m for m in models if "flash" in m.lower()]
            candidates = flash_models + [m for m in models if m not in flash_models]

            for candidate in candidates[:5]:
                try:
                    response = self.openai_client.chat.completions.create(
                        model=candidate,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=0.2,
                    )
                    self.chat_model = candidate
                    return (response.choices[0].message.content or "").strip()
                except NotFoundError:
                    continue
        except OpenAIError:
            pass

        print(
            f"Warning: LLM chat completion unavailable ({original_exc}). "
            "Returning retrieved excerpts."
        )
        return self._extractive_fallback(matches)
