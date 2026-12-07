import hashlib
import math
import re
from typing import List, Dict, Any, Optional
import chromadb
from openai import OpenAI, OpenAIError, RateLimitError, AuthenticationError


LOCAL_EMBEDDING_DIM = 512


def local_hash_embed(text: str, dim: int = LOCAL_EMBEDDING_DIM) -> List[float]:
    """Deterministic local L2-normalized bag-of-words/trigram embedding (no API required)."""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not tokens:
        return vec

    features: List[str] = list(tokens)
    for token in tokens:
        if len(token) >= 3:
            for i in range(len(token) - 2):
                features.append(token[i : i + 3])

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


class VectorStore:
    """ChromaDB vector store backed by OpenAI embeddings with local fallback."""

    def __init__(
        self,
        persist_dir: str = "chroma_db",
        collection_name: str = "rag_documents",
        embedding_model: str = "text-embedding-3-small",
        openai_client: Optional[OpenAI] = None,
        use_local: bool = False,
    ):
        self.persist_dir = persist_dir
        self.use_local = use_local
        self.collection_name = (
            f"{collection_name}_local" if use_local else collection_name
        )
        self.embedding_model = embedding_model
        if openai_client is not None:
            self.openai_client = openai_client
        elif self.use_local:
            self.openai_client = None
        else:
            try:
                self.openai_client = OpenAI()
            except OpenAIError as exc:
                print(
                    f"Warning: OpenAI client unavailable ({exc}). "
                    "Falling back to local embeddings."
                )
                self.openai_client = None
                self.use_local = True
                if not self.collection_name.endswith("_local"):
                    self.collection_name = f"{self.collection_name}_local"
        self.chroma_client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name
        )

    def _switch_to_local(self) -> None:
        if not self.use_local:
            self.use_local = True
            if not self.collection_name.endswith("_local"):
                self.collection_name = f"{self.collection_name}_local"
            self.collection = self.chroma_client.get_or_create_collection(
                name=self.collection_name
            )

    def _embed(self, texts: List[str]) -> List[List[float]]:
        if self.use_local or self.openai_client is None:
            return [local_hash_embed(t) for t in texts]
        try:
            response = self.openai_client.embeddings.create(
                model=self.embedding_model,
                input=texts,
            )
            return [item.embedding for item in response.data]
        except (RateLimitError, AuthenticationError, OpenAIError) as exc:
            print(
                f"Warning: OpenAI embeddings unavailable ({exc}). "
                "Falling back to local embeddings."
            )
            self._switch_to_local()
            return [local_hash_embed(t) for t in texts]

    def reset(self) -> None:
        """Delete and recreate the vector collection."""
        try:
            self.chroma_client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name
        )

    def count(self) -> int:
        """Return the number of indexed chunks."""
        return self.collection.count()

    def index_chunks(
        self,
        chunks: List[Dict[str, Any]],
        batch_size: int = 64,
    ) -> int:
        """Embed and upsert document chunks into ChromaDB."""
        if not chunks:
            return 0

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            ids = [c["id"] for c in batch]
            texts = [c["text"] for c in batch]
            metadatas = [c["metadata"] for c in batch]
            embeddings = self._embed(texts)

            self.collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
                embeddings=embeddings,
            )

        return len(chunks)

    def query(self, query_text: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """Retrieve the top_k most relevant chunks for a query."""
        if self.count() == 0:
            return []

        query_embedding = self._embed([query_text])[0]
        total = self.count()
        if total == 0:
            return []

        n_results = min(top_k, total)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        matches: List[Dict[str, Any]] = []
        for doc_id, text, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            matches.append(
                {
                    "id": doc_id,
                    "text": text,
                    "metadata": metadata or {},
                    "distance": distance,
                }
            )

        return matches
