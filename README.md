# Employee Information App with RAG

A repository containing two complementary Retrieval-Augmented Generation (RAG) implementations for enterprise HR and employee information retrieval, along with a comparative technical research paper.

## Repository Structure

```text
Employee_information_App_with_RAG/
├── RagApp/                                          # Modular, framework-free Python CLI
│   ├── documents/                                   # Source PDFs (Employee-Handbook.pdf)
│   ├── rag/                                         # Core loader, chunker, vector store, pipeline
│   ├── test/                                        # Pytest unit & integration tests
│   ├── main.py                                      # CLI entry point
│   ├── requirements.txt
│   └── README.md
├── RagApp2/                                         # LangChain + Colab notebook prototype
│   └── RagSystem.ipynb
├── RAG_Architecture_Comparative_Research_Paper.docx # LinkedIn technical research paper
└── README.md
```

## Implementations

### 1. [RagApp](./RagApp) — Production-Style Python CLI
- **Stack**: `openai`, `chromadb`, `pypdf`, `python-dotenv` (no orchestration framework)
- **Highlights**:
  - Page-level PDF extraction with `source` and `page` metadata (`Employee-Handbook.pdf` → 84 chunks)
  - Boundary-aware overlapping chunker (`chunk_size=1000`, `chunk_overlap=200`) with deterministic IDs
  - Multi-provider routing: OpenAI (`text-embedding-3-small`, `gpt-4o-mini`), Gemini via OpenAI-compatible endpoint (`gemini-embedding-001`, `gemini-2.5-flash` with `NotFoundError` model discovery), and a 512-dim offline local hash embedding fallback
  - Provider-isolated ChromaDB collections (`rag_documents`, `rag_documents_gemini`, `rag_documents_local`)
  - Inline `[source, page X]` citations and `pytest` suite

See [RagApp/README.md](./RagApp/README.md) for setup and CLI usage.

### 2. [RagApp2](./RagApp2) — LangChain Colab Notebook Prototype
- **Stack**: `langchain`, `langchain-community`, `langchain-text-splitters`, `langchain-huggingface`, `sentence-transformers`, `chromadb`, `langchain-google-genai`
- **Highlights**:
  - Interactive Google Colab notebook ([RagSystem.ipynb](./RagApp2/RagSystem.ipynb))
  - `DirectoryLoader` + `TextLoader` ingestion and `RecursiveCharacterTextSplitter` (`chunk_size=500`, `chunk_overlap=50`)
  - Local dense embeddings via `sentence-transformers/all-MiniLM-L6-v2` persisted in ChromaDB (`talentloop_db`)
  - `ChatGoogleGenerativeAI` (`gemini-3.5-flash-lite`) with strict `"I don't know."` grounding prompt

## Comparative Research Paper

- [RAG_Architecture_Comparative_Research_Paper.docx](./RAG_Architecture_Comparative_Research_Paper.docx) — Compares `RagApp` and `RagApp2` across orchestration, dependencies, chunking, vector store isolation, API resilience, and secret hygiene.

## Author

- **Shalom Hosheya Jayathilaka** — Software Engineer
- Email: shalomhosheya37@gmail.com
- GitHub: [Shalomhosheya/Employee_information_App_with_RAG](https://github.com/Shalomhosheya/Employee_information_App_with_RAG)
