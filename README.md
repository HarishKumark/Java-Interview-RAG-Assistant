# Java Interview RAG Assistant

A local Retrieval-Augmented Generation (RAG) application designed to help developers prepare for Java and backend engineering interviews. It retrieves relevant information from a collection of technical knowledge documents and uses a locally hosted language model to generate context-aware answers with source references.

The project demonstrates a complete RAG workflow using Python, LangChain, Ollama and ChromaDB, with both manual and LangChain Expression Language (LCEL) implementations.

## Features

- Dynamic loading of multiple text documents using UnstructuredLoader.
- Recursive text splitting with configurable chunk size and overlap in the ingestion code.
- Local embedding generation using `nomic-embed-text`.
- Persistent vector storage using ChromaDB.
- Semantic similarity search with distance scores.
- Answer generation using the local `qwen3:1.7b` model.
- Manual RAG and LCEL-based RAG implementations.
- Retrieval of source filenames and distance scores alongside generated answers in the source-aware chain.
- Prompt instructions for handling questions that cannot be answered from the retrieved context.
- No paid LLM API or cloud vector database required for the local workflow.

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python 3.12+ | Application development |
| LangChain | RAG pipeline and component orchestration |
| LCEL | Composable retrieval and generation workflows |
| Ollama | Local embedding and language model execution |
| nomic-embed-text | Text embeddings (768 dimensions in this project) |
| Qwen3 1.7B | Answer generation |
| ChromaDB | Local persistent vector database |
| Unstructured | Document loading and processing |
| uv | Dependency management and virtual environment |

## Architecture

### 1. Document ingestion

```mermaid
flowchart TD
    A[Java and backend knowledge documents] --> B[UnstructuredLoader]
    B --> C[RecursiveCharacterTextSplitter]
    C --> D[Ollama embeddings: nomic-embed-text]
    D --> E[(Local ChromaDB)]
```

The ingestion pipeline loads text files, splits them into smaller chunks, generates embeddings and stores the vectors together with their original text and metadata in ChromaDB.

### 2. Retrieval and answer generation

```mermaid
flowchart TD
    A[User question] --> B[Ollama query embedding]
    B --> C[ChromaDB similarity search]
    DB[(Stored document vectors)] --> C
    C --> D[Top matching document chunks]
    D --> E[Format retrieved context]
    D --> F[Extract source metadata and scores]
    A --> G[Prompt template]
    E --> G
    G --> H[Ollama: Qwen3 1.7B]
    H --> I[Generated answer]
    I --> J[Answer and retrieved sources]
    F --> J
```

The LCEL implementation preserves the retrieved documents throughout the chain, allowing the application to prepare context and source information without repeating the vector search.

## Project Structure

Key files and directories:

```text
Java-Interview-RAG-Assistant/
├── data/
│   ├── java.txt
│   ├── springboot.txt
│   ├── microservices.txt
│   └── database.txt
├── ingestion.py
├── retrieval.py
├── RAG_Main.py
├── RAG_Main_With_LCEL.py
├── chroma_langchain_db/       # Generated locally during ingestion
├── .env                      # Local configuration (not committed)
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

## Prerequisites

- Python 3.12 or later (compatible with the project's dependencies)
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [Ollama](https://ollama.com/download)
- Git

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/HarishKumark/Java-Interview-RAG-Assistant.git
cd Java-Interview-RAG-Assistant
```

### 2. Install dependencies

```bash
uv sync
```

If `python-dotenv` is not yet declared in `pyproject.toml`, add it with `uv add python-dotenv`.

### 3. Download the Ollama models

```bash
ollama pull nomic-embed-text
ollama pull qwen3:1.7b
```

Ensure Ollama is running. On Windows, the Ollama desktop application normally starts the local server automatically. If it is not running, start it with `ollama serve` in a separate terminal.

### 4. Configure the application

Create a `.env` file in the project root:

```dotenv
COLLECTION_NAME=java_interview
```

The same collection name, embedding model and persistence directory must be used for ingestion and retrieval. No Pinecone or OpenAI API key is required for this local workflow.

### 5. Run document ingestion

Make sure the knowledge documents are available in the `data/` directory, then run:

```bash
uv run python ingestion.py
```

This creates or opens the local ChromaDB collection and stores the document chunks and their embeddings in `chroma_langchain_db/`.

Run ingestion once for an initial setup. Repeated ingestion may create duplicate records until stable document IDs and update handling are implemented.

### 6. Test semantic retrieval

```bash
uv run python retrieval.py
```

Enter a technical question to inspect matching document chunks and distance scores. Lower Chroma distance scores indicate closer vector matches; they are not confidence percentages.

### 7. Run the RAG assistant

**Manual RAG implementation (without LCEL):**

```bash
uv run python RAG_Main.py
```

**LCEL-based RAG implementation:**

```bash
uv run python RAG_Main_With_LCEL.py
```

## RAG Configuration

| Setting | Default used in the project |
| --- | --- |
| Embedding model | `nomic-embed-text` |
| Embedding dimensions | 768 |
| Language model | `qwen3:1.7b` |
| Chunk size | 200 characters |
| Chunk overlap | 40 characters |
| Top-k retrieval | 3 |
| LLM temperature | 0 |
| Chroma persistence directory | `./chroma_langchain_db` |
| Collection name | `COLLECTION_NAME` from `.env` |

The chunking and retrieval settings are initial learning configurations, not benchmarked production defaults.

## Example Usage

**Question:** Which Java collection supports concurrent access by multiple threads?

Illustrative output:

```text
Answer:
ConcurrentHashMap supports concurrent access by multiple threads.
Unlike HashMap, it is designed for concurrent operations.

Retrieved sources:
Filename: java.txt
Distance: 0.2100
```

Actual answers, filenames and distance scores depend on the indexed documents and model output. Retrieved sources identify the chunks made available to the model; they do not prove that every claim is supported by those chunks.

### Sample Questions

| Topic | Question |
| --- | --- |
| Core Java | What is the difference between HashMap and ConcurrentHashMap? |
| Concurrency | How can I execute tasks asynchronously in Java? |
| Spring Boot | What is dependency injection? |
| Microservices | How does a circuit breaker help prevent cascading failures? |
| Databases | How can database indexes improve query performance? |
| Out-of-scope | What is the capital of France? |

The assistant is instructed to respond that it does not know when the retrieved context does not contain the answer.

## Manual RAG vs LCEL

| Manual implementation | LCEL implementation |
| --- | --- |
| Executes each RAG step explicitly | Composes components using the pipe operator |
| Easy to inspect individual steps | Reusable and composable pipeline |
| Manually manages intermediate values | Preserves intermediate data using `RunnablePassthrough.assign()` |

Both approaches demonstrate the same core retrieval and generation process.

## Limitations

- Answer quality depends on the coverage and quality of the knowledge documents.
- The small local Qwen3 model may produce incomplete or unsupported answers despite prompt instructions.
- Top-k similarity search may return irrelevant or repetitive chunks.
- Repeated ingestion may introduce duplicates without deterministic document IDs.
- This is a learning and portfolio project, not a production-ready system.
- The first installation and model downloads require internet access. Local inference and storage can work offline once dependencies and models are available, provided optional cloud integrations are disabled.

## Roadmap

- [ ] Centralise configuration and improve project structure.
- [ ] Add deterministic document IDs and incremental ingestion.
- [ ] Introduce metadata filtering by interview topic.
- [ ] Add relevance thresholds and improve source citations.
- [ ] Support PDF and Markdown documents.
- [ ] Add conversational RAG with follow-up questions.
- [ ] Add unit tests, integration tests and RAG evaluation.
- [ ] Explore hybrid search and reranking.
- [ ] Expose the assistant through a FastAPI REST API.
- [ ] Build a simple user interface using Streamlit.
- [ ] Add Docker and GitHub Actions CI.
- [ ] Explore agentic RAG using LangGraph and MCP integration.

## Useful Resources

- [LangChain documentation](https://docs.langchain.com/)
- [LangChain Chroma integration](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma)
- [Ollama](https://ollama.com/)
- [ChromaDB documentation](https://docs.trychroma.com/)
- [uv documentation](https://docs.astral.sh/uv/)

## Author

[HarishKumark](https://github.com/HarishKumark)

Developed as a hands-on AI engineering learning project focused on Retrieval-Augmented Generation, local LLMs, vector databases and backend application development.
