# GraphRAG over Research Papers

A modular research-paper question-answering system
combining traditional RAG, graph-based retrieval,
and hybrid retrieval.

## Technology

- Python
- PostgreSQL
- SQLAlchemy
- PyMuPDF
- FAISS
- Hosted Embedding API
- Pydantic
- Alembic
- pytest
- Ruff

## Setup

### 1. Create virtual environment

python -m venv .venv

### 2. Activate environment

Windows:

.venv\Scripts\activate

Linux/macOS:

source .venv/bin/activate

### 3. Install dependencies

uv sync

### 4. Configure environment

Copy .env.example to .env.

### 5. Start PostgreSQL

docker compose up -d

### 6. Verify PostgreSQL

docker compose ps

### 7. Run application database check

python -c "from src.storage.database import check_database_connection; print(check_database_connection())"

## Development

Run tests:

uv run pytest -v

Run linting:

uv run ruff check .

Format code:

uv run ruff format .
