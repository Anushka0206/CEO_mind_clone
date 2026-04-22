# CEO Mind

RAG-style Q&A over meeting transcripts: **LangGraph** pipelines, **Chroma** for the vector store, **OpenAI** for embeddings and chat, with a **Streamlit** UI. Answers are styled in a CEO persona (see `ceo_mind/graph.py`).

## Prerequisites

- Python 3.10+ recommended
- An [OpenAI API key](https://platform.openai.com/api-keys)

## Setup

1. Clone the repository and enter the project folder.

2. Create a virtual environment (optional but recommended):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   pip install streamlit chromadb langchain-chroma langchain-openai langchain-core langchain-text-splitters langgraph
   ```

   Optional (enables `python-dotenv` in `ceo_mind/env_load.py`):

   ```powershell
   pip install python-dotenv
   ```

4. Create a `.env` file in the **project root** (same folder as `streamlit_app.py`). **Do not commit this file** — it is listed in `.gitignore`.

   ```env
   OPENAI_API_KEY=sk-...
   ```

   Optional overrides (defaults are in `ceo_mind/graph.py`):

   ```env
   OPENAI_CHAT_MODEL=gpt-4o-mini
   OPENAI_EMBEDDING_MODEL=text-embedding-3-small
   ```

## Transcripts

- Put plain-text meeting notes as `*.txt` in a folder of your choice (or the project root).
- Filenames that start with `YYYY-MM-DD` (or contain `YYYYMMDD` / `YYYY-MM-DD` in the path) help date filtering and metadata.
- Optional filename prefixes for meeting type: `internal_`, `board_`, `sales_`, `partner_`, `vendor_`, `customer_`, `ops_`, `strategy_` (see `ceo_mind/ingest.py`).

## Run the web UI

From the project root:

```powershell
streamlit run streamlit_app.py
```

Use the sidebar to point at your transcript folder, run **Sync transcripts** to build/update the Chroma index, then ask questions in the chat.

## CLI

Index transcripts (incremental by default; `--full` rebuilds the collection):

```powershell
python -m ceo_mind.cli index --dir "C:\path\to\transcripts" --glob "*.txt"
```

Ask a question:

```powershell
python -m ceo_mind.cli ask "What are we prioritizing in BD?"
```

## Project layout

| Path | Role |
|------|------|
| `streamlit_app.py` | Streamlit app |
| `ceo_mind/graph.py` | LangGraph index + Q&A graphs, CEO system prompt |
| `ceo_mind/cli.py` | Command-line `index` / `ask` |
| `ceo_mind/ingest.py` | Chunking and metadata |
| `ceo_mind/incremental.py` | Incremental reindex manifest |
| `ceo_mind/env_load.py` | Loads `.env` into environment |
| `chroma_db/` | Local Chroma persistence (gitignored) |

## Security

- Never commit `.env` or API keys.
- If a key was ever pushed to GitHub, rotate it in the OpenAI dashboard and remove it from git history if needed.

## License

Add a license file if you want this repo to be clearly open source (e.g. MIT).
