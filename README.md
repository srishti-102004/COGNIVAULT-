<p align="center"><img src="assets/logo-lockup-light.svg" alt="Cognivault" width="320"></p>

# Cognivault — Intelligence That Stays Yours.

Private, offline-first document intelligence: import your documents, ask questions, and get
answers that cite the exact passages they came from. Everything runs on your computer.

## Features

| Page | What it does |
|---|---|
| Dashboard | Workspace overview and model status |
| Knowledge Library | Import PDF/DOCX/TXT/MD/CSV/XLSX, duplicate and changed-file detection, delete, index health and repair |
| Document Chat | Streamed, citation-validated answers with an Evidence panel per source; chat history; export to Markdown/PDF |
| Search Explorer | Semantic, BM25 and hybrid search with a RAG Inspector (scores, ranks, timings per stage) |
| Compare Documents | Added/removed/reworded sentences and *possible* contradictions (numbers, negation), with locations |
| Learning Studio | Summary, revision notes, flashcards (CSV for Anki), quiz, glossary; every item must cite a real passage |
| Knowledge Map | Topic graph from your passages; open the passages behind any topic or link |
| Evaluation Lab | Compares BM25 / semantic / hybrid on a synthetic dataset: Hit@K, Recall@K, MRR, abstention, latency, optional end-to-end citation check |
| Privacy & Offline | Model status, data locations, delete controls, honest limits |
| Settings | Theme, chunking, retrieval, models, strictness |

Streamed text is a draft: citations are validated after generation and the final answer replaces it.
Study material and comparisons are heuristic aids; always check the cited sources.

## 1. Requirements

- Python 3.10+ (developed on 3.13), about 4 GB free disk, 8 GB RAM recommended, no GPU needed.
- Internet is needed **once**, to install packages and download models. Afterwards it runs offline.

## 2. Setup (one time, needs internet)

```bash
# 1) unzip cognivault.zip, then open a terminal inside the cognivault folder
cd cognivault

# 2) create an isolated environment
python -m venv .venv
# Windows:   .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 3) install dependencies
pip install -r requirements.txt

# 4) download the embedding model (explicit, one time)
python scripts/download_models.py

# 5) install Ollama from https://ollama.com, then pull a small model
ollama pull llama3.2:3b
```

## 3. Run

```bash
ollama serve                # skip if Ollama already runs in the background
streamlit run app.py        # opens http://localhost:8501
```

Then: **create a workspace** (sidebar) → **Knowledge Library** → upload files → **Index** →
**Document Chat** → ask a question → open the *Evidence* panels to read the supporting passages.

No model yet? Keyword (BM25) search works without any model. Choose *hashing* in Settings only
for testing; it is lexical, not semantic, and is never selected automatically.

## 4. Offline operation

**What needs internet (one time only):** `pip install`, downloading the embedding model, and `ollama pull`.
After those, Cognivault needs no internet at all.

**No internet when you reach the model step?** Either connect to any network (a phone hotspot is
enough) and run `python scripts/download_models.py`, or get the model folder from another device
and install it without internet:

```bash
python scripts/download_models.py --from-folder D:\all-MiniLM-L6-v2
```

**Prove it works offline:**

```bash
python scripts/download_models.py --check    # loads the model with the network blocked
```

Then switch Wi-Fi off, run `streamlit run app.py` and use the app normally.

How offline is enforced:
- A **network guard** starts with the app and refuses every connection except to this computer
  (including DNS lookups for public sites). Blocked attempts are listed on the Privacy page.
  It protects the Cognivault process only; it is not a firewall for the rest of your computer.
  (Set `COGNIVAULT_ALLOW_NETWORK=1` to switch it off - not recommended.)
- No cloud LLM/embedding APIs, telemetry, external fonts, scripts or images.
- Ollama is reached only on `localhost`/`127.0.0.1`; any other host is rejected, and the HTTP
  session ignores proxy environment variables.
- Models are never downloaded by the app. Only `scripts/download_models.py` uses the internet.
- Imported files are stored **unencrypted** in `vault_data/`. Use full-disk encryption for stronger
  protection. Offline use reduces exposure; it is not a guarantee of complete security.

Data location: `vault_data/` next to `app.py` (override with the `COGNIVAULT_HOME` environment variable).

## 5. Supported formats

PDF (text-based; page numbers kept), DOCX (heading sections, tables), TXT, MD, CSV, XLSX (rows
grouped into passages). Limit 50 MB per file (Settings). Scanned PDFs need OCR, which is not included.

## 6. Architecture

```
app.py                       Streamlit UI (pages)
cognivault/ui/theme.py       brand CSS/logo helpers (local only)
cognivault/core/
  ingest.py chunking.py      extraction with page/section metadata, overlap-aware chunking
  embeddings.py              local sentence-transformers (lazy, local_files_only) / hashing
  index.py                   FAISS vectors + incremental BM25
  retrieval.py               semantic, BM25, hybrid (RRF/weighted), optional reranker, full trace
  prompting.py injection.py  fenced untrusted-data prompts, delimiter neutralising, injection flags
  llm.py                     Ollama client (loopback only, streaming)
  answering.py citations.py  evidence check, abstention, citation + quote validation
  db.py vault.py             SQLite persistence and the service that ties everything together
  compare.py learning.py     document comparison; grounded study material
  knowledge_map.py           topics/relationships with supporting passages
  evaluation.py export.py    reproducible metrics (data/eval/synthetic.json); Markdown/PDF/CSV export
tests/                       pytest suite
```

## 7. Tests

```bash
python -m pytest
```

Covers ingestion, chunking, retrieval, ranking, citation validation, abstention, duplicate
detection, incremental indexing, deletion, persistence, prompt-injection handling and the Ollama
client. Tests use stand-in embedders/LLMs and block non-loopback network connections.

## 8. Limitations

- Answer quality depends on the local model; small models can miss details. Verify against the cited passages.
- Evidence checks are heuristics (keyword coverage / similarity), not proofs.
- Injection detection is a heuristic aid; the main defence is the data/instruction prompt structure plus citation validation.
- The bundled evaluation set is small (21 questions, 4 short documents). Use it to compare modes and to check for regressions, not as a benchmark. Run it yourself with your real embedding model; results are never pre-filled.
- Contradiction detection and the Knowledge Map are heuristics (no deep language understanding).

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| "Embedding model not installed" | Run `python scripts/download_models.py` while online, or `--from-folder PATH` with a copied model folder |
| `getaddrinfo failed` while downloading | No internet on this computer: connect to a network, or use `--from-folder` |
| "Cannot reach Ollama" | Run `ollama serve`; check Settings → host is `http://127.0.0.1:11434` |
| "Model ... is not installed" | `ollama pull <model name from Settings>` |
| Very slow answers | Use a smaller model (`llama3.2:3b`), lower Top K or max answer tokens |
| Out of memory while embedding | Lower the embedding batch size via a smaller chunk size / fewer files at once |
| Index looks wrong | Knowledge Library → Index health → Repair / rebuild |
| Port busy | `streamlit run app.py --server.port 8502` |
