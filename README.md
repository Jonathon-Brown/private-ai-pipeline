# private-ai-pipeline

A fully local retrieval-augmented question-answering pipeline for PDF, DOCX, and
text documents. It ingests a folder of documents, embeds them locally, and answers
questions with a source citation (filename + page/chunk) for every claim.

## Private and offline by design

**Nothing leaves your machine.** Embeddings and generation run on a local
[Ollama](https://ollama.com) server; the vector store is a local
[Chroma](https://www.trychroma.com/) directory on disk. There are no cloud API
keys and no outbound calls — you can run the whole thing with Wi-Fi off. That is
the point: it is meant for confidential material (contracts, closing files,
client records) that must not be sent to a third-party API.

```
folder of docs ──> ingest.py ──> [chunk + embed locally] ──> Chroma vector store
                                                                      │
question ──> query.py ──> [embed query] ──> retrieve top-k ──> local LLM ──> answer + citations
```

- **Embeddings:** `nomic-embed-text` (via Ollama)
- **Generation:** `qwen3:8b` by default (dev), `qwen3:32b` for demos
- **Vector store:** Chroma (persistent, local, cosine)

---

## Install from zero (fresh Mac, Apple Silicon)

### 1. Command line tools + Homebrew

```bash
xcode-select --install    # git and compilers (click through the prompt)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zprofile
eval "$(/opt/homebrew/bin/brew shellenv)"
```

### 2. Ollama + Python 3.11

```bash
brew install ollama python@3.11
brew services start ollama          # local server at http://localhost:11434
```

### 3. Pull the models

```bash
ollama pull qwen3:8b                 # generation, ~5 GB (dev default)
ollama pull nomic-embed-text         # embeddings, ~275 MB
# optional, for higher-quality demos on a machine with plenty of RAM:
# ollama pull qwen3:32b              # ~20 GB
```

### 4. Clone and set up the pipeline

```bash
git clone https://github.com/<your-user>/private-ai-pipeline.git
cd private-ai-pipeline
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

That's it - no other services required.

---

## Install from zero - Windows 10/11

The same stack runs on Windows; only the setup commands differ.

### 1. Python 3.11

Install **Python 3.11 or 3.12** from
[python.org](https://www.python.org/downloads/windows/), and check
*"Add python.exe to PATH"* during setup. Use 3.11/3.12 specifically: **chromadb
ships prebuilt wheels for those versions**, whereas the newest Python (3.13+) may
lack wheels for some dependencies and would then require the Microsoft C++ Build
Tools to compile.

### 2. Ollama

Install the **Ollama for Windows** app from
[ollama.com/download](https://ollama.com/download). It runs a local server at
http://localhost:11434 automatically.

### 3. Pull the models

```powershell
ollama pull qwen3:8b
ollama pull nomic-embed-text
# optional: ollama pull qwen3:32b
```

### 4. Clone and set up the pipeline

```powershell
git clone https://github.com/<your-user>/private-ai-pipeline.git
cd private-ai-pipeline
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Then use the same commands as elsewhere in this README, but call **`python`**
instead of `python3`:

```powershell
python ingest.py sample_corpus
python query.py "What is a Closing Disclosure and when must the borrower receive it?" --db sample_corpus\.vectorstore
```

**Long paths (important):** Chroma stores its index under
`<corpus>\.vectorstore\...`. Windows' default 260-character path limit can break
ingestion of deeply-nested corpora. Either **enable long paths** (set
`HKLM\SYSTEM\CurrentControlSet\Control\FileSystem\LongPathsEnabled` to `1` in the
registry, or via Group Policy), or **keep the corpus folder near the drive root**
(e.g. `C:\corpus`).

---

## Quick start (runs on the bundled sample corpus)

The repo ships a small **public-domain** sample corpus (CFPB mortgage
disclosure PDFs) in `sample_corpus/`, so you can try it immediately:

```bash
source .venv/bin/activate
python ingest.py sample_corpus
python query.py "What is a Closing Disclosure and when must the borrower receive it?" \
    --db sample_corpus/.vectorstore
```

---

## Usage

### `ingest.py` — build the index

```bash
python ingest.py sample_corpus
```

Real output:

```
INFO OK   CFPB_Closing_Disclosure_cover_H-25C.pdf  (3 chunks)
INFO OK   CFPB_Closing_Disclosure_cover_H-25HI.pdf  (4 chunks)
INFO OK   CFPB_Guide_to_Loan-Estimate_and_Closing-Disclosure_forms.pdf  (224 chunks)
INFO OK   CFPB_blank_Closing_Disclosure_H-25.pdf  (41 chunks)
INFO OK   CFPB_blank_PACE_Closing_Disclosure_H-25K.pdf  (28 chunks)
INFO OK   CFPB_sample_Closing_Disclosure_H-25.pdf  (16 chunks)
INFO Scanned 6 file(s); ingested 6; 316 chunk(s); skipped 0.
INFO Vector store: .../sample_corpus/.vectorstore (collection 'documents')
INFO Skip log:     .../sample_corpus/.vectorstore/skipped.log
```

- Walks the folder recursively; extracts text from `.pdf`, `.docx`, and plain
  text (`.txt/.md/.csv/…`).
- Chunks with overlap and embeds each chunk locally.
- **Every skipped file is logged with a reason** (unsupported type, empty,
  encrypted PDF, no extractable text, embedding failure) to the console and
  `<store>/skipped.log`.
- The vector store defaults to `<folder>/.vectorstore`, so **pointing it at a
  new folder is the only change needed to index a different data set:**
  `python ingest.py /path/to/other/docs`.

Useful flags: `--db`, `--collection`, `--chunk-chars 1200`, `--chunk-overlap 200`,
`--embed-model nomic-embed-text`, `--ollama-url http://localhost:11434`.

### `query.py` — ask a question

```bash
python query.py "What is a Closing Disclosure and when must the borrower receive it?" \
    --db sample_corpus/.vectorstore
```

Real output:

```
=== ANSWER ===

A Closing Disclosure is a document that provides borrowers with detailed
information about the terms of their mortgage loan, including the total cost of
the loan, the amount financed, and other fees and charges. The borrower must
receive the Closing Disclosure at least three business days prior to
consummation [CFPB_Guide_to_Loan-Estimate_and_Closing-Disclosure_forms.pdf p59].

=== SOURCES (retrieved context, most relevant first) ===

[1] CFPB_Guide_to_Loan-Estimate_and_Closing-Disclosure_forms.pdf p99   <- ...  (cosine dist 0.199)
[2] CFPB_Closing_Disclosure_cover_H-25C.pdf p1                          <- ...  (cosine dist 0.199)
[3] CFPB_Guide_to_Loan-Estimate_and_Closing-Disclosure_forms.pdf p59   <- ...  (cosine dist 0.199)
... (top-k results)
```

- Answers **only** from retrieved context; if the answer isn't there it says so
  rather than guessing.
- Each claim is tagged with a citation (`[filename p<page>]` for PDFs,
  `[filename chunk<n>]` otherwise), and the ranked source list is printed so you
  can verify every one.
- Uses `qwen3:8b` by default. For a demo, switch models per-run:
  `CHAT_MODEL=qwen3:32b python query.py ... ` (or `--chat-model qwen3:32b`).

Useful flags: `--top-k 8` (default), `--chat-model`, `--embed-model`,
`--show-context`.

### `store_stats.py` — one-line index summary

```bash
python store_stats.py --db sample_corpus/.vectorstore
# vectorstore: 316 chunks from 6 files | manifest 0 docs -> ...
```

---

## Configuration notes

- **Model choice** lives in one place per script (`CHAT_MODEL`, default
  `qwen3:8b`). The 32B is far higher quality but needs ~20 GB RAM; keep it for
  demos, not day-to-day.
- **Embedding prefixes:** `nomic-embed-text` is trained with task prefixes, so
  chunks are embedded with `search_document:` and questions with `search_query:`
  (constants at the top of each script; blank them for models that don't use
  prefixes). If you change the embed model, re-ingest.
- **Memory tuning** for Ollama (keeping one model resident and freeing RAM when
  idle) is documented in [`OLLAMA_CONFIG.md`](OLLAMA_CONFIG.md).

---

## Limitations

- **No OCR for scanned PDFs.** Text is extracted with `pypdf`. A scanned,
  image-only PDF yields no text, so it is **skipped and logged** — it will not be
  indexed or searchable. Digitally-born PDFs work fine. Adding OCR (an
  OCRmyPDF preprocessing pass with a cached text layer) is the planned path but
  is not implemented here.
- **Top-k retrieval can't enumerate a whole corpus.** Queries retrieve the `k`
  most similar chunks (default 8), so this answers *point* questions well
  ("what are the payment terms?") but **cannot** answer aggregate/enumerative
  questions that require reading everything ("list every property in the
  corpus", "how many contracts mention X"). Those need a different approach
  (metadata filtering, map-reduce over all docs, or a SQL/graph layer), which
  this pipeline intentionally does not attempt.
- **Answers are only as good as retrieval.** If the relevant chunk isn't in the
  top-k, the model will (correctly) say it doesn't have the answer rather than
  hallucinate. Raise `--top-k` or tighten your question if that happens.
- **Local-model quality.** `qwen3:8b` is a small model; expect occasional
  paraphrase drift. Verify against the printed source citations for anything
  that matters.

---

## Sample corpus & licensing

`sample_corpus/` contains U.S. Consumer Financial Protection Bureau (CFPB)
mortgage-disclosure PDFs, which are **U.S. government works in the public
domain** and safe to redistribute. The standard Florida FAR/BAR AS-IS contract
and CR-6 riders are excellent test documents but are **copyrighted by Florida
Realtors / The Florida Bar and are not redistributed here** — download them
directly from [floridarealtors.org](https://www.floridarealtors.org) if you want
them in your own corpus.

The pipeline **code** is released under the MIT License — see
[`LICENSE`](LICENSE).
