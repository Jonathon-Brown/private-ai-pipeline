#!/usr/bin/env python3
"""
query.py - Ask a question against a locally-ingested corpus (private RAG).

Embeds the question locally (Ollama), retrieves the most relevant chunks from
the local Chroma store, and asks the local chat model to answer using ONLY those
chunks. Every claim in the answer is grounded to a source: the model is required
to cite [filename p<page>] or [filename chunk<n>], and the full source list for
the retrieved context is printed underneath so you can verify each citation.

    python3 query.py "What are the payment terms?" --db /path/to/client/.vectorstore

Nothing leaves the machine.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")

# Generation model. 36 GB unified memory is too tight to run the 32B while other
# apps are open, so the DEV DEFAULT is the 8B; the 32B is DEMO-ONLY.
#   dev  (default):  qwen3:8b   (~5 GB, coexists with Lightroom/Photoshop)
#   demo:            qwen3:32b  (~20 GB, run only when the workstation is free)
# Override per-run:  CHAT_MODEL=qwen3:32b python3 query.py ...   (or --chat-model)
DEFAULT_CHAT_MODEL = os.environ.get("CHAT_MODEL", "qwen3:8b")

DEFAULT_COLLECTION = os.environ.get("COLLECTION", "documents")
DEFAULT_TOP_K = int(os.environ.get("TOP_K", "8"))

# Must match ingest.py: nomic-embed-text expects "search_query: " on questions
# (paired with "search_document: " on chunks). Blank it for non-prefix models.
EMBED_QUERY_PREFIX = os.environ.get("EMBED_QUERY_PREFIX", "search_query: ")

SYSTEM_PROMPT = (
    "You are a careful assistant answering ONLY from the provided context.\n"
    "Rules:\n"
    "1. Use only facts found in the CONTEXT blocks. If the answer is not in the "
    "context, say: 'I don't have that in the provided documents.'\n"
    "2. After EVERY claim, cite the source it came from using the exact tag shown "
    "in that block's header, e.g. [contract.pdf p3] or [notes.txt chunk2].\n"
    "3. Do not invent citations or merge sources. One tag per fact.\n"
    "4. Be concise."
)


def embed(url: str, model: str, text: str) -> list[float]:
    body = json.dumps({"model": model, "prompt": text}).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + "/api/embeddings", data=body,
                                headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    emb = payload.get("embedding")
    if not emb:
        raise RuntimeError(f"empty embedding from Ollama for model {model}")
    return emb


THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove any <think>...</think> reasoning trace so a demo sees only the
    answer + citations. Belt-and-suspenders alongside the API-level think=False."""
    return THINK_TAG_RE.sub("", text).strip()


def chat(url: str, model: str, system: str, user: str) -> str:
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "think": False,   # Qwen3 is a hybrid reasoning model; hide the trace.
    }).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + "/api/chat", data=body,
                                headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return strip_thinking(payload.get("message", {}).get("content", ""))


def tag_for(meta: dict) -> str:
    """Human-readable citation tag: 'filename p3' or 'filename chunk7'."""
    name = meta.get("filename") or meta.get("source") or "unknown"
    loc = meta.get("location") or (meta.get("page") or f"chunk{meta.get('chunk', '?')}")
    return f"{name} {loc}"


def main(argv: list[str] | None = None) -> int:
    # Force UTF-8 output so non-ASCII answers don't crash on a Windows console /
    # redirected stdout (which otherwise falls back to the locale code page).
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Query a local RAG corpus.")
    ap.add_argument("question", help="Your question, quoted.")
    ap.add_argument("--db", required=True,
                    help="Vector store path (the folder's .vectorstore).")
    ap.add_argument("--collection", default=DEFAULT_COLLECTION)
    ap.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    ap.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    ap.add_argument("--chat-model", default=DEFAULT_CHAT_MODEL)
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--show-context", action="store_true",
                    help="Print the retrieved chunk text, not just the source list.")
    args = ap.parse_args(argv)

    db_path = Path(args.db).expanduser().resolve()
    if not db_path.exists():
        print(f"error: vector store not found: {db_path}", file=sys.stderr)
        return 2

    try:
        import chromadb
    except ImportError:
        print("error: chromadb not installed (pip install chromadb)", file=sys.stderr)
        return 3

    client = chromadb.PersistentClient(path=str(db_path))
    try:
        collection = client.get_collection(args.collection)
    except Exception:
        print(f"error: collection '{args.collection}' not found in {db_path}",
              file=sys.stderr)
        return 3

    if collection.count() == 0:
        print("The corpus is empty - nothing has been ingested yet.")
        return 0

    qvec = embed(args.ollama_url, args.embed_model, EMBED_QUERY_PREFIX + args.question)
    res = collection.query(
        query_embeddings=[qvec],
        n_results=min(args.top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res.get("distances", [[None] * len(docs)])[0]

    # Build the grounded context with explicit, citable headers.
    blocks = []
    for d, m in zip(docs, metas):
        blocks.append(f"[{tag_for(m)}]\n{d}")
    context = "\n\n".join(blocks)
    user_msg = f"CONTEXT:\n{context}\n\nQUESTION: {args.question}"

    answer = chat(args.ollama_url, args.chat_model, SYSTEM_PROMPT, user_msg)

    print("\n=== ANSWER ===\n")
    print(answer)
    print("\n=== SOURCES (retrieved context, most relevant first) ===\n")
    for i, (m, dist) in enumerate(zip(metas, dists), start=1):
        score = f"  (cosine dist {dist:.3f})" if isinstance(dist, (int, float)) else ""
        print(f"[{i}] {tag_for(m)}   <- {m.get('source')}{score}")
        if args.show_context:
            print(f"      {docs[i-1][:200].replace(chr(10), ' ')}...")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
