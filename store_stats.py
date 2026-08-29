#!/usr/bin/env python3
"""One-line summary of a vector store + its manifest. Rerun anytime:

    python3 store_stats.py --db ~/private-ai-demo/corpus/.vectorstore \
                           --manifest ~/private-ai-demo/manifest.csv
"""
from __future__ import annotations
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path


def main() -> int:
    # Force UTF-8 output so non-ASCII manifest values don't crash on a Windows
    # console / redirected stdout (which otherwise uses the locale code page).
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(Path.home() / "private-ai-demo/corpus/.vectorstore"))
    ap.add_argument("--manifest", default=str(Path.home() / "private-ai-demo/manifest.csv"))
    ap.add_argument("--collection", default="documents")
    a = ap.parse_args()

    import chromadb
    col = chromadb.PersistentClient(path=a.db).get_collection(a.collection)
    n_chunks = col.count()
    metas = col.get(include=["metadatas"])["metadatas"]
    n_files = len({m.get("source") for m in metas}) if metas else 0

    types = Counter()
    mpath = Path(a.manifest)
    if mpath.exists():
        with open(mpath, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(r for r in f if not r.startswith("#"))
            for row in reader:
                types[row.get("type", "?")] += 1
    brk = ", ".join(f"{t} {c}" for t, c in types.most_common())
    print(f"vectorstore: {n_chunks} chunks from {n_files} files | "
          f"manifest {sum(types.values())} docs -> {brk}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
