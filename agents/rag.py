"""Node 6 — Medical RAG Agent.

Two phases:
  build_index()  offline ingestion: ATS/IDSA CAP guidelines PDF -> text -> chunks
                 -> sentence-transformers embeddings -> FAISS index on disk.
  retrieve()     runtime: embed query -> cosine top-k passages, score-thresholded.

Graceful degradation: if faiss / sentence-transformers / a built index are not
available, retrieval falls back to keyword scoring over knowledge/fallback_snippets.json
so the pipeline always returns citations. Called only by the Evidence Agent.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"
INDEX_PATH = KNOWLEDGE_DIR / "index.faiss"
CHUNKS_PATH = KNOWLEDGE_DIR / "chunks.json"
FALLBACK_PATH = KNOWLEDGE_DIR / "fallback_snippets.json"
EMBED_MODEL = "all-MiniLM-L6-v2"
SCORE_THRESHOLD = 0.35


# ---------------------------------------------------------------------------
# Offline ingestion
# ---------------------------------------------------------------------------

def _chunk(text: str, size: int = 500, overlap: int = 100) -> list[str]:
    words = text.split()
    step = max(1, size - overlap)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step) if words[i:i + size]]


def build_index(pdf_path: str) -> int:
    """Ingest a guidelines PDF into a FAISS index. Requires pypdf, faiss,
    sentence-transformers. Returns the number of chunks indexed.
    Run once: `python -m agents.rag knowledge/ats_idsa_cap_2019.pdf`."""
    import faiss  # noqa
    import numpy as np
    from pypdf import PdfReader
    from sentence_transformers import SentenceTransformer

    reader = PdfReader(pdf_path)
    source = Path(pdf_path).stem
    chunks: list[dict] = []
    for page_no, page in enumerate(reader.pages, 1):
        raw = re.sub(r"\s+", " ", page.extract_text() or "").strip()
        for c in _chunk(raw):
            chunks.append({"source": source, "section": f"p.{page_no}", "text": c})

    model = SentenceTransformer(EMBED_MODEL)
    embs = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    embs = np.asarray(embs, dtype="float32")
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)

    KNOWLEDGE_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    CHUNKS_PATH.write_text(json.dumps(chunks), encoding="utf-8")
    return len(chunks)


# ---------------------------------------------------------------------------
# Runtime retrieval
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_fallback() -> tuple[dict, ...]:
    data = json.loads(FALLBACK_PATH.read_text(encoding="utf-8"))
    return tuple(data)


@lru_cache(maxsize=1)
def _load_faiss():
    """Return (index, chunks, model) or None if unavailable."""
    if os.environ.get("AGENTS_FORCE_MOCK") == "1":
        return None
    if not (INDEX_PATH.exists() and CHUNKS_PATH.exists()):
        return None
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
        index = faiss.read_index(str(INDEX_PATH))
        chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
        model = SentenceTransformer(EMBED_MODEL)
        return index, chunks, model
    except Exception:
        return None


_WORD = re.compile(r"[a-z]{3,}")
_STOP = {"the", "and", "for", "with", "are", "that", "this", "from", "not"}


def _keyword_score(query: str, text: str) -> float:
    q = {w for w in _WORD.findall(query.lower()) if w not in _STOP}
    if not q:
        return 0.0
    t = set(_WORD.findall(text.lower()))
    return len(q & t) / len(q)


def retrieve(query: str, k: int = 4) -> list[dict]:
    """Return up to k evidence passages [{source, section, text, score}].

    Uses FAISS semantic search when an index is present; otherwise keyword
    scoring over the fallback snippets. Passages below SCORE_THRESHOLD are
    dropped to avoid junk citations."""
    loaded = _load_faiss()
    if loaded is not None:
        import numpy as np
        index, chunks, model = loaded
        q = np.asarray(model.encode([query], normalize_embeddings=True), dtype="float32")
        scores, idxs = index.search(q, k)
        out = []
        for score, i in zip(scores[0], idxs[0]):
            if i < 0 or score < SCORE_THRESHOLD:
                continue
            c = chunks[i]
            out.append({**c, "score": round(float(score), 3)})
        return out

    # Fallback: keyword overlap over curated snippets.
    scored = [
        {**s, "score": round(_keyword_score(query, s["text"] + " " + s["section"]), 3)}
        for s in _load_fallback()
    ]
    scored.sort(key=lambda s: s["score"], reverse=True)
    hits = [s for s in scored if s["score"] >= SCORE_THRESHOLD][:k]
    # Always return at least one passage so the report can cite something.
    return hits or scored[:1]


def backend_name() -> str:
    return "faiss" if _load_faiss() is not None else "fallback-snippets"


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("usage: python -m agents.rag <guidelines.pdf>")
        raise SystemExit(1)
    n = build_index(sys.argv[1])
    print(f"Indexed {n} chunks -> {INDEX_PATH}")
