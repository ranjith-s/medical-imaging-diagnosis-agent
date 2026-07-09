"""Node 6 — Medical RAG Agent.

Two phases:
  build_index()  offline ingestion: ATS/IDSA CAP guidelines PDF -> text -> section-tagged,
                 sentence-aware chunks -> sentence-transformers embeddings -> FAISS index on disk.
  retrieve()     runtime: embed query -> cosine top-k passages, score-thresholded but never empty.

Graceful degradation: if faiss / sentence-transformers / a built index are not
available, retrieval falls back to keyword scoring over knowledge/fallback_snippets.json
so the pipeline always returns citations. Called only by the Evidence Agent.

CLI:
  python -m agents.rag build [pdf]     # build the FAISS index (default = the repo guideline PDF)
  python -m agents.rag query "..."     # print top passages + the live backend
  python -m agents.rag test            # run canned clinical queries (retrieval quality check)

The embedding model defaults to all-MiniLM-L6-v2 (small, fast, fully offline). Override it
with the RAG_EMBED_MODEL env var (e.g. a PubMedBERT medical encoder) and rebuild the index.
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
META_PATH = KNOWLEDGE_DIR / "meta.json"
FALLBACK_PATH = KNOWLEDGE_DIR / "fallback_snippets.json"
DEFAULT_PDF = KNOWLEDGE_DIR.parent / "ajrccm_200_7_e45.pdf"

SOURCE_NAME = "ATS/IDSA CAP Guidelines 2019"
# Strong biomedical retrieval encoder (PubMedBERT fine-tuned on MS-MARCO). Indexing is a
# one-time offline step, so we spend the accuracy here; runtime query embedding is a single
# short string and runs on CPU (see RAG_QUERY_DEVICE), so it never touches the GPU budget.
# Swap via RAG_EMBED_MODEL (e.g. "all-MiniLM-L6-v2" for a tiny/fast build, or
# "BAAI/bge-large-en-v1.5" with the query/doc prefixes below). Rebuild the index after changing.
EMBED_MODEL = "pritamdeka/S-PubMedBert-MS-MARCO"
SCORE_THRESHOLD = 0.35                     # filters extra hits; the best hit is always kept
CHUNK_WORDS = 350                          # ~500 tokens
CHUNK_OVERLAP_WORDS = 60


def _embed_model_name() -> str:
    return os.environ.get("RAG_EMBED_MODEL", EMBED_MODEL)


# Some top retrievers (E5/BGE families) need instruction prefixes to hit peak accuracy.
# Left empty for the default model. To use bge-large, set e.g.
#   RAG_QUERY_PREFIX="Represent this sentence for searching relevant passages: "
def _query_prefix() -> str:
    return os.environ.get("RAG_QUERY_PREFIX", "")


def _doc_prefix() -> str:
    return os.environ.get("RAG_DOC_PREFIX", "")


# ---------------------------------------------------------------------------
# Offline ingestion
# ---------------------------------------------------------------------------

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")
_HEADING_KEYWORDS = re.compile(
    r"^(recommendation|question|pico|methods?|introduction|abstract|background|results?|"
    r"discussion|conclusions?|diagnosis|treatment|management|therapy|severity|microbiolog|"
    r"antibiotic|follow-?up|prevention|summary|table|figure)\b",
    re.I,
)


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def _is_heading(line: str) -> bool:
    """A short line that is either mostly uppercase or starts with a guideline keyword."""
    s = line.strip()
    if not s or len(s.split()) > 12:
        return False
    letters = [c for c in s if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.7:
        return True
    return bool(_HEADING_KEYWORDS.match(s))


def _clean_heading(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip(" :.-")[:80]


def _flush(units: list[dict], buffer: list[str], page_no: int, section: str | None) -> None:
    text = re.sub(r"\s+", " ", " ".join(buffer)).strip()
    buffer.clear()
    for sent in _split_sentences(text):
        units.append({"page": page_no, "section": section, "text": sent})


def _extract_units(pdf_path: str) -> list[dict]:
    """Flatten the PDF into sentence units, each tagged with its page and the nearest
    preceding section heading. Headings carry across page boundaries."""
    from pypdf import PdfReader

    reader = PdfReader(pdf_path)
    units: list[dict] = []
    section: str | None = None
    for page_no, page in enumerate(reader.pages, 1):
        buffer: list[str] = []
        for line in (page.extract_text() or "").splitlines():
            if _is_heading(line):
                _flush(units, buffer, page_no, section)   # close out the old section first
                section = _clean_heading(line)
            else:
                buffer.append(line.strip())
        _flush(units, buffer, page_no, section)
    return units


def _pack_chunks(units: list[dict]) -> list[dict]:
    """Pack whole sentences into ~CHUNK_WORDS chunks with a sentence-level overlap."""
    chunks: list[dict] = []
    n = len(units)
    i = 0
    while i < n:
        words, j = 0, i
        while j < n and words < CHUNK_WORDS:
            words += len(units[j]["text"].split())
            j += 1
        group = units[i:j]
        pages = sorted({u["page"] for u in group})
        section = next((u["section"] for u in group if u["section"]), None)
        page_ref = f"p.{pages[0]}" if len(pages) == 1 else f"pp.{pages[0]}-{pages[-1]}"
        label = f"{section} — {page_ref}" if section else page_ref
        chunks.append({
            "source": SOURCE_NAME,
            "section": label,
            "text": " ".join(u["text"] for u in group),
        })
        if j >= n:
            break
        # Step back ~CHUNK_OVERLAP_WORDS so consecutive chunks overlap; always make progress.
        back, k = 0, j
        while k > i + 1 and back < CHUNK_OVERLAP_WORDS:
            k -= 1
            back += len(units[k]["text"].split())
        i = k
    return chunks


def build_index(pdf_path: str | None = None) -> int:
    """Ingest a guidelines PDF into a FAISS index. Requires pypdf, faiss,
    sentence-transformers. Returns the number of chunks indexed.
    Run once: `python -m agents.rag build [pdf]`."""
    import faiss  # noqa
    import numpy as np
    from sentence_transformers import SentenceTransformer

    pdf_path = str(pdf_path or DEFAULT_PDF)
    units = _extract_units(pdf_path)
    chunks = _pack_chunks(units)
    if not chunks:
        raise RuntimeError(f"No text extracted from {pdf_path}; is it a scanned/image-only PDF?")

    model_name = _embed_model_name()
    # Build on GPU when available (RAG_BUILD_DEVICE unset -> SentenceTransformer auto-detects CUDA).
    model = SentenceTransformer(model_name, device=os.environ.get("RAG_BUILD_DEVICE") or None)
    doc_prefix = _doc_prefix()
    embs = model.encode([doc_prefix + c["text"] for c in chunks], normalize_embeddings=True,
                        show_progress_bar=True, batch_size=64)
    embs = np.asarray(embs, dtype="float32")
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)

    KNOWLEDGE_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    CHUNKS_PATH.write_text(json.dumps(chunks), encoding="utf-8")
    META_PATH.write_text(json.dumps({
        "embed_model": model_name,
        "query_prefix": _query_prefix(),
        "doc_prefix": doc_prefix,
        "num_chunks": len(chunks),
        "source_pdf": Path(pdf_path).name,
        "build_device": str(model.device),
    }, indent=2), encoding="utf-8")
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
        model_name = _embed_model_name()
        if META_PATH.exists():
            built_with = json.loads(META_PATH.read_text(encoding="utf-8")).get("embed_model")
            if built_with and built_with != model_name:
                print(f"[rag] WARNING: index built with '{built_with}' but RAG_EMBED_MODEL is "
                      f"'{model_name}'. Rebuild the index or unset the override.")
        # Query embedding runs on CPU by default so the encoder never eats the GPU/VRAM
        # budget while the vision model + LLM are loaded. Override with RAG_QUERY_DEVICE.
        model = SentenceTransformer(model_name, device=os.environ.get("RAG_QUERY_DEVICE", "cpu"))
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
    dropped to avoid junk citations, but the single best passage is always
    kept so the Evidence Agent never returns empty (which would spuriously
    trip the Verifier's evidence check)."""
    loaded = _load_faiss()
    if loaded is not None:
        import numpy as np

        index, chunks, model = loaded
        q = np.asarray(model.encode([_query_prefix() + query], normalize_embeddings=True),
                       dtype="float32")
        scores, idxs = index.search(q, k)
        ranked = [({**chunks[i]}, round(float(score), 3))
                  for score, i in zip(scores[0], idxs[0]) if i >= 0]
        hits = [{**c, "score": s} for c, s in ranked if s >= SCORE_THRESHOLD]
        if hits:
            return hits
        # Nothing cleared the threshold — keep the top hit so we still cite something.
        return [{**c, "score": s} for c, s in ranked[:1]]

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


# ---------------------------------------------------------------------------
# Literature citations (Semantic Scholar) — supplements the guideline
# passages above with links to published research on the query topic.
# ---------------------------------------------------------------------------

PAPERS_SOURCE = "Semantic Scholar"
PAPERS_API_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
PAPERS_TIMEOUT = 5  # seconds — a slow/offline API must never stall the pipeline


def retrieve_papers(query: str, limit: int = 3) -> list[dict]:
    """Return up to `limit` published papers relevant to `query`, shaped like
    retrieve()'s passages [{source, section, text, url}] so callers can treat
    guideline and literature citations uniformly.

    Best-effort: any network error, timeout, or malformed response returns []
    rather than raising, since this hits a live third-party API at request
    time (unlike the offline FAISS/fallback path above)."""
    import requests

    params = {
        "query": f"pneumonia diagnosis {query}",
        "fields": "title,abstract,url,year",
        "limit": limit,
    }
    # Anonymous requests share a very tight global rate limit (frequent 429s).
    # A free key (https://www.semanticscholar.org/product/api#api-key) raises it a lot.
    api_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    headers = {"x-api-key": api_key} if api_key else None
    try:
        resp = requests.get(PAPERS_API_URL, params=params, headers=headers, timeout=PAPERS_TIMEOUT)
        resp.raise_for_status()
        results = resp.json().get("data", [])
    except Exception as exc:
        print(f"[rag] Semantic Scholar lookup failed: {exc}")
        return []

    papers = []
    for p in results:
        title = (p.get("title") or "").strip()
        if not title:
            continue
        papers.append({
            "source": PAPERS_SOURCE,
            "section": f"{title} ({p.get('year', 'n.d.')})",
            "text": (p.get("abstract") or "No abstract available.").strip(),
            "url": p.get("url", ""),
        })
    return papers


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_TEST_QUERIES = [
    "community-acquired pneumonia diagnosis chest imaging",
    "lung opacity adult treatment",
    "empiric antibiotic therapy for outpatients with pneumonia",
    "severity assessment and site of care ICU admission",
    "management when the chest radiograph is negative",
]


def _print_hits(query: str, k: int = 4) -> None:
    print(f"\n=== query: {query!r}  [backend: {backend_name()}] ===")
    for i, p in enumerate(retrieve(query, k=k), 1):
        print(f"[{i}] ({p.get('score', '?')}) {p['source']} — {p['section']}")
        print(f"    {p['text'][:240]}{'…' if len(p['text']) > 240 else ''}")


def _main() -> None:
    import sys

    args = sys.argv[1:]
    cmd = args[0] if args else "help"

    if cmd == "build":
        pdf = args[1] if len(args) > 1 else None
        n = build_index(pdf)
        print(f"Indexed {n} chunks (model={_embed_model_name()}) -> {INDEX_PATH}")
    elif cmd == "query":
        if len(args) < 2:
            print('usage: python -m agents.rag query "your question" [k]')
            raise SystemExit(1)
        k = int(args[2]) if len(args) > 2 else 4
        _print_hits(args[1], k=k)
    elif cmd == "test":
        for q in _TEST_QUERIES:
            _print_hits(q)
    else:
        print("usage:\n"
              "  python -m agents.rag build [pdf]\n"
              '  python -m agents.rag query "your question" [k]\n'
              "  python -m agents.rag test")
        raise SystemExit(0 if cmd in ("help", "-h", "--help") else 1)


if __name__ == "__main__":
    _main()
