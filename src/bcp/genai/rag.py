"""Retrieval-Augmented Generation over the bank's internal documents (docs/kb).

Embeddings: LSA (TF-IDF + TruncatedSVD) so it runs fully offline / on-prem with no
external model. The vectors live in DuckDB as FLOAT[] and are searched with cosine
similarity, i.e. DuckDB acts as the vector database. Swapping in a neural embedding
model only means replacing `Embedder`.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import duckdb
import joblib
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from bcp import config
from bcp.genai import llm

KB_DIR = config.ROOT / "docs" / "kb"
EMBEDDER_PATH = config.ARTIFACTS / "kb_embedder.joblib"


def chunk_markdown(text: str, source: str, max_chars: int = 900) -> list[dict]:
    """Split on headings, then pack paragraphs up to max_chars. Keeps the heading as context."""
    chunks = []
    for section in re.split(r"\n(?=#{1,3} )", text):
        heading = section.strip().splitlines()[0].lstrip("# ").strip() if section.strip() else ""
        buf = ""
        for para in re.split(r"\n\s*\n", section):
            if buf and len(buf) + len(para) > max_chars:
                chunks.append({"source": source, "heading": heading, "text": buf.strip()})
                buf = f"{heading}\n"
            buf += para + "\n\n"
        if buf.strip() and buf.strip() != heading:
            chunks.append({"source": source, "heading": heading, "text": buf.strip()})
    return chunks


def build(kb_dir: Path = KB_DIR) -> int:
    chunks = []
    for p in sorted(kb_dir.glob("*.md")):
        chunks += chunk_markdown(p.read_text(encoding="utf-8"), p.name)
    texts = [c["text"] for c in chunks]
    n_comp = max(2, min(64, len(texts) - 1))
    embedder = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                             TruncatedSVD(n_comp, random_state=config.SEED), Normalizer())
    vecs = embedder.fit_transform(texts).astype("float32")
    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(embedder, EMBEDDER_PATH)
    with duckdb.connect(str(config.WAREHOUSE)) as con:
        con.execute("create schema if not exists kb")
        con.execute(f"create or replace table kb.chunks (id int, source varchar, heading varchar, "
                    f"text varchar, embedding float[{vecs.shape[1]}])")
        con.executemany("insert into kb.chunks values (?, ?, ?, ?, ?)",
                        [(i, c["source"], c["heading"], c["text"], v.tolist())
                         for i, (c, v) in enumerate(zip(chunks, vecs))])
    print(f"kb: indexed {len(chunks)} chunks from {kb_dir} (dim={vecs.shape[1]})")
    return len(chunks)


def retrieve(question: str, k: int = 4) -> list[dict]:
    embedder = joblib.load(EMBEDDER_PATH)
    q = embedder.transform([question]).astype("float32")[0]
    dim = len(q)
    with duckdb.connect(str(config.WAREHOUSE), read_only=True) as con:
        rows = con.execute(
            f"select source, heading, text, array_cosine_similarity(embedding, ?::float[{dim}]) as score "
            f"from kb.chunks order by score desc limit ?", [q.tolist(), k]).fetchall()
    return [{"source": s, "heading": h, "text": t, "score": round(float(sc), 3)} for s, h, t, sc in rows]


SYSTEM = """You answer questions for a bank's retention team using ONLY the provided context.
Cite sources as [source#heading]. If the context does not contain the answer, say so.
Answer in the same language as the question."""


def answer(question: str, k: int = 4) -> dict:
    ctx = retrieve(question, k)
    if not llm.available():
        return {"answer": None, "context": ctx}
    context = "\n\n".join(f"[{c['source']}#{c['heading']}]\n{c['text']}" for c in ctx)
    return {"answer": llm.complete(SYSTEM, f"Context:\n{context}\n\nQuestion: {question}"), "context": ctx}


def hit_rate(eval_set: list[tuple[str, str]], k: int = 3) -> float:
    """Retrieval evaluation: share of questions whose expected source is in the top-k."""
    hits = sum(any(c["source"] == src for c in retrieve(q, k)) for q, src in eval_set)
    return hits / len(eval_set)


EVAL_SET = [
    ("Which offer should we give a high-risk affluent customer?", "retention_playbook.md"),
    ("What is the maximum discount a branch can approve?", "retention_playbook.md"),
    ("What does the Bonus Plus card cost?", "product_catalog.md"),
    ("What is the deposit interest rate for the premium savings account?", "product_catalog.md"),
    ("How was the churn model validated and what is its AUC?", "model_card.md"),
    ("When should the churn model be retrained?", "model_card.md"),
    ("Can we use customer data for marketing without consent?", "data_governance.md"),
    ("How long are transaction records retained?", "data_governance.md"),
]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("question", nargs="*")
    a = ap.parse_args()
    if a.build:
        build()
    if a.eval:
        print(f"retrieval hit@3 = {hit_rate(EVAL_SET):.0%} on {len(EVAL_SET)} questions")
    if a.question:
        out = answer(" ".join(a.question))
        print(out["answer"] or "(no API key: showing retrieved context)")
        for c in out["context"]:
            print(f"- {c['score']} {c['source']}#{c['heading']}")
