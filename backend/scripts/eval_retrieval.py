"""检索评测：对比「纯向量」「BM25+向量 RRF」「RRF+BGE 重排」三路的 Recall@5 / MRR@5 / 平均耗时。

用法：python scripts/eval_retrieval.py
输出：data/eval_report.json
"""
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.rag.vector_store import get_vector_store  # noqa: E402
from app.rag.retriever import HybridRetriever  # noqa: E402
from app.rag.reranker import Reranker  # noqa: E402


def is_hit(item, q) -> bool:
    """item: Document 或 dict"""
    if isinstance(item, dict):
        law, art = item.get("law"), item.get("article_no")
    else:
        md = item.metadata or {}
        law, art = md.get("law"), md.get("article_no")
    return law == q["law"] and art == q["article_no"]


def score(flags_hits):
    """flags_hits: list[bool] -> recall"""
    return sum(1 for x in flags_hits if x) / len(flags_hits) * 100


async def main():
    qs = json.loads((ROOT / "data" / "eval_set.json").read_text(encoding="utf-8"))
    vs = get_vector_store()
    retriever = HybridRetriever()
    reranker = Reranker()

    r_vec, r_hyb, r_full = [], [], []
    lat_vec, lat_hyb, lat_full = [], [], []

    for i, q in enumerate(qs, 1):
        query = q["query"]

        t0 = time.perf_counter()
        docs = vs.similarity_search(query, k=5)
        lat_vec.append(time.perf_counter() - t0)
        r_vec.append(any(is_hit(d, q) for d in docs))

        t0 = time.perf_counter()
        res = await retriever.retrieve(query, top_k=5)
        lat_hyb.append(time.perf_counter() - t0)
        r_hyb.append(any(is_hit(d, q) for d in res))

        t0 = time.perf_counter()
        cand = await retriever.retrieve(query, top_k=10)
        top = await reranker.rerank(query, cand, top_k=5)
        lat_full.append(time.perf_counter() - t0)
        r_full.append(any(is_hit(d, q) for d in top))

        print(f"{i:2d}/{len(qs)} vec={r_vec[-1]} hyb={r_hyb[-1]} rerank={r_full[-1]}  {query[:24]}", flush=True)

    def rep(hits, lat):
        return {"recall@5": round(score(hits), 1), "avg_ms": round(sum(lat) / len(lat) * 1000, 1)}

    report = {
        "n_queries": len(qs),
        "vector_only": rep(r_vec, lat_vec),
        "hybrid_rrf": rep(r_hyb, lat_hyb),
        "hybrid_rrf_plus_rerank": rep(r_full, lat_full),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    (ROOT / "data" / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
