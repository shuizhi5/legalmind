"""
重排序器：使用 CrossEncoder（BAAI/bge-reranker-base）对召回结果做精排。

原实现是「关键词命中计数」打分，不是真正的语义重排；
这里换成 BGE Reranker 交叉编码器，按 (query, passage) 打分排序。
"""
from typing import List, Dict

_MODEL_NAME = "BAAI/bge-reranker-base"
_encoder = None


def _get_encoder():
    """延迟加载 CrossEncoder（首次调用时加载，进程内复用）。"""
    global _encoder
    if _encoder is None:
        from sentence_transformers import CrossEncoder
        _encoder = CrossEncoder(_MODEL_NAME, max_length=512)
    return _encoder


class Reranker:
    """重排序器"""

    async def rerank(self, query: str, documents: List[Dict], top_k: int = 5) -> List[Dict]:
        """对检索到的文档做语义重排，返回按 rerank_score 降序的前 top_k 条。"""
        if not documents:
            return []
        enc = _get_encoder()
        pairs = [[query, (d.get("content") or "")[:1024]] for d in documents]
        scores = enc.predict(pairs)

        ranked = []
        for doc, score in zip(documents, scores):
            d = dict(doc)
            d["rerank_score"] = float(score)
            ranked.append(d)
        ranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        return ranked[:top_k]
