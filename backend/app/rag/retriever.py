"""
混合检索器：向量检索（Chroma）+ 关键词检索（BM25），RRF 融合排序。

原实现是「向量结果优先、BM25 只做补充」，融合权重是硬编码的先后顺序；
现在改为 Reciprocal Rank Fusion（RRF）：两路各自排序后按 1/(k+rank) 累加得分，
再按总分重排，两路召回都能贡献，且无需调权重。
"""
from typing import List, Dict, Optional

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from app.rag.vector_store import get_vector_store
from app.config import settings

RRF_K = 60  # RRF 平滑常数


class HybridRetriever:
    """混合检索器"""

    def __init__(self):
        self.vector_store = get_vector_store()

        # 向量检索器
        self.vector_retriever = self.vector_store.as_retriever(
            search_kwargs={"k": settings.RAG_TOP_K * 2}
        )

        # BM25 检索器 — 从向量库中加载已有文档来初始化
        self.bm25_retriever = None
        self._init_bm25_from_store()

    def _init_bm25_from_store(self):
        """从向量库加载已有文档，初始化 BM25 检索器"""
        existing = self.vector_store.get()
        if existing and existing.get("documents"):
            docs = [
                Document(page_content=doc, metadata=meta or {})
                for doc, meta in zip(existing.get("documents"), existing.get("metadatas"))
            ]
            # 中文没有空格分词，必须用 jieba 分词，否则 BM25 退化成整句匹配
            import jieba
            self.bm25_retriever = BM25Retriever.from_documents(
                docs, preprocess_func=jieba.lcut
            )
            self.bm25_retriever.k = settings.RAG_TOP_K * 2

    async def retrieve(self, query: str, top_k: int = 10, filters: Optional[Dict] = None) -> List[Dict]:
        """
        混合检索（向量 + BM25），RRF 融合。

        Args:
            query: 查询文本
            top_k: 返回数量
            filters: 过滤条件（Chroma where 语法）

        Returns:
            按 RRF 得分降序的结果列表
        """
        # 1) 向量检索（Chroma 相似度检索）
        vector_docs = await self.vector_retriever.ainvoke(query)

        # 2) BM25 检索
        bm25_docs = []
        if self.bm25_retriever is not None:
            bm25_docs = self.bm25_retriever.invoke(query)

        # 3) RRF 融合
        return self._rrf_merge([vector_docs, bm25_docs], top_k)

    def _rrf_merge(self, ranked_lists: List[List], top_k: int) -> List[Dict]:
        """Reciprocal Rank Fusion：score(d) = Σ 1/(RRF_K + rank_i(d))"""
        scores: Dict[str, float] = {}
        docs: Dict[str, Dict] = {}

        for docs_list in ranked_lists:
            for rank, doc in enumerate(docs_list, start=1):
                meta = getattr(doc, "metadata", {}) or {}
                doc_id = meta.get("id") or (getattr(doc, "page_content", "")[:80])
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
                if doc_id not in docs:
                    docs[doc_id] = self._doc_to_dict(doc)

        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        results = []
        for doc_id, s in ordered:
            d = dict(docs[doc_id])
            d["rrf_score"] = round(s, 6)
            results.append(d)
        return results

    def _doc_to_dict(self, doc) -> Dict:
        """文档转字典"""
        meta = getattr(doc, "metadata", {}) or {}
        return {
            "id": meta.get("id"),
            "title": meta.get("title"),
            "content": doc.page_content,
            "case_number": meta.get("case_number"),
            "court": meta.get("court"),
            "judgment_date": meta.get("judgment_date"),
            "summary": meta.get("summary"),
            "laws": meta.get("laws"),
            "law": meta.get("law"),
            "article_no": meta.get("article_no"),
            "chapter": meta.get("chapter"),
            "section": meta.get("section"),
            "source": meta.get("source"),
            "doc_type": meta.get("doc_type", "case"),
            "score": meta.get("score", 0),
        }
