"""把 data/law_articles.jsonl 中的法条写入 Chroma 向量库（带元数据）。

用法：python scripts/index_law_corpus.py [--reset]
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langchain_core.documents import Document  # noqa: E402

from app.rag.vector_store import get_vector_store  # noqa: E402

JSONL = ROOT / "data" / "law_articles.jsonl"


def load_docs():
    docs = []
    for line in JSONL.read_text(encoding="utf-8").splitlines():
        it = json.loads(line)
        docs.append(Document(
            page_content=it["content"],
            metadata={
                "id": it["id"],
                "title": it["source"],
                "doc_type": "law",
                "law": it["law"],
                "article_no": it["article_no"],
                "book": it["book"],
                "chapter": it["chapter"],
                "section": it["section"],
                "source": it["source"],
            },
        ))
    return docs


def main():
    docs = load_docs()
    store = get_vector_store()
    t0 = time.time()
    # 分批写入，避免一次性过大
    B = 128
    for i in range(0, len(docs), B):
        store.add_documents(docs[i:i + B])
        print(f"  {min(i + B, len(docs))}/{len(docs)}  {time.time() - t0:.0f}s", flush=True)
    print(f"写入完成：{len(docs)} 条法条，用时 {time.time() - t0:.1f}s；库内共 {store._collection.count()} 条")


if __name__ == "__main__":
    main()
