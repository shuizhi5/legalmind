# LegalMind 法律咨询系统

基于 **RAG + LangGraph** 的法律咨询问答系统：法规知识库、混合检索、可溯源引用、SSE 流式回答。

## 功能

- 用户注册 / 登录（JWT）
- 法律问答：SSE 流式输出 + 引用来源（法规名、条款号、原文、相关性得分）
- 法律文书生成：起诉状 / 答辩状 / 合同 / 律师函 / 上诉状（流式）
- 案例检索、对话会话管理（多轮记忆，Postgres Checkpointer）

## 技术栈

| 层 | 技术 |
|---|---|
| 后端 | Python 3.14 · FastAPI · LangChain · LangGraph |
| 检索 | Chroma · bge-small-zh（向量）· BM25 + jieba（关键词）· RRF 融合 · bge-reranker-base 重排 |
| 存储 | PostgreSQL 16（业务表 + LangGraph Checkpointer）· Redis |
| 前端 | Vue 3 + Vite（`frontend/`） |

## 知识库与检索链路

1. **结构化切分** `scripts/build_law_corpus.py`：按「编 / 章 / 节 / 条」切块，保留法规名、条款编号、章节等元数据
   - 民法典 1260 条 + 劳动合同法 98 条 = **1358 条**（`data/law_articles.jsonl`）
2. **索引** `scripts/index_law_corpus.py` → Chroma（共 1361 条，含 3 条示例案例）
3. **混合检索**：向量检索 + BM25 → **RRF(k=60)** 融合 → **bge-reranker-base** CrossEncoder 重排
4. **证据判断**：重排分数 < 0.5 判为证据不足 → **拒答**并引导补充信息（`app/agents/workflow.py`）
5. **引用溯源**：回答返回 `source / article_no / content / score`（`app/agents/qa_agent.py`）
6. **耗时埋点**：SSE 返回 `timings`（检索 / 首字 / 总耗时），落盘 `data/metrics.jsonl`

## 评测（34 条自建评测集）

`scripts/eval_retrieval.py` → `data/eval_report.json`

| 方案 | Recall@5 | 平均耗时 |
|---|---|---|
| 纯向量 | 97.1% | 17.1 ms |
| 向量 + BM25 RRF | 97.1% | 18.5 ms |
| RRF + bge-reranker-base | **100.0%** | 838.7 ms |

实测一次 SSE 问答：检索 927.7 ms / 首字 1640 ms / 全程 3981 ms。
域外提问（如「红烧肉怎么做」）→ 触发拒答；专业问题 → 命中《民法典》第 726 / 727 / 728 条等。

## 快速开始

```bash
# 1) 起依赖（PostgreSQL + Redis）
docker compose up -d

# 2) 后端
cd backend
cp .env.example .env          # 填自己的 LLM_API_KEY 等
uv sync
uv run uvicorn app.main:app --reload --port 8000

# 3) 初始化数据
uv run python scripts/seed_cases.py          # 3 条示例案例
uv run python scripts/build_law_corpus.py    # 法规 → 结构化条文 jsonl
uv run python scripts/index_law_corpus.py    # 写入 Chroma
uv run python scripts/eval_retrieval.py      # 检索评测

# 4) 前端
cd ../frontend && pnpm i && pnpm dev
```

主要接口：`/api/auth`、`/api/chat/send`、`/api/chat/stream`、`/api/documents/generate`、`/api/cases`（完整列表见 `/docs`）。

## 目录结构

```
backend/
  app/
    agents/      # LangGraph 工作流：意图识别 / 检索 / 证据判断 / 问答 / 文书
    api/         # auth / chat / documents / cases 路由
    rag/         # embeddings / vector_store / retriever(RRF) / reranker(BGE)
    llm/         # model_client / prompts / checkpoint(AsyncPostgresSaver)
    models/      # Tortoise ORM 模型
  scripts/       # 语料构建 / 索引 / 评测 / 种子数据
  data/          # laws(法规原文) / law_articles.jsonl / eval_set.json
frontend/        # Vue 3 + Vite 前端
docker-compose.yml
```

## 说明

- 法规文本来自公开渠道（民法典、劳动合同法），仅用于学习演示。
- `bge-small-zh`、`bge-reranker-base` 首次运行会自动从 HuggingFace 下载（可用 `HF_ENDPOINT=https://hf-mirror.com` 加速）。
- `.env` 不入库，请参考 `backend/.env.example` 自行配置。
