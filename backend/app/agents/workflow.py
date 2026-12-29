"""LangGraph 工作流编排 — 定义 Agent 之间的协作流程"""
import json
import time
from typing import TypedDict,Annotated
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import BaseMessage ,HumanMessage,AIMessage
from langgraph.graph.message import add_messages

from app.agents.intent_agent import IntentAgent
from app.agents.qa_agent import QAAgent
from app.agents.document_agent import DocumentAgent
from app.agents.retrieval_agent import RetrievalAgent
from app.llm.checkpoint import get_checkpointer

# 证据判断阈值：bge-reranker-base 的 (query, passage) 相关性 logit 低于该值视为证据不足
EVIDENCE_THRESHOLD = 0.5


class AgentState(TypedDict):
    """Agent 状态定义"""
    query: str                    # 用户问题
    intent: str                   # 识别的意图
    context: list                 # 上下文信息
    retrieved_cases: list         # 检索到的案例
    document_type: str            # 文书类型
    document_params: dict         # 文书参数
    response: str                 # 最终响应
    sources: list                 # 来源引用
    evidence_ok: bool             # 证据是否充分
    evidence_score: float         # 最高相关性得分
    retrieval_ms: float          # 检索耗时（毫秒）
    messages: Annotated[list[BaseMessage],add_messages]                # 对话历史

class LegalMindWorkflow:
    """法律咨询 Agent 工作流"""

    def __init__(self):
        self.intent_agent = IntentAgent()
        self.qa_agent = QAAgent()
        self.document_agent = DocumentAgent()
        self.retrieval_agent = RetrievalAgent()
        # self.checkpointer = MemorySaver()
        self._graph=None
    
    def _build_graph(self) -> StateGraph:
        workflow = StateGraph(AgentState)

        # 添加节点
        workflow.add_node("intent_recognition", self._intent_node)
        workflow.add_node("case_retrieval", self._retrieval_node)
        workflow.add_node("evidence_check", self._evidence_node)
        workflow.add_node("insufficient_evidence", self._insufficient_node)
        workflow.add_node("qa_generation", self._qa_node)
        workflow.add_node("document_generation", self._document_node)
        workflow.add_node("final_output", self._output_node)

        # 设置入口
        workflow.set_entry_point("intent_recognition")
        # 意图识别后按意图类型路由
        workflow.add_conditional_edges("intent_recognition",self._router_by_intent,{
            "qa":"case_retrieval",
            "search":"case_retrieval",
            "document":"document_generation"
        })
        # 检索后根据意图决定下一步
        workflow.add_conditional_edges("case_retrieval",self._route_after_retrieval,{
            "qa":"evidence_check",
            "search":"final_output",
        })
        # 证据判断：检索结果是否足以支撑回答
        workflow.add_conditional_edges("evidence_check", self._route_after_evidence, {
            "enough": "qa_generation",
            "insufficient": "insufficient_evidence",
        })
        workflow.add_edge("insufficient_evidence", "final_output")
        workflow.add_edge("qa_generation","final_output")
        workflow.add_edge("document_generation","final_output")
        workflow.add_edge("final_output",END)

        # return workflow.compile(checkpointer=self.checkpointer)
        return workflow.compile(checkpointer=get_checkpointer())

    async def _intent_node(self,state:AgentState) ->dict:
        intent = await self.intent_agent.recognize(state.get("query"))
        return {"intent":intent}
    
    async def _retrieval_node(self,state:AgentState) ->dict:
        t0 = time.perf_counter()
        cases = await self.retrieval_agent.retrieve(query=state.get("query"), top_k=5)
        return {"retrieved_cases": cases, "retrieval_ms": round((time.perf_counter() - t0) * 1000, 1)}
    
    async def _evidence_node(self, state: AgentState) -> dict:
        """证据判断：用重排最高分作为置信度，低于阈值则拒答"""
        cases = state.get("retrieved_cases") or []
        scores = []
        for c in cases:
            v = c.get("rerank_score")
            if v is None:
                v = c.get("rrf_score", 0)
            scores.append(float(v or 0))
        best = max(scores) if scores else 0.0
        ok = bool(scores) and best >= EVIDENCE_THRESHOLD
        return {"evidence_ok": ok, "evidence_score": round(best, 4)}

    async def _insufficient_node(self, state: AgentState) -> dict:
        """证据不足：拒答并引导补充信息，避免模型凭空作答"""
        text = (
            "抱歉，我在现有法律知识库中没有检索到足以回答这个问题的依据。"
            "为了避免给出不可靠的结论，建议您补充更多细节（如时间、地区、争议金额、合同条款），"
            "或直接咨询执业律师。"
        )
        return {"response": text, "sources": [], "messages": [AIMessage(content=text)]}

    def _route_after_evidence(self, state: AgentState) -> str:
        return "enough" if state.get("evidence_ok") else "insufficient"

    async def _qa_node(self,state:AgentState) ->dict:
        cases = state['retrieved_cases']
        messages = state['messages']

        full_text =''
        async for chunk in self.qa_agent.stream_answer(cases,messages):
            full_text += chunk.content or ''

        return {
            "response":full_text,
            "messages":[AIMessage(content=full_text)],
            "sources":self.qa_agent._extract_sources(cases)
            }
    
    async def _document_node(self, state: AgentState) -> dict:
        response = await self.document_agent.generate(
            document_type=state.get("document_type", "起诉状"),
            params=state.get("document_params", {}),
            query=state["query"]
        )
        content = response["content"]
        return {
            "response": content, 
            "sources": response.get("references", []),
            "messages":[AIMessage(content=content)],
            }

    async def _output_node(self,state:AgentState) ->dict:

        if state.get("intent") == "search" and not state.get("response"):
            cases = state.get("retrieved_cases", [])
            text = json.dumps(cases, ensure_ascii=False, indent=2)
            return {
                "messages": [AIMessage(content=text)],
                "response": text,
                "sources": self.qa_agent._extract_sources(cases),
            }
        return {}

    def _router_by_intent(self,state:AgentState) ->str:
        intent = state["intent"]
        if intent == "document":
            return "document"
        elif intent == "search":
            return "search"
        return "qa"

    def _route_after_retrieval(self,state:AgentState) ->str:
        if state["intent"] =="search":
            return "search"
        else:
            return "qa"
    
    def get_graph(self):
        """懒加载编译图。首次调用时编译并缓存。"""
        if self._graph is None:
            self._graph = self._build_graph()
        return self._graph


    async def run(self,query:str,thread_id:str) ->dict:

        config = {"configurable":{"thread_id":thread_id}}
        init_stat = {
            "query": query,
            "messages": [HumanMessage(content=query)],
        }
        result = await self.get_graph().ainvoke(init_stat,config=config)
        return result

    async def astream(self,query:str,thread_id:str):
        config = {"configurable":{"thread_id":thread_id}}
        init_stat = {
            "query": query,
            "messages": [HumanMessage(content=query)],
        }
        async for chunk ,metadata in self.get_graph().astream(init_stat,config=config,stream_mode ="messages"):
            yield chunk,metadata

workflow = LegalMindWorkflow()