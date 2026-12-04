# RAG_Core/workflow/rag_workflow.py
"""
MB Bank Routing RAG Workflow (LangGraph + Streaming SSE)
========================================================
Kiến trúc: Routing Workflow với Corrective RAG (Query Rewrite Loop có giới hạn):
  1. Router (SupervisorAgent): Phân loại yêu cầu (HELLO / CALCULATOR / FAQ / CHATTER / REPORTER / OTHER)
     + chuẩn hóa ngữ cảnh câu hỏi follow-up.
  2. Nhánh tài liệu & FAQ:
     - Chạy song song thật sự FAQ Search & Hybrid Retriever (Vector + BM25 + RRF + lọc hiệu lực văn bản).
     - Grader chấm điểm bằng BAAI/bge-reranker-v2-m3 (sigmoid [0, 1]).
     - Corrective RAG: Nếu chưa có chunk đạt ngưỡng và iteration_count < MAX_REWRITE_ATTEMPTS,
       chuyển qua QueryRewriter mở rộng thuật ngữ nghiệp vụ MB Bank rồi tìm kiếm + chấm lại tối đa 1-2 vòng.
  3. Nhánh CALCULATOR: Gọi công cụ tài chính Python chính xác (không để LLM tự tính toán).
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from typing import Any, Dict, List

from langgraph.graph import StateGraph
from typing_extensions import TypedDict

from agents.base_agent import (
    StreamingChatterAgent,
    StreamingNotEnoughInfoAgent,
    StreamingOtherAgent,
)
from agents.calculator_agent import CalculatorHandler
from agents.faq_agent import FAQAgent
from agents.generator_agent import GeneratorAgent
from agents.grader_agent import GraderAgent
from agents.hello_agent import HelloAgent
from agents.query_rewriter import QueryRewriter
from agents.reporter_agent import ReporterAgent
from agents.retriever_agent import RetrieverAgent
from agents.supervisor import SupervisorAgent
from config.settings import settings
from services.document_url_service import document_url_service

logger = logging.getLogger(__name__)

NON_RAG_ROUTES = {"HELLO", "CALCULATOR", "CHATTER", "REPORTER", "OTHER"}


class ChatbotState(TypedDict):
    question: str
    original_question: str
    history: List[Dict[str, str]]
    is_followup: bool
    context_summary: str
    relevant_context: str
    current_agent: str
    documents: List[Dict[str, Any]]
    qualified_documents: List[Dict[str, Any]]
    references: List[Dict[str, Any]]
    answer: str
    status: str
    iteration_count: int
    supervisor_classification: Dict[str, Any]
    faq_result: Dict[str, Any]
    retriever_result: Dict[str, Any]
    parallel_mode: bool
    streaming_mode: bool


class RAGWorkflow:
    def __init__(self):
        self.supervisor = SupervisorAgent()
        self.faq_agent = FAQAgent()
        self.retriever_agent = RetrieverAgent()
        self.grader_agent = GraderAgent()
        self.query_rewriter = QueryRewriter()
        self.generator_agent = GeneratorAgent()
        self.calculator_handler = CalculatorHandler()
        self.reporter_agent = ReporterAgent()
        self.hello_agent = HelloAgent()

        self.chatter_agent = StreamingChatterAgent()
        self.other_agent = StreamingOtherAgent()
        self.not_enough_info_agent = StreamingNotEnoughInfoAgent()

        self.executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="RAG-Worker")
        self.workflow = self._create_workflow()

    def _create_workflow(self):
        workflow = StateGraph(ChatbotState)

        workflow.add_node("parallel_execution", self._parallel_execution_node)
        workflow.add_node("decision_router", self._decision_router_node)
        workflow.add_node("retriever", self._retriever_node)
        workflow.add_node("grader", self._grader_node)
        workflow.add_node("query_rewriter", self._query_rewriter_node)
        workflow.add_node("generator", self._generator_node)
        workflow.add_node("calculator", self._calculator_node)
        workflow.add_node("not_enough_info", self._not_enough_info_node)
        workflow.add_node("chatter", self._chatter_node)
        workflow.add_node("hello", self._hello_node)
        workflow.add_node("reporter", self._reporter_node)
        workflow.add_node("other", self._other_node)

        workflow.set_entry_point("parallel_execution")
        workflow.add_edge("parallel_execution", "decision_router")

        workflow.add_conditional_edges(
            "decision_router",
            self._route_next_agent,
            {
                "GRADER": "grader",
                "QUERY_REWRITER": "query_rewriter",
                "NOT_ENOUGH_INFO": "not_enough_info",
                "CALCULATOR": "calculator",
                "CHATTER": "chatter",
                "HELLO": "hello",
                "REPORTER": "reporter",
                "OTHER": "other",
                "end": "__end__",
            },
        )
        workflow.add_conditional_edges(
            "grader",
            self._route_next_agent,
            {
                "GENERATOR": "generator",
                "QUERY_REWRITER": "query_rewriter",
                "NOT_ENOUGH_INFO": "not_enough_info",
            },
        )
        workflow.add_conditional_edges(
            "query_rewriter",
            self._route_next_agent,
            {
                "RETRIEVER": "retriever",
                "NOT_ENOUGH_INFO": "not_enough_info",
            },
        )
        workflow.add_edge("retriever", "grader")

        for terminal in ("generator", "calculator", "not_enough_info", "chatter", "hello", "reporter", "other"):
            workflow.add_edge(terminal, "__end__")

        return workflow.compile()

    # ------------------------------------------------------------------ #
    # HELPERS                                                             #
    # ------------------------------------------------------------------ #

    def _enrich_references_with_urls(self, references: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        try:
            if not references:
                return []
            enriched = document_url_service.enrich_references_with_urls(references)
            urls_added = sum(1 for ref in enriched if ref.get("url"))
            if urls_added > 0:
                logger.info(f"🔗 Enriched {urls_added}/{len(references)} items with URLs")
            return enriched
        except Exception as e:
            logger.error(f"Error enriching references: {e}")
            return references

    def _get_result_with_timeout(self, future, timeout: float, default: Dict[str, Any], name: str):
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError:
            logger.warning(f"⏱️ {name} timeout, using fallback")
            return default
        except Exception as e:
            logger.error(f"❌ {name} error: {e}")
            return default

    def _safe_execute_supervisor(self, question: str, history: List):
        try:
            return self.supervisor.classify_request(question, history)
        except Exception as e:
            logger.error(f"❌ Router error: {e}")
            return {
                "agent": "FAQ",
                "contextualized_question": question,
                "context_summary": "",
                "is_followup": False,
            }

    def _safe_execute_faq(self, question: str, is_followup: bool = False, context_summary: str = ""):
        try:
            return self.faq_agent.process(
                question=question, is_followup=is_followup, context=context_summary
            )
        except Exception as e:
            logger.error(f"FAQ error: {e}")
            return {"status": "ERROR", "answer": "", "references": [], "next_agent": "RETRIEVER"}

    def _safe_execute_faq_retrieval(self, question: str):
        """Chạy tìm kiếm + rerank FAQ (không gọi LLM) để chạy song song thật sự ở nhánh streaming."""
        try:
            from tools.vector_search import search_faq, rerank_faq

            faq_results = search_faq.invoke({"query": question})
            valid_faq = (
                faq_results
                and not (isinstance(faq_results[0], dict) and "error" in faq_results[0])
            )
            if not valid_faq:
                return {"status": "NOT_FOUND", "reranked_faqs": [], "references": []}

            filtered_faqs = [
                faq
                for faq in faq_results
                if faq.get("similarity_score", 0) >= settings.FAQ_VECTOR_THRESHOLD
            ]
            if not filtered_faqs:
                return {"status": "NOT_FOUND", "reranked_faqs": [], "references": []}

            reranked_faqs = rerank_faq.invoke(
                {"query": question, "faq_results": filtered_faqs}
            )
            if not reranked_faqs:
                return {"status": "NOT_FOUND", "reranked_faqs": [], "references": []}

            best_score = reranked_faqs[0].get("rerank_score", 0)
            if best_score >= settings.FAQ_RERANK_THRESHOLD:
                return {
                    "status": "STREAM_READY",
                    "reranked_faqs": reranked_faqs,
                    "references": [
                        {
                            "document_id": reranked_faqs[0].get("faq_id"),
                            "type": "FAQ",
                            "description": reranked_faqs[0].get("question", ""),
                            "rerank_score": round(best_score, 4),
                        }
                    ],
                }
            return {"status": "NOT_FOUND", "reranked_faqs": [], "references": []}
        except Exception as e:
            logger.error(f"FAQ retrieval error: {e}")
            return {"status": "ERROR", "reranked_faqs": [], "references": []}

    def _safe_execute_retriever(
        self, original_question: str, contextualized_question: str, is_followup: bool = False
    ):
        try:
            return self.retriever_agent.process(
                question=original_question,
                contextualized_question=contextualized_question,
                is_followup=is_followup,
            )
        except Exception as e:
            logger.error(f"RETRIEVER error: {e}")
            return {"status": "ERROR", "documents": [], "next_agent": "NOT_ENOUGH_INFO"}

    # ------------------------------------------------------------------ #
    # WORKFLOW NODES                                                      #
    # ------------------------------------------------------------------ #

    def _parallel_execution_node(self, state: ChatbotState) -> ChatbotState:
        question = state["question"]
        history = state.get("history", [])
        skip_faq = state.get("streaming_mode", False)

        logger.info("🚀 Starting routing & retrieval execution")

        supervisor_result = self._get_result_with_timeout(
            self.executor.submit(self._safe_execute_supervisor, question, history),
            timeout=20,
            default={
                "agent": "FAQ",
                "contextualized_question": question,
                "is_followup": False,
                "context_summary": "",
            },
            name="Router",
        )

        context_summary = supervisor_result.get("context_summary", "")
        is_followup = supervisor_result.get("is_followup", False)
        contextualized_question = supervisor_result.get("contextualized_question", question)
        route = supervisor_result.get("agent", "FAQ")

        logger.info(
            f"📋 Router: route={route}, follow-up={is_followup} | "
            f"query='{contextualized_question[:70]}'"
        )

        # Bỏ qua hoàn toàn FAQ + Retriever với các nhánh không cần RAG -> giảm độ trễ
        if route in NON_RAG_ROUTES:
            faq_result = {"status": "SKIPPED", "answer": "", "references": []}
            retriever_result = {"status": "SKIPPED", "documents": []}
        elif skip_faq:
            # Chế độ Streaming: chạy song song thật sự cả FAQ Retrieval+Rerank và Hybrid Document Retriever!
            future_faq = self.executor.submit(
                self._safe_execute_faq_retrieval, contextualized_question
            )
            future_retriever = self.executor.submit(
                self._safe_execute_retriever, question, contextualized_question, is_followup
            )
            faq_result = self._get_result_with_timeout(
                future_faq,
                timeout=15,
                default={"status": "ERROR", "reranked_faqs": [], "references": []},
                name="FAQ_RETRIEVAL",
            )
            retriever_result = self._get_result_with_timeout(
                future_retriever,
                timeout=15,
                default={"status": "ERROR", "documents": []},
                name="RETRIEVER",
            )
            if faq_result.get("references"):
                faq_result["references"] = self._enrich_references_with_urls(
                    faq_result["references"]
                )
        else:
            # Submit đồng thời cả FAQ và Hybrid Retriever để chạy song song thật sự
            future_faq = self.executor.submit(
                self._safe_execute_faq, contextualized_question, is_followup, context_summary
            )
            future_retriever = self.executor.submit(
                self._safe_execute_retriever, question, contextualized_question, is_followup
            )
            faq_result = self._get_result_with_timeout(
                future_faq,
                timeout=15,
                default={"status": "ERROR", "answer": "", "references": []},
                name="FAQ",
            )
            retriever_result = self._get_result_with_timeout(
                future_retriever,
                timeout=15,
                default={"status": "ERROR", "documents": []},
                name="RETRIEVER",
            )
            if faq_result.get("references"):
                faq_result["references"] = self._enrich_references_with_urls(
                    faq_result["references"]
                )

        state["supervisor_classification"] = supervisor_result
        state["question"] = contextualized_question
        state["original_question"] = question
        state["is_followup"] = is_followup
        state["context_summary"] = context_summary
        state["faq_result"] = faq_result
        state["retriever_result"] = retriever_result
        state["parallel_mode"] = True
        return state

    def _decision_router_node(self, state: ChatbotState) -> ChatbotState:
        route = state.get("supervisor_classification", {}).get("agent", "FAQ")
        faq_result = state.get("faq_result", {})
        retriever_result = state.get("retriever_result", {})

        logger.info(f"🤔 Decision Router: route={route}")

        if route in NON_RAG_ROUTES:
            state["current_agent"] = route
            return state

        if faq_result.get("status") == "SUCCESS":
            logger.info("→ FAQ matched with high confidence")
            state["status"] = faq_result["status"]
            state["answer"] = faq_result.get("answer", "")
            state["references"] = faq_result.get("references", [])
            state["current_agent"] = "end"
            return state

        if retriever_result.get("documents"):
            logger.info("→ RETRIEVER -> GRADER")
            state["documents"] = retriever_result.get("documents", [])
            state["status"] = retriever_result.get("status", "SUCCESS")
            state["current_agent"] = "GRADER"
            return state

        # Nếu lần truy xuất đầu không có tài liệu nào, thử Corrective RAG rewrite 1 vòng nếu được phép
        if state.get("iteration_count", 0) < settings.MAX_REWRITE_ATTEMPTS:
            logger.info("→ No documents found on initial pass -> QUERY_REWRITER (Corrective RAG)")
            state["current_agent"] = "QUERY_REWRITER"
            return state

        state["current_agent"] = "NOT_ENOUGH_INFO"
        return state

    def _query_rewriter_node(self, state: ChatbotState) -> ChatbotState:
        """Corrective RAG: viết lại truy vấn bằng thuật ngữ nghiệp vụ MB Bank rồi tìm lại."""
        attempt = state.get("iteration_count", 0) + 1
        state["iteration_count"] = attempt

        res = self.query_rewriter.rewrite(
            original_question=state.get("original_question", state["question"]),
            previous_query=state["question"],
        )
        if not res.get("changed"):
            logger.info("🛑 QueryRewriter produced no change -> NOT_ENOUGH_INFO")
            state["current_agent"] = "NOT_ENOUGH_INFO"
            return state

        state["question"] = res["rewritten_query"]
        logger.info(
            f"🔁 Corrective RAG rewrite attempt {attempt}/{settings.MAX_REWRITE_ATTEMPTS}: "
            f"'{state['question'][:80]}'"
        )
        state["current_agent"] = "RETRIEVER"
        return state

    def _retriever_node(self, state: ChatbotState) -> ChatbotState:
        """Node tìm kiếm lại sau khi QueryRewriter sửa câu truy vấn."""
        res = self._safe_execute_retriever(
            original_question=state.get("original_question", state["question"]),
            contextualized_question=state["question"],
            is_followup=True,
        )
        state["retriever_result"] = res
        state["documents"] = res.get("documents", [])
        state["current_agent"] = "GRADER"
        return state

    def _grader_node(self, state: ChatbotState) -> ChatbotState:
        try:
            question = state["question"]
            original_question = state.get("original_question", question)
            documents = state.get("documents", [])
            is_followup = state.get("is_followup", False)

            logger.info(f"📊 Grader: Evaluating {len(documents)} chunks")
            result = self.grader_agent.process(
                question=original_question,
                documents=documents,
                contextualized_question=question,
                is_followup=is_followup,
            )

            if result.get("references"):
                result["references"] = self._enrich_references_with_urls(result["references"])

            state["status"] = result["status"]
            state["qualified_documents"] = result.get("qualified_documents", [])
            state["references"] = result.get("references", [])

            # Gắn URL + filename vào qualified_documents để Generator chèn inline citation
            url_map = {
                ref.get("document_id"): {
                    "url": ref.get("url", ""),
                    "filename": ref.get("filename", ""),
                }
                for ref in state.get("references", [])
                if ref.get("url")
            }
            if url_map:
                updated_docs = []
                for doc in state.get("qualified_documents", []):
                    doc_copy = doc.copy()
                    doc_id = doc_copy.get("document_id", "")
                    if doc_id in url_map:
                        doc_copy["url"] = url_map[doc_id]["url"]
                        doc_copy["filename"] = url_map[doc_id]["filename"]
                    updated_docs.append(doc_copy)
                state["qualified_documents"] = updated_docs

            next_step = result.get("next_agent", "GENERATOR")
            # Corrective RAG loop: nếu chưa đạt ngưỡng và còn lượt rewrite -> thử viết lại truy vấn
            if (
                next_step == "NOT_ENOUGH_INFO"
                and state.get("iteration_count", 0) < settings.MAX_REWRITE_ATTEMPTS
            ):
                logger.info("🔁 Grader INSUFFICIENT -> routing to QUERY_REWRITER")
                state["current_agent"] = "QUERY_REWRITER"
            else:
                state["current_agent"] = next_step

            logger.info(f"📊 Grader result: {result['status']} -> {state['current_agent']}")
            return state

        except Exception as e:
            logger.error(f"❌ Grader node error: {e}", exc_info=True)
            state["current_agent"] = "NOT_ENOUGH_INFO"
            return state

    def _generator_node(self, state: ChatbotState) -> ChatbotState:
        try:
            result = self.generator_agent.process(
                question=state["question"],
                documents=state.get("qualified_documents", []),
                references=state.get("references", []),
                history=state.get("history", []),
                is_followup=state.get("is_followup", False),
                context_summary=state.get("context_summary", ""),
            )
            state["status"] = result["status"]
            state["answer"] = result.get("answer", "")
            state["references"] = result.get("references", [])
            state["current_agent"] = "end"
            return state
        except Exception as e:
            logger.error(f"Generator error: {e}")
            state["answer"] = "Lỗi tạo câu trả lời"
            state["current_agent"] = "end"
            return state

    def _calculator_node(self, state: ChatbotState) -> ChatbotState:
        try:
            result = self.calculator_handler.process(state["question"])
            state["status"] = result["status"]
            state["answer"] = result.get("answer", "")
            state["references"] = result.get("references", [])
            state["current_agent"] = "end"
            return state
        except Exception as e:
            logger.error(f"Calculator node error: {e}")
            state["status"] = "ERROR"
            state["answer"] = "Không thể thực hiện tính toán lúc này."
            state["references"] = []
            state["current_agent"] = "end"
            return state

    def _hello_node(self, state: ChatbotState) -> ChatbotState:
        try:
            result = self.hello_agent.process(state["question"])
            state["status"] = result["status"]
            state["answer"] = result.get("answer", "")
            state["references"] = result.get("references", [])
            state["current_agent"] = "end"
            return state
        except Exception as e:
            logger.error(f"Hello node error: {e}")
            state["answer"] = "Xin chào! Tôi có thể giúp gì cho bạn?"
            state["current_agent"] = "end"
            return state

    def _not_enough_info_node(self, state: ChatbotState) -> ChatbotState:
        try:
            result = self.not_enough_info_agent.process(
                state["question"], is_followup=state.get("is_followup", False)
            )
            state["status"] = result["status"]
            state["answer"] = result.get("answer", "")
            state["references"] = result.get("references", [])
            state["current_agent"] = "end"
            return state
        except Exception as e:
            logger.error(f"Not enough info error: {e}")
            state["answer"] = "Không tìm thấy thông tin"
            state["current_agent"] = "end"
            return state

    def _chatter_node(self, state: ChatbotState) -> ChatbotState:
        try:
            result = self.chatter_agent.process(state["question"], state.get("history", []))
            state["status"] = result["status"]
            state["answer"] = result.get("answer", "")
            state["references"] = result.get("references", [])
            state["current_agent"] = "end"
            return state
        except Exception as e:
            logger.error(f"Chatter error: {e}")
            state["answer"] = "Tôi hiểu cảm xúc của bạn"
            state["current_agent"] = "end"
            return state

    def _reporter_node(self, state: ChatbotState) -> ChatbotState:
        try:
            result = self.reporter_agent.process(state["question"])
            state["status"] = result["status"]
            state["answer"] = result.get("answer", "")
            state["references"] = result.get("references", [])
            state["current_agent"] = "end"
            return state
        except Exception as e:
            logger.error(f"Reporter error: {e}")
            state["answer"] = "Hệ thống đang bảo trì"
            state["current_agent"] = "end"
            return state

    def _other_node(self, state: ChatbotState) -> ChatbotState:
        try:
            result = self.other_agent.process(state["question"])
            state["status"] = result["status"]
            state["answer"] = result.get("answer", "")
            state["references"] = result.get("references", [])
            state["current_agent"] = "end"
            return state
        except Exception as e:
            logger.error(f"Other error: {e}")
            state["answer"] = "Đây không phải tác vụ của tôi"
            state["current_agent"] = "end"
            return state

    def _route_next_agent(self, state: ChatbotState) -> str:
        return state.get("current_agent", "end")

    # ------------------------------------------------------------------ #
    # NON-STREAMING RUN (LangGraph)                                       #
    # ------------------------------------------------------------------ #

    def run(self, question: str, history: List[Dict[str, str]] = None) -> Dict[str, Any]:
        try:
            initial_state = self._create_initial_state(question, history, streaming_mode=False)
            logger.info(f"🚀 Workflow start (non-streaming): {question[:100]}")
            final_state = self.workflow.invoke(initial_state)
            return {
                "answer": final_state.get("answer", "Lỗi xử lý"),
                "references": final_state.get("references", []),
                "status": final_state.get("status", "ERROR"),
            }
        except Exception as e:
            logger.error(f"❌ Workflow error: {e}", exc_info=True)
            return {"answer": "Xin lỗi, hệ thống gặp sự cố.", "references": [], "status": "ERROR"}

    # ------------------------------------------------------------------ #
    # STREAMING RUN (SSE với Corrective RAG + Calculator)                 #
    # ------------------------------------------------------------------ #

    async def run_with_streaming(
        self, question: str, history: List[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        try:
            logger.info(f"🚀 Streaming workflow start: {question[:100]}")
            initial_state = self._create_initial_state(question, history, streaming_mode=True)

            state = await asyncio.to_thread(self._parallel_execution_node, initial_state)
            state = await asyncio.to_thread(self._decision_router_node, state)

            current_agent = state.get("current_agent")
            route = state.get("supervisor_classification", {}).get("agent")
            logger.info(f"📍 Routed to: {current_agent} (router: {route})")

            # ── HELLO ──────────────────────────────────────────────────
            if route == "HELLO":
                return {
                    "answer_stream": self.hello_agent.process_streaming(question=state["question"]),
                    "references": [],
                    "status": "STREAMING",
                }

            # ── CALCULATOR (tính toán Python chính xác) ────────────────
            if route == "CALCULATOR":
                return {
                    "answer_stream": self.calculator_handler.process_streaming(
                        question=state["question"]
                    ),
                    "references": [
                        {
                            "document_id": "mb_financial_calculator",
                            "type": "TOOL",
                            "description": "Công cụ tính toán tài chính MB Bank",
                        }
                    ],
                    "status": "STREAMING",
                }

            # ── FAQ (dùng ngay kết quả đã chạy song song ở _parallel_execution_node) ─
            faq_parallel = state.get("faq_result", {})
            if route == "FAQ" and faq_parallel.get("status") == "STREAM_READY":
                reranked_faqs = faq_parallel.get("reranked_faqs") or []
                if reranked_faqs:
                    return {
                        "answer_stream": self.faq_agent.process_streaming(
                            question=state["question"],
                            reranked_faqs=reranked_faqs,
                            is_followup=state.get("is_followup", False),
                            context=state.get("context_summary", ""),
                        ),
                        "references": faq_parallel.get("references", []),
                        "status": "STREAMING",
                    }

            # ── GRADER + CORRECTIVE RAG LOOP (non-blocking threadpool) ─
            if current_agent in ("GRADER", "QUERY_REWRITER"):
                while True:
                    if current_agent == "QUERY_REWRITER":
                        state = await asyncio.to_thread(self._query_rewriter_node, state)
                        current_agent = state.get("current_agent")
                        if current_agent == "RETRIEVER":
                            state = await asyncio.to_thread(self._retriever_node, state)
                            current_agent = "GRADER"
                        else:
                            break

                    if current_agent == "GRADER":
                        state = await asyncio.to_thread(self._grader_node, state)
                        current_agent = state.get("current_agent")
                        if current_agent == "GENERATOR":
                            return {
                                "answer_stream": self.generator_agent.process_streaming(
                                    question=state["question"],
                                    documents=state.get("qualified_documents", []),
                                    references=state.get("references", []),
                                    history=history or [],
                                    is_followup=state.get("is_followup", False),
                                    context_summary=state.get("context_summary", ""),
                                ),
                                "references": state.get("references", []),
                                "status": "STREAMING",
                            }
                        if current_agent == "QUERY_REWRITER":
                            continue
                        break

            # ── NOT_ENOUGH_INFO ────────────────────────────────────────
            if current_agent == "NOT_ENOUGH_INFO":
                return {
                    "answer_stream": self.not_enough_info_agent.process_streaming(
                        question=state["question"],
                        support_phone=settings.SUPPORT_PHONE,
                    ),
                    "references": [],
                    "status": "STREAMING",
                }

            # ── CHATTER ────────────────────────────────────────────────
            if current_agent == "CHATTER":
                return {
                    "answer_stream": self.chatter_agent.process_streaming(
                        question=state["question"],
                        history=state.get("history", []),
                        support_phone=settings.SUPPORT_PHONE,
                    ),
                    "references": [{"document_id": "support_contact", "type": "SUPPORT"}],
                    "status": "STREAMING",
                }

            # ── OTHER ──────────────────────────────────────────────────
            if current_agent == "OTHER":
                return {
                    "answer_stream": self.other_agent.process_streaming(
                        question=state["question"],
                        support_phone=settings.SUPPORT_PHONE,
                    ),
                    "references": [],
                    "status": "STREAMING",
                }

            # ── REPORTER ───────────────────────────────────────────────
            if current_agent == "REPORTER":
                state = await asyncio.to_thread(self._reporter_node, state)
                answer_text = state.get("answer", "")

                async def reporter_generator():
                    for word in answer_text.split():
                        yield word + " "
                        await asyncio.sleep(0.01)

                return {
                    "answer_stream": reporter_generator(),
                    "references": state.get("references", []),
                    "status": state.get("status", "SUCCESS"),
                }

            logger.warning(f"Unknown route: {current_agent}")

            async def fallback_generator():
                yield "Xin lỗi, không thể xử lý yêu cầu này."

            return {"answer_stream": fallback_generator(), "references": [], "status": "ERROR"}

        except Exception as e:
            logger.error(f"❌ Streaming workflow error: {e}", exc_info=True)

            async def error_generator():
                yield "Xin lỗi, hệ thống gặp sự cố."

            return {"answer_stream": error_generator(), "references": [], "status": "ERROR"}

    def _create_initial_state(
        self, question: str, history: List = None, streaming_mode: bool = False
    ) -> ChatbotState:
        return ChatbotState(
            question=question,
            original_question=question,
            history=history or [],
            is_followup=False,
            context_summary="",
            relevant_context="",
            current_agent="parallel_execution",
            documents=[],
            qualified_documents=[],
            references=[],
            answer="",
            status="",
            iteration_count=0,
            supervisor_classification={},
            faq_result={},
            retriever_result={},
            parallel_mode=False,
            streaming_mode=streaming_mode,
        )

    def __del__(self):
        if hasattr(self, "executor"):
            try:
                self.executor.shutdown(wait=False)
            except Exception:
                pass
