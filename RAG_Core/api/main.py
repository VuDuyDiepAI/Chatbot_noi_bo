# RAG_Core/api/main.py

from pathlib import Path
from typing import AsyncIterator, List, Optional
import asyncio
import json
import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import httpx

from .schemas import (
    CalculationRequest,
    ChatRequest,
    ChatResponse,
    DocumentReference,
    HealthResponse,
)
from config.settings import settings
from tools.banking_calculator import (
    MB_PRODUCT_RATES,
    calculate_annuity_loan,
    calculate_declining_balance_loan,
    calculate_savings_interest,
    calculate_simple_interest,
    extract_financial_params_regex,
    format_calculation_markdown,
    lookup_mb_product,
)
from utils.text_utils import strip_accents

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Lazy-safe imports so Web UI & Financial Calculator remain operational even if
# optional ML/DB services are not started yet in local preview environments.
try:
    from database.milvus_client import milvus_client
    from services.document_url_service import document_url_service
    from tools.hybrid_search import hybrid_searcher
    from workflow.rag_workflow import RAGWorkflow
    _RAG_DEPS_READY = True
except Exception as _dep_err:
    logger.warning(f"⚠️ RAG runtime dependencies partially unavailable: {_dep_err}")
    milvus_client = None
    document_url_service = None
    hybrid_searcher = None
    RAGWorkflow = None
    _RAG_DEPS_READY = False

app = FastAPI(
    title="MB Bank Internal Digital AI API",
    description=(
        "API trợ lý AI nội bộ Ngân hàng TMCP Quân đội (MB Bank) — Routing RAG Workflow với Hybrid Search, "
        "Corrective RAG, kiểm soát hiệu lực văn bản và công cụ tính toán tài chính"
    ),
    version="3.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount built-in Web Workspace UI
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.is_dir():
    app.mount("/ui/static", StaticFiles(directory=str(FRONTEND_DIR)), name="ui-static")

rag_workflow = None


@app.on_event("startup")
async def startup_event():
    global rag_workflow
    if not _RAG_DEPS_READY or RAGWorkflow is None:
        logger.warning("⚠️ Running in lightweight UI/Calculator mode (RAG dependencies missing)")
        return
    try:
        rag_workflow = RAGWorkflow()
        logger.info("✅ RAG Workflow initialized successfully")
        logger.info("✅ Document URL service initialized")
    except Exception as e:
        logger.error(f"⚠️ Failed to initialize RAG Workflow: {e}")


@app.get("/ui", include_in_schema=False)
async def serve_web_ui():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(404, "Web UI assets not found")
    return FileResponse(str(index_path))


@app.get("/", response_model=dict)
async def root():
    return {
        "service": "Digital Banking Internal RAG Chatbot API",
        "version": "3.2.0",
        "architecture": "Routing RAG Workflow (LangGraph + Corrective RAG)",
        "assistant": settings.ASSISTANT_NAME,
        "bank": settings.BANK_FULL_NAME,
        "features": [
            "web-workspace-ui",
            "streaming-sse",
            "routing-rag-workflow",
            "hybrid-search-bm25-vector",
            "corrective-rag-query-rewrite",
            "document-lifecycle-filter",
            "financial-calculator-tool",
            "document-urls",
            "inline-citations",
        ],
        "endpoints": {
            "ui": "/ui",
            "chat": "/chat",
            "calculate": "/api/calculate",
            "rates": "/api/rates",
            "health": "/health",
            "workflow": "/workflow",
        },
        "url_config": {
            "public_url_override": settings.NGROK_PUBLIC_URL is not None,
            "url_replacement_enabled": settings.ENABLE_URL_REPLACEMENT,
        },
    }


def enrich_references_with_urls(references: List[dict]) -> List[dict]:
    if not document_url_service:
        return references
    try:
        return document_url_service.enrich_references_with_urls(references)
    except Exception as e:
        logger.error(f"Error enriching references: {e}")
        return references


async def generate_streaming_response(question: str, history: List) -> AsyncIterator[str]:
    try:
        logger.info(f"🚀 Starting streaming for: {question[:50]}...")

        start_chunk = {"type": "start", "content": None, "references": None, "status": "processing"}
        yield f"data: {json.dumps(start_chunk, ensure_ascii=False)}\n\n"
        await asyncio.sleep(0.01)

        result = await rag_workflow.run_with_streaming(question, history)

        answer_stream = result.get("answer_stream")
        references = result.get("references", [])

        if answer_stream:
            chunk_count = 0
            async for chunk in answer_stream:
                if chunk:
                    chunk_count += 1
                    chunk_data = {
                        "type": "chunk",
                        "content": chunk,
                        "references": None,
                        "status": None,
                    }
                    yield f"data: {json.dumps(chunk_data, ensure_ascii=False)}\n\n"
                    await asyncio.sleep(0.001)
            logger.info(f"✅ Streamed {chunk_count} chunks")
        else:
            error_chunk = {
                "type": "chunk",
                "content": "Không thể tạo câu trả lời.",
                "references": None,
                "status": None,
            }
            yield f"data: {json.dumps(error_chunk, ensure_ascii=False)}\n\n"

        if references:
            enriched_refs = enrich_references_with_urls(references)
            serializable_refs = []
            for ref in enriched_refs:
                ref_dict = {
                    "document_id": ref.get("document_id", ""),
                    "type": ref.get("type", "DOCUMENT"),
                    "description": ref.get("description", ""),
                    "section_path": ref.get("section_path", ""),
                    "page_num": ref.get("page_num", 0),
                    "doc_number": ref.get("doc_number", ""),
                    "effective_date": ref.get("effective_date", ""),
                    "effective_status": ref.get("effective_status", ""),
                    "retrieval_source": ref.get("retrieval_source", ""),
                }
                if ref.get("url"):
                    ref_dict["url"] = ref["url"]
                    ref_dict["filename"] = ref.get("filename", "")
                    ref_dict["file_type"] = ref.get("file_type", "")
                serializable_refs.append(ref_dict)

            ref_chunk = {
                "type": "references",
                "content": None,
                "references": serializable_refs,
                "status": None,
            }
            yield f"data: {json.dumps(ref_chunk, ensure_ascii=False)}\n\n"
            logger.info(f"📚 Sent {len(serializable_refs)} enriched references")

        end_chunk = {
            "type": "end",
            "content": None,
            "references": None,
            "status": result.get("status", "SUCCESS"),
        }
        yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"

    except Exception as e:
        logger.error(f"❌ Streaming error: {e}", exc_info=True)
        error_chunk = {
            "type": "error",
            "content": f"Lỗi: {str(e)}",
            "references": None,
            "status": "ERROR",
        }
        yield f"data: {json.dumps(error_chunk, ensure_ascii=False)}\n\n"


def _try_deterministic_calculation(question: str) -> Optional[dict]:
    """Run exact Python Decimal calculator first for any loan/savings math prompt."""
    params = extract_financial_params_regex(question)
    has_duration = bool(params.get("term_months") or params.get("days"))
    if params.get("principal") and params.get("annual_rate_pct") is not None and has_duration:
        ctype = params.get("calc_type", "declining_balance")
        if ctype == "savings":
            calc_res = calculate_savings_interest(
                params["principal"], params["annual_rate_pct"], int(params["term_months"])
            )
        elif ctype == "annuity":
            calc_res = calculate_annuity_loan(
                params["principal"], params["annual_rate_pct"], int(params["term_months"])
            )
        elif ctype == "simple_interest" or (params.get("days") and not params.get("term_months")):
            calc_res = calculate_simple_interest(
                params["principal"],
                params["annual_rate_pct"],
                term_months=params.get("term_months"),
                days=params.get("days"),
            )
        else:
            calc_res = calculate_declining_balance_loan(
                params["principal"], params["annual_rate_pct"], int(params["term_months"])
            )
        return {
            "answer": format_calculation_markdown(calc_res, program_info=params.get("program")),
            "references": [
                {
                    "document_id": "mb_financial_calculator",
                    "type": "TOOL",
                    "description": f"Công cụ tính toán tài chính MB ({calc_res.get('method_label', '')})",
                    "effective_status": "active",
                }
            ],
            "status": "SUCCESS",
        }
    return None


def _build_mb_ollama_messages(question: str, history: List) -> List[dict]:
    rate_lines = [
        f"- {info['name']}: {info['annual_rate_pct']:.2f}%/năm (tối đa {info['max_term_months']} tháng) — {info['note']}"
        for info in MB_PRODUCT_RATES.values()
    ]
    system_prompt = (
        f"Bạn là {settings.ASSISTANT_NAME} của {settings.BANK_FULL_NAME}.\n"
        "Phong cách: chuyên nghiệp, chuẩn xác, rõ ràng, súc tích bằng tiếng Việt, trình bày Markdown có đề mục và gạch đầu dòng dễ đọc.\n"
        "Biểu lãi suất tham khảo hiện có trong hệ thống MB:\n"
        + "\n".join(rate_lines)
        + f"\n- Tổng đài hỗ trợ nội bộ MB: {settings.SUPPORT_PHONE}\n\n"
        "Nguyên tắc bắt buộc:\n"
        "1. Không tự bịa số hiệu thông tư, số quyết định hoặc ngày ban hành cụ thể khi chưa được gắn kho văn bản Milvus.\n"
        "2. Với câu hỏi quy trình/chính sách nội bộ MB (tín dụng cá nhân, SME MB Biz, phân quyền BIZ MBBank, hồ sơ vay), "
        "hãy trình bày đầy đủ khung nghiệp vụ chuẩn thực tiễn của ngân hàng thương mại / MB Bank và nhắc cán bộ đối chiếu văn bản điều hành hiện hành tại đơn vị khi trình phê duyệt.\n"
        "3. Nếu câu hỏi liên quan tính lãi vay chi tiết theo từng kỳ, gợi ý thêm cán bộ dùng mục 'Tính lãi & Khoản vay' để xuất bảng Excel CSV."
    )
    messages: List[dict] = [{"role": "system", "content": system_prompt}]
    for item in (history or [])[-10:]:
        if isinstance(item, dict):
            role = item.get("role")
            content = (item.get("content") or "").strip()
        else:
            role = getattr(item, "role", None)
            content = (getattr(item, "content", "") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})

    if not messages or messages[-1].get("role") != "user" or messages[-1].get("content") != question.strip():
        messages.append({"role": "user", "content": question.strip()})
    return messages


def _get_live_ollama_url() -> Optional[str]:
    url = (settings.OLLAMA_URL or "").strip().rstrip("/")
    if not url or "host.docker.internal" in url:
        return None
    return url


async def _stream_direct_ollama(question: str, history: List) -> AsyncIterator[str]:
    ollama_url = _get_live_ollama_url()
    if not ollama_url:
        async for ev in _stream_static_result(_handle_lightweight_chat(question)):
            yield ev
        return

    start_chunk = {"type": "start", "content": None, "references": None, "status": "processing"}
    yield f"data: {json.dumps(start_chunk, ensure_ascii=False)}\n\n"

    payload = {
        "model": settings.LLM_MODEL,
        "messages": _build_mb_ollama_messages(question, history),
        "stream": True,
        "options": {"temperature": 0.2},
    }

    streamed_any = False
    try:
        timeout = httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", f"{ollama_url}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    delta = (data.get("message") or {}).get("content") or data.get("response") or ""
                    if delta:
                        streamed_any = True
                        chunk_data = {"type": "chunk", "content": delta, "references": None, "status": None}
                        yield f"data: {json.dumps(chunk_data, ensure_ascii=False)}\n\n"
                    if data.get("done"):
                        break

        refs = [
            {
                "document_id": f"ollama_{settings.LLM_MODEL}",
                "type": "TOOL",
                "description": f"Mô hình AI MB ({settings.LLM_MODEL}) · Kết nối trực tiếp Colab GPU",
                "effective_status": "active",
            }
        ]
        ref_chunk = {"type": "references", "content": None, "references": refs, "status": None}
        yield f"data: {json.dumps(ref_chunk, ensure_ascii=False)}\n\n"
        end_chunk = {"type": "end", "content": None, "references": None, "status": "SUCCESS"}
        yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"
    except Exception as e:
        logger.warning(f"⚠️ Direct Ollama streaming failed ({ollama_url}): {e}")
        if not streamed_any:
            fallback = _handle_lightweight_chat(question)
            if fallback.get("status") == "LOCAL_MODE":
                fallback["answer"] = (
                    f"### Không kết nối được tới máy chủ model Colab (`{settings.LLM_MODEL}`)\n\n"
                    f"Địa chỉ cấu hình hiện tại: `{ollama_url}`.\n\n"
                    f"Chi tiết: `{e}`\n\n"
                    "Vui lòng kiểm tra tab Google Colab còn đang chạy Ô 3 (`cloudflared`) và cập nhật lại `OLLAMA_URL` trong file `.env` nếu link tunnel đã đổi."
                )
            for line in (fallback.get("answer") or "").splitlines(keepends=True):
                yield f"data: {json.dumps({'type': 'chunk', 'content': line, 'references': None, 'status': None}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'end', 'content': None, 'references': None, 'status': 'DEGRADED'}, ensure_ascii=False)}\n\n"
        else:
            yield f"data: {json.dumps({'type': 'end', 'content': None, 'references': None, 'status': 'PARTIAL'}, ensure_ascii=False)}\n\n"


async def _call_direct_ollama(question: str, history: List) -> dict:
    ollama_url = _get_live_ollama_url()
    if not ollama_url:
        return _handle_lightweight_chat(question)
    payload = {
        "model": settings.LLM_MODEL,
        "messages": _build_mb_ollama_messages(question, history),
        "stream": False,
        "options": {"temperature": 0.2},
    }
    try:
        timeout = httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{ollama_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            answer = ((data.get("message") or {}).get("content") or data.get("response") or "").strip()
            if answer:
                return {
                    "answer": answer,
                    "references": [
                        {
                            "document_id": f"ollama_{settings.LLM_MODEL}",
                            "type": "TOOL",
                            "description": f"Mô hình AI MB ({settings.LLM_MODEL}) · Kết nối trực tiếp Colab GPU",
                            "effective_status": "active",
                        }
                    ],
                    "status": "SUCCESS",
                }
    except Exception as e:
        logger.warning(f"⚠️ Direct Ollama invoke failed ({ollama_url}): {e}")
    return _handle_lightweight_chat(question)


def _handle_lightweight_chat(question: str) -> dict:
    """
    Chế độ cục bộ khi chưa bật Milvus / Ollama:
    - Vẫn tính toán tài chính chính xác (Python Decimal) cho câu hỏi vay/gửi tiết kiệm.
    - Trả lời bảng lãi suất tham khảo & chào hỏi.
    - Hướng dẫn rõ ràng với câu hỏi cần tra cứu kho văn bản Milvus.
    """
    q_norm = strip_accents((question or "").lower()).strip()

    # 1. Tính toán tài chính trực tiếp bằng regex + Python Decimal
    calc_direct = _try_deterministic_calculation(question)
    if calc_direct:
        return calc_direct

    # 2. Chào hỏi / giới thiệu
    greet_words = ("xin chao", "chao ban", "hello", "hi ", "ban la ai", "ban co the lam gi")
    if q_norm in ("hi", "hello", "chao") or any(w in q_norm for w in greet_words):
        return {
            "answer": (
                f"Xin chào! Tôi là **{settings.ASSISTANT_NAME}**.\n\n"
                "Tôi có thể hỗ trợ bạn:\n"
                "- **Tra cứu quy định, thông tư, quy trình nghiệp vụ nội bộ MB Bank** kèm trích dẫn nguồn và hiệu lực văn bản.\n"
                "- **Tính toán lãi vay, lịch trả nợ dư nợ giảm dần / EMI và lãi tiết kiệm** chính xác tuyệt đối.\n\n"
                "Bạn có thể thử hỏi ngay: *\"Vay mua nhà 500 triệu trong 60 tháng theo dư nợ giảm dần mỗi tháng trả bao nhiêu?\"*"
            ),
            "references": [],
            "status": "SUCCESS",
        }

    # 3. Tra cứu nhanh biểu lãi suất tham khảo MB Bank
    if any(k in q_norm for k in ("lai suat", "goi vay", "san pham", "tiet kiem")):
        prog = lookup_mb_product(question)
        if prog:
            ans = (
                f"### Lãi suất tham khảo — {prog['name']}\n"
                f"- **Lãi suất/năm**: **{prog['annual_rate_pct']:.2f}%/năm** ({prog['monthly_rate_pct']:.2f}%/tháng)\n"
                f"- **Thời hạn tối đa**: **{prog['max_term_months']} tháng**\n"
                f"- **Ghi chú**: {prog['note']}\n\n"
                "> *Mở mục **Tính lãi & Khoản vay** ở thanh bên trái để tính chi tiết lịch trả nợ từng kỳ và xuất Excel CSV.*"
            )
        else:
            rows = [
                "| Sản phẩm Ngân hàng MB | Lãi suất/năm | Thời hạn tối đa |",
                "| :--- | ---: | ---: |",
            ]
            for info in MB_PRODUCT_RATES.values():
                rows.append(
                    f"| {info['name']} | **{info['annual_rate_pct']:.2f}%** | {info['max_term_months']} tháng |"
                )
            ans = (
                "### Biểu lãi suất tham khảo Ngân hàng TMCP Quân đội (MB)\n\n"
                + "\n".join(rows)
                + "\n\n> *Lưu ý: Số liệu mang tính tham khảo; đối chiếu biểu lãi suất điều hành hiện hành của MB khi trình duyệt.*"
            )
        return {
            "answer": ans,
            "references": [
                {
                    "document_id": "mb_reference_rates",
                    "type": "TOOL",
                    "description": "Biểu lãi suất tham khảo sản phẩm MB Bank",
                    "effective_status": "active",
                }
            ],
            "status": "SUCCESS",
        }

    # 4. Câu hỏi cần tra cứu kho văn bản Milvus + LLM Ollama
    return {
        "answer": (
            "### Chế độ ngoại tuyến (chưa kết nối kho văn bản Milvus / Ollama)\n\n"
            "Câu hỏi này cần truy xuất kho văn bản nội bộ MB Bank từ **Milvus** và tổng hợp bằng **Ollama (`gpt-oss:20b`)**, "
            "hiện chưa được khởi động trên máy.\n\n"
            "**Những tính năng hoạt động ngay lập tức:**\n"
            "- Hỏi tính lãi vay trực tiếp tại đây, ví dụ: *\"Vay mua nhà 500 triệu trong 60 tháng mỗi tháng trả bao nhiêu?\"*\n"
            "- Tra cứu biểu lãi suất tham khảo hoặc mở mục **Tính lãi & Khoản vay** để xem lịch trả nợ chi tiết và xuất CSV.\n\n"
            "**Để bật đầy đủ tra cứu văn bản nội bộ:** chạy `docker compose up -d` và đảm bảo Ollama đang chạy `gpt-oss:20b`."
        ),
        "references": [],
        "status": "LOCAL_MODE",
    }


async def _stream_static_result(result: dict) -> AsyncIterator[str]:
    start_chunk = {"type": "start", "content": None, "references": None, "status": "processing"}
    yield f"data: {json.dumps(start_chunk, ensure_ascii=False)}\n\n"
    for line in (result.get("answer") or "").splitlines(keepends=True):
        chunk_data = {"type": "chunk", "content": line, "references": None, "status": None}
        yield f"data: {json.dumps(chunk_data, ensure_ascii=False)}\n\n"
        await asyncio.sleep(0.008)
    refs = result.get("references") or []
    if refs:
        ref_chunk = {"type": "references", "content": None, "references": refs, "status": None}
        yield f"data: {json.dumps(ref_chunk, ensure_ascii=False)}\n\n"
    end_chunk = {"type": "end", "content": None, "references": None, "status": result.get("status", "SUCCESS")}
    yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"


@app.post("/chat")
async def chat(request: ChatRequest):
    try:
        if not rag_workflow:
            # 1. Always run exact Python Decimal calculator first (zero LLM math error)
            calc_res = _try_deterministic_calculation(request.question)
            if calc_res:
                if request.stream:
                    return StreamingResponse(
                        _stream_static_result(calc_res),
                        media_type="text/event-stream",
                        headers={
                            "Cache-Control": "no-cache",
                            "Connection": "keep-alive",
                            "X-Accel-Buffering": "no",
                        },
                    )
                refs = [
                    DocumentReference(
                        document_id=r.get("document_id", "local"),
                        type=r.get("type", "TOOL"),
                        description=r.get("description"),
                        effective_status=r.get("effective_status"),
                    )
                    for r in calc_res.get("references", [])
                ]
                return ChatResponse(
                    answer=calc_res["answer"],
                    references=refs,
                    status=calc_res.get("status", "SUCCESS"),
                )

            # 2. Stream live from configured Ollama (e.g., Colab GPU tunnel) when available
            if request.stream:
                return StreamingResponse(
                    _stream_direct_ollama(request.question, request.history),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Accel-Buffering": "no",
                    },
                )

            local_res = await _call_direct_ollama(request.question, request.history)
            refs = [
                DocumentReference(
                    document_id=r.get("document_id", "local"),
                    type=r.get("type", "TOOL"),
                    description=r.get("description"),
                    effective_status=r.get("effective_status"),
                )
                for r in local_res.get("references", [])
            ]
            return ChatResponse(
                answer=local_res["answer"],
                references=refs,
                status=local_res.get("status", "SUCCESS"),
            )

        question = request.question
        if request.include_expired and "hết hiệu lực" not in question.lower():
            question = f"{question} (bao gồm cả văn bản cũ đã hết hiệu lực nếu liên quan)"

        logger.info(f"📨 Question: {question[:100]}... (stream={request.stream})")

        if request.stream:
            return StreamingResponse(
                generate_streaming_response(question, request.history),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        result = rag_workflow.run(question, request.history)

        raw_references = result.get("references", [])
        enriched_references = enrich_references_with_urls(raw_references)

        references = [
            DocumentReference(
                document_id=ref.get("document_id", "unknown"),
                type=ref.get("type", "DOCUMENT"),
                description=ref.get("description"),
                url=ref.get("url"),
                filename=ref.get("filename"),
                file_type=ref.get("file_type"),
                section_path=ref.get("section_path"),
                page_num=ref.get("page_num"),
                doc_number=ref.get("doc_number"),
                effective_date=ref.get("effective_date"),
                effective_status=ref.get("effective_status"),
                retrieval_source=ref.get("retrieval_source"),
            )
            for ref in enriched_references
        ]

        return ChatResponse(
            answer=result.get("answer", "Lỗi xử lý câu hỏi"),
            references=references,
            status=result.get("status", "ERROR"),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Chat endpoint error: {e}", exc_info=True)
        raise HTTPException(500, f"Internal server error: {str(e)}")


# =====================================================================
# DETERMINISTIC FINANCIAL CALCULATOR API (0ms LLM latency)
# =====================================================================

@app.get("/api/rates")
async def get_reference_rates():
    """Trả về biểu lãi suất tham khảo sản phẩm Ngân hàng MB."""
    return {"status": "success", "programs": MB_PRODUCT_RATES}


@app.post("/api/calculate")
async def calculate_financial(req: CalculationRequest):
    """Tính toán lãi vay, lịch trả nợ, lãi tiết kiệm bằng Python Decimal chính xác."""
    try:
        if req.calc_type == "declining_balance":
            if not req.term_months:
                raise HTTPException(400, "term_months is required")
            res = calculate_declining_balance_loan(
                req.principal, req.annual_rate_pct, req.term_months
            )
        elif req.calc_type == "annuity":
            if not req.term_months:
                raise HTTPException(400, "term_months is required")
            res = calculate_annuity_loan(req.principal, req.annual_rate_pct, req.term_months)
        elif req.calc_type == "simple_interest":
            res = calculate_simple_interest(
                req.principal,
                req.annual_rate_pct,
                term_months=req.term_months,
                days=req.days,
            )
        elif req.calc_type == "savings":
            if not req.term_months:
                raise HTTPException(400, "term_months is required")
            res = calculate_savings_interest(
                req.principal,
                req.annual_rate_pct,
                req.term_months,
                compound_monthly=bool(req.compound_monthly),
            )
        else:
            raise HTTPException(400, f"Unsupported calc_type: {req.calc_type}")

        return {"status": "success", "result": res}
    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(400, str(ve))
    except Exception as e:
        raise HTTPException(500, f"Calculation error: {str(e)}")


@app.post("/hybrid-index/refresh")
async def refresh_hybrid_index():
    """Làm mới cache chỉ mục BM25 sau khi nạp thêm hoặc cập nhật văn bản mới."""
    if hybrid_searcher:
        hybrid_searcher.invalidate()
    return {"status": "success", "message": "BM25 index cache invalidated; will rebuild on next query"}


@app.get("/health", response_model=HealthResponse)
async def health_check():
    try:
        db_connected = False
        if milvus_client:
            try:
                db_connected = milvus_client.check_connection()
            except Exception as db_error:
                logger.warning(f"Database check failed: {db_error}")

        workflow_ready = rag_workflow is not None
        url_service_ready = (
            document_url_service is not None and document_url_service.collection is not None
        )

        if db_connected and workflow_ready:
            message = "Hệ thống hoạt động bình thường"
            if url_service_ready:
                message += " (Hybrid Search + Document URLs)"
            return HealthResponse(status="healthy", message=message, database_connected=True)
        if workflow_ready and not db_connected:
            return HealthResponse(
                status="degraded",
                message="Mất kết nối cơ sở dữ liệu",
                database_connected=False,
            )
        live_ollama = _get_live_ollama_url()
        if live_ollama:
            return HealthResponse(
                status="healthy",
                message=f"Chế độ Trợ lý AI trực tiếp (Ollama {settings.LLM_MODEL}) + Công cụ tính toán MB",
                database_connected=False,
            )
        return HealthResponse(
            status="degraded",
            message="Chế độ giao diện & Công cụ tính toán (chưa kết nối Milvus/Ollama)",
            database_connected=False,
        )
    except Exception as e:
        return HealthResponse(status="unhealthy", message=f"Lỗi: {str(e)}", database_connected=False)


@app.get("/workflow")
@app.get("/agents")
async def list_workflow_nodes():
    return {
        "architecture": "Routing RAG Workflow with Corrective RAG",
        "nodes": {
            "ROUTER": "Phân loại yêu cầu và chuẩn hóa ngữ cảnh hội thoại (follow-up)",
            "HELLO": "Xử lý chào hỏi, cảm ơn, giới thiệu trợ lý",
            "CALCULATOR": "Công cụ Python tính lãi vay, lịch trả nợ, tiết kiệm (không để LLM tự tính)",
            "FAQ": "Tra cứu câu hỏi thường gặp có rerank BGE",
            "RETRIEVER": "Hybrid Search (Vector + BM25 + Weighted RRF + lọc văn bản hết hiệu lực)",
            "GRADER": "Chấm điểm liên quan bằng BAAI/bge-reranker-v2-m3 (sigmoid [0, 1])",
            "QUERY_REWRITER": "Corrective RAG — tự viết lại truy vấn tối đa 1-2 vòng khi chưa tìm thấy",
            "GENERATOR": "Tổng hợp câu trả lời kèm trích dẫn nguồn nguyên văn (streaming)",
            "NOT_ENOUGH_INFO": "Phản hồi an toàn khi thiếu tài liệu còn hiệu lực (không bịa)",
            "CHATTER": "Hỗ trợ khi người dùng gặp bất tiện",
            "REPORTER": "Kiểm tra trạng thái kết nối DB và báo cáo hệ thống",
            "OTHER": "Từ chối lịch sự yêu cầu ngoài phạm vi nghiệp vụ",
        },
        "features": {
            "web_ui": "/ui",
            "streaming": True,
            "hybrid_search": settings.HYBRID_SEARCH_ENABLED,
            "filter_expired_docs": settings.FILTER_EXPIRED_DOCS,
            "max_rewrite_attempts": settings.MAX_REWRITE_ATTEMPTS,
            "financial_calculator": True,
            "inline_citations": True,
        },
        "status": "ready" if rag_workflow else "ui_only",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=settings.RAG_API_PORT, log_level="info")
