# RAG_Core/api/main.py

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, List, Optional
import asyncio
import json
import logging

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import httpx
from pydantic import BaseModel

from .schemas import (
    CalculationRequest,
    ChatRequest,
    ChatResponse,
    DocumentReference,
    HealthResponse,
)
from config.settings import settings
from services.local_kb_service import local_kb_service
from tools.banking_calculator import (
    MB_PRODUCT_RATES,
    calculate_annuity_loan,
    calculate_declining_balance_loan,
    calculate_savings_interest,
    calculate_simple_interest,
    extract_financial_params_regex,
    format_calculation_markdown,
    lookup_mb_product,
    vnd_to_vietnamese_words,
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

rag_workflow = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global rag_workflow
    if not _RAG_DEPS_READY or RAGWorkflow is None:
        logger.info("ℹ️ Running in Grounded Local KB + Calculator mode (Milvus dependencies not active)")
    else:
        try:
            rag_workflow = RAGWorkflow()
            logger.info("✅ RAG Workflow initialized successfully")
        except Exception as e:
            logger.error(f"⚠️ Failed to initialize RAG Workflow: {e}")
    yield


app = FastAPI(
    title="MB Bank Internal Digital AI API",
    description=(
        "API trợ lý AI nội bộ Ngân hàng TMCP Quân đội (MB Bank) — Routing RAG Workflow với Hybrid Search, "
        "Corrective RAG, kiểm soát hiệu lực văn bản và công cụ tính toán tài chính"
    ),
    version="3.3.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount built-in Web Workspace UI & Shared Brand Assets
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
if ASSETS_DIR.is_dir():
    app.mount("/ui/assets", StaticFiles(directory=str(ASSETS_DIR)), name="ui-assets")
if FRONTEND_DIR.is_dir():
    app.mount("/ui/static", StaticFiles(directory=str(FRONTEND_DIR)), name="ui-static")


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


def _build_grounded_ollama_messages(
    question: str,
    history: List,
    chunks: List[dict],
    faqs: List[dict],
) -> List[dict]:
    """Strict Grounded RAG prompt: LLM may ONLY synthesize from verified internal MB excerpts."""
    context_blocks = []
    for idx, f in enumerate(faqs, 1):
        context_blocks.append(
            f"[FAQ #{idx}] Câu hỏi chuẩn: {f.get('question','')}\nTrả lời chuẩn: {f.get('answer','')}"
        )
    for idx, ch in enumerate(chunks, 1):
        code_lbl = f"Số hiệu: {ch.get('doc_number')} | " if ch.get("doc_number") else ""
        context_blocks.append(
            f"[Văn bản #{idx}] {code_lbl}Tài liệu: {ch.get('filename')} | "
            f"Mục: {ch.get('section_path','')} | Trang {ch.get('page_num', 1)} | "
            f"Trạng thái: {ch.get('effective_status','active')}\n"
            f"Nội dung: {ch.get('content','')}"
        )

    joined_context = "\n\n".join(context_blocks)
    system_prompt = (
        f"Bạn là {settings.ASSISTANT_NAME} của {settings.BANK_FULL_NAME}.\n"
        "QUY TẮC BẮT BUỘC CỦA TRỢ LÝ NỘI BỘ NGÂN HÀNG:\n"
        "1. CHỈ ĐƯỢC PHÉP trả lời dựa trên thông tin có trong phần 'TÀI LIỆU NỘI BỘ MB BANK' dưới đây.\n"
        "2. TUYỆT ĐỐI KHÔNG tự suy diễn, không lấy kiến thức bên ngoài internet để bịa thêm hạn mức, lãi suất hay quy định không có trong đoạn trích.\n"
        "3. Luôn trích dẫn rõ Số hiệu văn bản (ví dụ: `(Theo 01/2025/QĐ-MB)`) ngay sau thông tin quy định.\n"
        "4. Nếu người dùng hỏi một chi tiết vượt ngoài nội dung đoạn trích hiện có, hãy nêu rõ phần đã có trong văn bản và báo phần chi tiết kia chưa có trong tài liệu được nạp.\n"
        "5. Trình bày tiếng Việt chuyên nghiệp, rõ ràng bằng Markdown.\n\n"
        f"=== TÀI LIỆU NỘI BỘ MB BANK ===\n{joined_context}\n==============================="
    )

    messages: List[dict] = [{"role": "system", "content": system_prompt}]
    for item in (history or [])[-6:]:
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


def _format_grounded_fallback_markdown(chunks: List[dict], faqs: List[dict]) -> str:
    """Deterministic grounded synthesis from internal MB documents when Ollama tunnel is offline."""
    parts: List[str] = []
    for f in faqs:
        parts.append(f"### Giải đáp nghiệp vụ nội bộ MB\n\n{f.get('answer', '')}")
    for ch in chunks:
        num = ch.get("doc_number")
        head = ch.get("section_path") or ch.get("filename") or "Trích lục văn bản nội bộ MB"
        cite = f" — `{num}`" if num else ""
        parts.append(f"### {head}{cite}\n\n{ch.get('content', '')}")
    parts.append(
        "\n> *Trích xuất trực tiếp từ kho văn bản nội bộ MB Bank còn hiệu lực. "
        "Vui lòng đối chiếu bản gốc văn bản điều hành khi trình phê duyệt.*"
    )
    return "\n\n".join(parts)


def _build_local_references(chunks: List[dict], faqs: List[dict]) -> List[dict]:
    refs: List[dict] = []
    seen = set()
    for f in faqs:
        fid = f.get("faq_id", "faq_mb")
        if fid not in seen:
            seen.add(fid)
            refs.append(
                {
                    "document_id": fid,
                    "type": "FAQ",
                    "description": f.get("question", "FAQ nội bộ MB Bank"),
                    "effective_status": "active",
                }
            )
    for ch in chunks:
        did = ch.get("document_id", "")
        if did and did not in seen:
            seen.add(did)
            refs.append(
                {
                    "document_id": did,
                    "type": "DOCUMENT",
                    "filename": ch.get("filename", did),
                    "description": ch.get("filename", did),
                    "doc_number": ch.get("doc_number", ""),
                    "effective_date": ch.get("effective_date", ""),
                    "effective_status": ch.get("effective_status", "active"),
                    "section_path": ch.get("section_path", ""),
                    "page_num": ch.get("page_num", 1),
                }
            )
    return refs


def _get_live_ollama_url() -> Optional[str]:
    url = (settings.OLLAMA_URL or "").strip().rstrip("/")
    if not url or "host.docker.internal" in url:
        return None
    return url


def _resolve_strict_local_route(question: str, history: List, include_expired: bool = False) -> dict:
    """
    Strict Internal Banking Router & Grounded Retrieval:
      - HELLO: chào hỏi / giới thiệu
      - CALCULATOR: tính toán tài chính chính xác bằng Python Decimal
      - OTHER: chặn cứng câu hỏi ngoài phạm vi nghiệp vụ MB Bank
      - RATES: bảng lãi suất tham khảo MB Bank
      - GROUNDED: tìm thấy văn bản/FAQ nội bộ MB còn hiệu lực -> cho phép tổng hợp có trích dẫn
      - NOT_ENOUGH_INFO: câu hỏi trong ngành nhưng chưa có văn bản nội bộ khớp -> từ chối an toàn, không bịa
    """
    q_norm = strip_accents((question or "").lower()).strip()

    # 1. Exact Python Decimal Calculator
    calc_direct = _try_deterministic_calculation(question)
    if calc_direct:
        return {"mode": "STATIC", "result": calc_direct}

    # 2. Greetings / Assistant Identity
    greet_words = ("xin chao", "chao ban", "chao buoi", "hello", "ban la ai", "ban co the lam gi", "cam on")
    if q_norm in ("hi", "hello", "chao", "xin chao") or any(w in q_norm for w in greet_words):
        return {
            "mode": "STATIC",
            "result": {
                "answer": (
                    f"Xin chào! Tôi là **{settings.ASSISTANT_NAME}** của **{settings.BANK_FULL_NAME}**.\n\n"
                    "Tôi hoạt động theo chế độ **kiểm soát nội bộ nghiêm ngặt** — chỉ phản hồi dựa trên:\n"
                    "- **Kho văn bản quy định, quy trình nghiệp vụ nội bộ MB Bank còn hiệu lực** (kèm trích dẫn số hiệu văn bản).\n"
                    "- **Công cụ tính lãi vay & tiền gửi chính xác tuyệt đối** theo biểu lãi suất tham khảo MB.\n\n"
                    "Bạn có thể tra cứu quy định vay mua nhà (`01/2025/QĐ-MB`), quy trình SME MB Biz (`18/2025/QĐ-MB`), "
                    "phân quyền BIZ MBBank (`09/2025/HD-MB`), hoặc tải thêm văn bản mới tại mục **Kho văn bản**."
                ),
                "references": [],
                "status": "SUCCESS",
            },
        }

    # 3. Strict Out-of-Scope Guardrail (reject non-banking topics immediately)
    if local_kb_service.is_out_of_scope(question, history):
        return {
            "mode": "STATIC",
            "result": {
                "answer": (
                    f"Xin lỗi, tôi là **{settings.ASSISTANT_NAME}** nên **chỉ hỗ trợ các nghiệp vụ trong phạm vi Ngân hàng TMCP Quân đội (MB Bank)** "
                    "(tra cứu văn bản quy định, sản phẩm tín dụng, tiền gửi, quy trình thẩm định, ngân hàng số BIZ/App MBBank và tính toán khoản vay).\n\n"
                    "Yêu cầu hiện tại nằm ngoài phạm vi nghiệp vụ nội bộ nên tôi xin phép không phản hồi. "
                    "Bạn vui lòng đặt câu hỏi liên quan đến công việc hoặc văn bản nội bộ MB Bank nhé."
                ),
                "references": [],
                "status": "OUT_OF_SCOPE",
            },
        }

    # 4. Search Grounded Internal Documents & FAQs FIRST
    grounded = local_kb_service.search_grounded(
        question=question,
        history=history,
        include_expired=include_expired,
        top_k=3,
    )
    chunks = grounded.get("chunks") or []
    faqs = grounded.get("faqs") or []

    # 5. Reference Rate Table (if asking directly about interest rates and no specific policy doc overrides)
    asking_rates_only = any(k in q_norm for k in ("bieu lai suat", "bang lai suat", "lai suat tham khao", "lai suat tiet kiem", "lai suat cac goi"))
    if asking_rates_only or (not chunks and not faqs and any(k in q_norm for k in ("lai suat", "tiet kiem"))):
        prog = lookup_mb_product(question)
        if prog and not any(k in q_norm for k in ("bieu lai suat", "bang lai suat", "tat ca")):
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
            "mode": "STATIC",
            "result": {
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
            },
        }

    # 6. Grounded Internal Documents Found -> Synthesize ONLY from verified chunks
    if chunks or faqs:
        return {
            "mode": "GROUNDED_RAG",
            "chunks": chunks,
            "faqs": faqs,
            "references": _build_local_references(chunks, faqs),
        }

    # 7. In-scope banking question BUT no internal document exists in KB -> Strict Safe Refusal (Zero Hallucination)
    return {
        "mode": "STATIC",
        "result": {
            "answer": (
                "### Chưa tìm thấy văn bản quy định nội bộ còn hiệu lực\n\n"
                "Hệ thống đã tra cứu kho tri thức nội bộ MB Bank nhưng **chưa có văn bản còn hiệu lực quy định về nội dung này** "
                "(hoặc văn bản liên quan đã chuyển sang trạng thái *Hết hiệu lực*).\n\n"
                "**Để đảm bảo tuân thủ nghiệp vụ ngân hàng, Trợ lý AI không tự suy đoán thông tin ngoài văn bản.** Bạn có thể:\n"
                "- Tải thông tư/quyết định/hướng dẫn liên quan lên mục **Kho văn bản** ở thanh bên trái để tra cứu ngay.\n"
                f"- Liên hệ tổng đài hỗ trợ nội bộ MB **{settings.SUPPORT_PHONE}** để được cung cấp văn bản điều hành mới nhất."
            ),
            "references": [],
            "status": "NOT_ENOUGH_INFO",
        },
    }


async def _stream_grounded_local_rag(
    question: str,
    history: List,
    include_expired: bool = False,
) -> AsyncIterator[str]:
    decision = _resolve_strict_local_route(question, history, include_expired=include_expired)
    if decision["mode"] == "STATIC":
        async for ev in _stream_static_result(decision["result"]):
            yield ev
        return

    chunks = decision["chunks"]
    faqs = decision["faqs"]
    refs = decision["references"]
    ollama_url = _get_live_ollama_url()

    start_chunk = {"type": "start", "content": None, "references": None, "status": "processing"}
    yield f"data: {json.dumps(start_chunk, ensure_ascii=False)}\n\n"

    streamed_any = False
    if ollama_url:
        payload = {
            "model": settings.LLM_MODEL,
            "messages": _build_grounded_ollama_messages(question, history, chunks, faqs),
            "stream": True,
            "options": {"temperature": 0.1},
        }
        try:
            timeout = httpx.Timeout(connect=8.0, read=120.0, write=20.0, pool=10.0)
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
                            yield f"data: {json.dumps({'type': 'chunk', 'content': delta, 'references': None, 'status': None}, ensure_ascii=False)}\n\n"
                        if data.get("done"):
                            break
        except Exception as e:
            logger.info(f"ℹ️ Ollama endpoint unavailable ({e}); using direct grounded excerpt synthesis.")

    if not streamed_any:
        fallback_md = _format_grounded_fallback_markdown(chunks, faqs)
        for line in fallback_md.splitlines(keepends=True):
            yield f"data: {json.dumps({'type': 'chunk', 'content': line, 'references': None, 'status': None}, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.008)

    if refs:
        yield f"data: {json.dumps({'type': 'references', 'content': None, 'references': refs, 'status': None}, ensure_ascii=False)}\n\n"
    yield f"data: {json.dumps({'type': 'end', 'content': None, 'references': None, 'status': 'SUCCESS'}, ensure_ascii=False)}\n\n"


async def _call_grounded_local_rag(
    question: str,
    history: List,
    include_expired: bool = False,
) -> dict:
    decision = _resolve_strict_local_route(question, history, include_expired=include_expired)
    if decision["mode"] == "STATIC":
        return decision["result"]

    chunks = decision["chunks"]
    faqs = decision["faqs"]
    refs = decision["references"]
    ollama_url = _get_live_ollama_url()

    if ollama_url:
        payload = {
            "model": settings.LLM_MODEL,
            "messages": _build_grounded_ollama_messages(question, history, chunks, faqs),
            "stream": False,
            "options": {"temperature": 0.1},
        }
        try:
            timeout = httpx.Timeout(connect=8.0, read=120.0, write=20.0, pool=10.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(f"{ollama_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
                answer = ((data.get("message") or {}).get("content") or data.get("response") or "").strip()
                if answer:
                    return {"answer": answer, "references": refs, "status": "SUCCESS"}
        except Exception as e:
            logger.info(f"ℹ️ Ollama endpoint unavailable ({e}); using direct grounded excerpt synthesis.")

    return {
        "answer": _format_grounded_fallback_markdown(chunks, faqs),
        "references": refs,
        "status": "SUCCESS",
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
            if request.stream:
                return StreamingResponse(
                    _stream_grounded_local_rag(
                        request.question,
                        request.history,
                        include_expired=bool(request.include_expired),
                    ),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Accel-Buffering": "no",
                    },
                )

            local_res = await _call_grounded_local_rag(
                request.question,
                request.history,
                include_expired=bool(request.include_expired),
            )
            refs = [
                DocumentReference(
                    document_id=r.get("document_id", "local"),
                    type=r.get("type", "DOCUMENT"),
                    description=r.get("description"),
                    filename=r.get("filename"),
                    doc_number=r.get("doc_number"),
                    effective_date=r.get("effective_date"),
                    effective_status=r.get("effective_status"),
                    section_path=r.get("section_path"),
                    page_num=r.get("page_num"),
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

        res["principal_words"] = vnd_to_vietnamese_words(int(req.principal))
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
    return {"status": "success", "message": "BM25 index cache refreshed"}


# =====================================================================
# LOCAL KNOWLEDGE BASE MANAGEMENT API (FOR "KHO VĂN BẢN" TAB)
# =====================================================================

class LocalStatusUpdateRequest(BaseModel):
    effective_status: str
    effective_date: Optional[str] = None


class LocalFaqAddRequest(BaseModel):
    question: str
    answer: str


@app.get("/api/local-kb/documents")
async def list_local_kb_documents():
    return {
        "status": "success",
        "documents": local_kb_service.list_documents(),
        "faqs": local_kb_service.list_faqs(),
    }


@app.post("/api/local-kb/upload")
async def upload_local_kb_document(
    file: UploadFile = File(...),
    document_id: Optional[str] = Form(None),
    doc_number: Optional[str] = Form(None),
    effective_date: Optional[str] = Form(None),
    effective_status: str = Form("active"),
    replaces_doc_id: Optional[str] = Form(None),
):
    try:
        raw_bytes = await file.read()
        res = await asyncio.to_thread(
            local_kb_service.ingest_upload,
            file.filename or "tai_lieu_mb.txt",
            raw_bytes,
            document_id=document_id,
            doc_number=doc_number,
            effective_date=effective_date,
            effective_status=effective_status,
            replaces_doc_id=replaces_doc_id,
        )
        return {"status": "success", **res}
    except ValueError as ve:
        raise HTTPException(400, str(ve))
    except Exception as e:
        logger.error(f"Local KB upload error: {e}", exc_info=True)
        raise HTTPException(500, f"Lỗi xử lý văn bản: {str(e)}")


@app.patch("/api/local-kb/status/{document_id}")
async def update_local_kb_status(document_id: str, req: LocalStatusUpdateRequest):
    try:
        updated = local_kb_service.update_status(
            document_id=document_id,
            effective_status=req.effective_status,
            effective_date=req.effective_date,
        )
        return {"status": "success", "document_id": updated.get("document_id"), "effective_status": updated.get("effective_status")}
    except KeyError as ke:
        raise HTTPException(404, str(ke))
    except Exception as e:
        raise HTTPException(400, str(e))


@app.delete("/api/local-kb/document/{document_id}")
async def delete_local_kb_document(document_id: str):
    deleted = local_kb_service.delete_document(document_id)
    if not deleted:
        raise HTTPException(404, f"Không tìm thấy văn bản '{document_id}'.")
    return {"status": "success", "deleted": document_id}


@app.post("/api/local-kb/faq")
async def add_local_kb_faq(req: LocalFaqAddRequest):
    if not req.question.strip() or not req.answer.strip():
        raise HTTPException(400, "Vui lòng nhập đầy đủ câu hỏi và câu trả lời.")
    item = local_kb_service.add_faq(req.question, req.answer)
    return {"status": "success", "faq_id": item["faq_id"], "item": item}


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
