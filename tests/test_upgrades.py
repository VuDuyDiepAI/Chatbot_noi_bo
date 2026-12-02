"""
Automated verification tests for the MB Bank RAG Chatbot upgrades and bug fixes.
Runs fully offline without requiring Milvus, Ollama, or GPU models.
"""

import asyncio
import importlib.util
import py_compile
import sys
import types
from pathlib import Path
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parent.parent
RAG_CORE_DIR = ROOT_DIR / "RAG_Core"
EMBED_DIR = ROOT_DIR / "Embedding_vectorDB"

if str(RAG_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_CORE_DIR))


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_all_python_files_compile():
    py_files = [
        p for p in ROOT_DIR.rglob("*.py")
        if ".venv" not in p.parts and "__pycache__" not in p.parts
    ]
    assert len(py_files) > 15
    for path in py_files:
        py_compile.compile(str(path), doraise=True)


def test_vietnamese_tokenizer_and_legal_codes():
    from utils.text_utils import extract_legal_codes, query_requests_expired_docs, tokenize_vietnamese

    q = "Theo Thông tư 01/2024/TT-NHNN Điều 5 Khoản 2 quy định gì về giải ngân?"
    tokens = tokenize_vietnamese(q)
    assert "01/2024/tt-nhnn" in tokens
    assert "2024" in tokens

    codes = extract_legal_codes(q)
    assert "01/2024/tt-nhnn" in codes
    assert "điều 5" in codes
    assert "khoản 2" in codes

    assert query_requests_expired_docs("Văn bản cũ đã hết hiệu lực trước đây quy định thế nào?") is True
    assert query_requests_expired_docs("Điều kiện vay vốn mua nhà MB Bank hiện hành?") is False


def test_hybrid_search_boosts_exact_legal_document_code():
    from tools.hybrid_search import BM25Index, fuse_hybrid_results

    corpus = [
        {
            "chunk_id": "c1",
            "document_id": "doc_generic",
            "doc_number": "99/2021/QĐ-MB",
            "content": "Hướng dẫn chung về quy trình giải ngân tín dụng tại MB Bank.",
            "content_with_ctx": "Hướng dẫn chung về quy trình giải ngân tín dụng tại MB Bank.",
            "page_num": 1,
            "similarity_score": 0.85,
        },
        {
            "chunk_id": "c2",
            "document_id": "thong_tu_01_2024",
            "doc_number": "01/2024/TT-NHNN",
            "content": "Điều 5 quy định chi tiết tỷ lệ dự phòng rủi ro theo Thông tư 01/2024/TT-NHNN.",
            "content_with_ctx": "Điều 5 quy định chi tiết tỷ lệ dự phòng rủi ro theo Thông tư 01/2024/TT-NHNN.",
            "page_num": 3,
            "similarity_score": 0.40,
        },
    ]

    bm25 = BM25Index()
    bm25.build(corpus)
    query = "Thông tư 01/2024/TT-NHNN Điều 5 quy định gì?"

    bm25_hits = bm25.search(query, top_k=5)
    assert bm25_hits
    assert bm25_hits[0]["chunk_id"] == "c2"

    fused = fuse_hybrid_results([corpus[0], corpus[1]], bm25_hits, query=query, top_k=5)
    assert fused[0]["chunk_id"] == "c2"
    assert fused[0]["exact_code_matches"] >= 2
    assert fused[0]["retrieval_source"] == "hybrid"


def test_extract_document_lifecycle_metadata():
    doc_proc = _load_module_from_path("test_doc_proc", EMBED_DIR / "document_processor.py")

    sample_md = """
    NGÂN HÀNG TMCP QUÂN ĐỘI (MB)
    Số: 128/QĐ-MB
    Hà Nội, ngày 15 tháng 03 năm 2025

    QUYẾT ĐỊNH
    Về biểu lãi suất cho vay mua nhà ưu đãi.
    Quyết định này có hiệu lực thi hành kể từ ngày 01 tháng 04 năm 2025.
    """
    meta = doc_proc.extract_document_metadata(sample_md, "128_QD_MB.pdf")
    assert meta["doc_number"] == "128/QĐ-MB"
    assert meta["issued_date"] == "2025-03-15"
    assert meta["effective_date"] == "2025-04-01"
    assert meta["effective_status"] == "active"

    rec = doc_proc.ChunkRecord(
        document_id="doc_128",
        chunk_index=0,
        content="Test content",
        content_with_ctx="Test content",
        doc_number=meta["doc_number"],
        issued_date=meta["issued_date"],
        effective_date=meta["effective_date"],
        effective_status="amended",
        replaces_doc_id="doc_old",
    )
    d = rec.to_milvus_dict()
    assert d["doc_number"] == "128/QĐ-MB"
    assert d["effective_status"] == "amended"
    assert d["replaces_doc_id"] == "doc_old"


def test_declining_balance_and_annuity_calculations():
    from tools.banking_calculator import (
        calculate_annuity_loan,
        calculate_declining_balance_loan,
        calculate_savings_interest,
        calculate_simple_interest,
        extract_financial_params_regex,
        format_calculation_markdown,
    )

    declining = calculate_declining_balance_loan(120_000_000, 6.0, 12)
    assert declining["monthly_principal"] == 10_000_000
    assert declining["first_month_payment"] == 10_600_000
    assert declining["last_month_payment"] == 10_050_000
    assert declining["total_interest"] == 3_900_000
    assert declining["schedule"][-1]["remaining_balance"] == 0

    annuity = calculate_annuity_loan(120_000_000, 6.0, 12)
    assert annuity["schedule"][-1]["remaining_balance"] == 0
    assert annuity["total_interest"] > declining["total_interest"]

    simple = calculate_simple_interest(100_000_000, 6.5, term_months=12)
    assert simple["total_interest"] == 6_500_000

    savings = calculate_savings_interest(50_000_000, 5.1, term_months=12)
    assert savings["total_interest"] == 2_550_000
    assert savings["final_amount"] == 52_550_000

    params = extract_financial_params_regex("Vay mua nhà 500 triệu trong 5 năm mỗi tháng trả bao nhiêu?")
    assert params["principal"] == 500_000_000
    assert params["term_months"] == 60
    assert params["annual_rate_pct"] == 6.5
    assert params["program"]["program_key"] == "vay_mua_nha"

    md = format_calculation_markdown(declining, program_info=params["program"])
    assert "Kết quả tính toán" in md
    assert "3.900.000 VNĐ" in md


def test_format_history_handles_dicts_objects_and_strings():
    from utils.text_utils import format_history

    fake_msg = SimpleNamespace(role="user", content="Xin chào")
    formatted = format_history([fake_msg, {"role": "assistant", "content": "Chào bạn"}, "Chuỗi thuần"])
    assert "Người dùng: Xin chào" in formatted
    assert "Trợ lý: Chào bạn" in formatted
    assert "Chuỗi thuần" in formatted


def test_selective_pdf_page_grouping():
    paddle_mod = _load_module_from_path("test_paddle_mod", EMBED_DIR / "paddle_ocr_processor.py")
    group = paddle_mod.HybridPDFProcessor._group_contiguous_pages
    assert group([]) == []
    assert group([0, 1, 2, 5, 8, 9]) == [(1, 3), (6, 6), (9, 10)]


def test_settings_url_replacement_matches_minio_port():
    from config.settings import Settings

    s = Settings(
        MINIO_INTERNAL_URL="http://localhost:19100",
        NGROK_PUBLIC_URL="https://docs.mbbank.internal/",
        ENABLE_URL_REPLACEMENT=True,
    )
    assert (
        s.get_public_url("http://localhost:19100/public-documents/a.pdf")
        == "https://docs.mbbank.internal/public-documents/a.pdf"
    )
    assert s.BANK_FULL_NAME == "Ngân hàng TMCP Quân đội (MB Bank)"
    assert s.SUPPORT_PHONE == "1900 545 426"


def test_docker_compose_ports_and_healthchecks_aligned():
    compose_text = (ROOT_DIR / "docker-compose.yml").read_text(encoding="utf-8")
    assert "('127.0.0.1',8022)" in compose_text
    assert '"18501:8522"' in compose_text
    assert '"18000:8022"' in compose_text
    assert "124.158.6.101" not in compose_text
    assert "mb-rag-ai:latest" in compose_text


def test_corrective_rag_and_calculator_workflow_with_mocks(monkeypatch):
    recorded_edges = {"conditional": {}, "edges": [], "nodes": set()}
    if importlib.util.find_spec("langgraph") is None:
        fake_lg = types.ModuleType("langgraph")
        fake_lg_graph = types.ModuleType("langgraph.graph")

        class _FakeStateGraph:
            def __init__(self, state_cls):
                self.state_cls = state_cls

            def add_node(self, name, fn):
                recorded_edges["nodes"].add(name)

            def set_entry_point(self, name):
                recorded_edges["entry"] = name

            def add_edge(self, src, dst):
                recorded_edges["edges"].append((src, dst))

            def add_conditional_edges(self, src, fn, mapping):
                recorded_edges["conditional"][src] = dict(mapping)

            def compile(self):
                return SimpleNamespace(invoke=lambda s: s)

        fake_lg_graph.StateGraph = _FakeStateGraph
        monkeypatch.setitem(sys.modules, "langgraph", fake_lg)
        monkeypatch.setitem(sys.modules, "langgraph.graph", fake_lg_graph)

    fake_llm = types.ModuleType("models.llm_model")

    class _DummyLLM:
        def invoke(self, prompt: str, **kwargs) -> str:
            return "Ngân hàng TMCP Quân đội điều kiện cho vay mua nhà"

        async def astream(self, prompt: str, **kwargs):
            yield "Khách hàng cá nhân tại MB Bank được vay mua nhà lên đến 20 năm."

    fake_llm.llm_model = _DummyLLM()
    monkeypatch.setitem(sys.modules, "models.llm_model", fake_llm)

    fake_url_svc = types.ModuleType("services.document_url_service")
    fake_url_svc.document_url_service = SimpleNamespace(
        collection=None,
        enrich_references_with_urls=lambda refs: refs,
    )
    monkeypatch.setitem(sys.modules, "services.document_url_service", fake_url_svc)

    fake_vs = types.ModuleType("tools.vector_search")
    fake_vs.search_documents = SimpleNamespace(invoke=lambda args: [])
    fake_vs.search_faq = SimpleNamespace(invoke=lambda args: [])
    fake_vs.rerank_faq = SimpleNamespace(invoke=lambda args: [])
    fake_vs.rerank_documents = SimpleNamespace(invoke=lambda args: [])
    fake_vs.check_database_connection = SimpleNamespace(invoke=lambda args: {"connected": True})
    monkeypatch.setitem(sys.modules, "tools.vector_search", fake_vs)

    for mod in list(sys.modules):
        if mod.startswith(("agents.", "workflow.")):
            sys.modules.pop(mod, None)

    from workflow.rag_workflow import RAGWorkflow

    wf = RAGWorkflow()

    if recorded_edges["conditional"]:
        assert "NOT_ENOUGH_INFO" in recorded_edges["conditional"]["decision_router"]
        assert "CALCULATOR" in recorded_edges["conditional"]["decision_router"]
        assert "QUERY_REWRITER" in recorded_edges["conditional"]["grader"]
        assert ("retriever", "grader") in recorded_edges["edges"]

    wf.supervisor.classify_request = lambda q, h: {
        "agent": "FAQ",
        "contextualized_question": q,
        "context_summary": "",
        "is_followup": False,
    }

    calls = {"retrieve": 0, "grade": 0, "rewrite": 0}

    def fake_retrieve(question, contextualized_question="", is_followup=False, **kw):
        calls["retrieve"] += 1
        if calls["retrieve"] == 1:
            return {"status": "SUCCESS", "documents": [{"document_id": "weak", "content": "..."}]}
        return {
            "status": "SUCCESS",
            "documents": [{"document_id": "mb_home_loan", "content": "Quy định vay mua nhà MB", "doc_number": "128/QĐ-MB"}],
        }

    def fake_grade(question, documents, contextualized_question="", is_followup=False, **kw):
        calls["grade"] += 1
        if calls["grade"] == 1:
            return {"status": "INSUFFICIENT", "qualified_documents": [], "references": [], "next_agent": "NOT_ENOUGH_INFO"}
        return {
            "status": "SUFFICIENT",
            "qualified_documents": documents,
            "references": [{"document_id": "mb_home_loan", "type": "DOCUMENT", "doc_number": "128/QĐ-MB"}],
            "next_agent": "GENERATOR",
        }

    def fake_rewrite(original_question, previous_query):
        calls["rewrite"] += 1
        return {"rewritten_query": "Ngân hàng TMCP Quân đội điều kiện vay mua nhà", "changed": True}

    wf.retriever_agent.process = fake_retrieve
    wf.grader_agent.process = fake_grade
    wf.query_rewriter.rewrite = fake_rewrite

    async def _run_rag():
        res = await wf.run_with_streaming("điều kiện vay nhà MB?", history=[])
        chunks = [c async for c in res["answer_stream"]]
        return res, "".join(chunks)

    res, answer_text = asyncio.run(_run_rag())
    assert calls["retrieve"] == 2
    assert calls["grade"] == 2
    assert calls["rewrite"] == 1
    assert res["references"][0]["document_id"] == "mb_home_loan"
    assert "MB Bank" in answer_text

    wf.supervisor.classify_request = lambda q, h: {
        "agent": "CALCULATOR",
        "contextualized_question": q,
        "context_summary": "",
        "is_followup": False,
    }

    async def _run_calc():
        res_c = await wf.run_with_streaming(
            "Vay mua nhà 120 triệu trong 12 tháng theo dư nợ giảm dần mỗi tháng trả bao nhiêu?",
            history=[],
        )
        chunks_c = [c async for c in res_c["answer_stream"]]
        return res_c, "".join(chunks_c)

    res_calc, calc_text = asyncio.run(_run_calc())
    assert res_calc["references"][0]["type"] == "TOOL"
    assert "10.000.000 VNĐ" in calc_text
    assert "10.650.000 VNĐ" in calc_text  # 10M gốc + 650k lãi (6.5%/năm)

    chatter_prompt = wf.chatter_agent._format_prompt(
        question="Sao chậm thế?",
        history=[SimpleNamespace(role="user", content="Xin chào")],
        support_phone="1900 545 426",
    )
    assert "Người dùng: Xin chào" in chatter_prompt


def test_web_ui_and_calculator_fastapi_endpoints():
    from fastapi.testclient import TestClient
    from api.main import app

    client = TestClient(app)

    r_ui = client.get("/ui")
    assert r_ui.status_code == 200
    assert "mb_logo.png" in r_ui.text
    assert "MB Bank" in r_ui.text

    r_logo = client.get("/ui/static/assets/mb_logo.png")
    assert r_logo.status_code == 200

    r_rates = client.get("/api/rates")
    assert r_rates.status_code == 200
    assert "vay_mua_nha" in r_rates.json()["programs"]

    r_calc = client.post(
        "/api/calculate",
        json={
            "calc_type": "declining_balance",
            "principal": 120_000_000,
            "annual_rate_pct": 6.5,
            "term_months": 12,
        },
    )
    assert r_calc.status_code == 200
    res = r_calc.json()["result"]
    assert res["first_month_payment"] == 10_650_000
    assert len(res["schedule"]) == 12
    assert res["schedule"][-1]["remaining_balance"] == 0

    r_chat = client.post(
        "/chat",
        json={
            "question": "Vay mua nhà 120 triệu trong 12 tháng theo dư nợ giảm dần mỗi tháng trả bao nhiêu?",
            "stream": False,
        },
    )
    assert r_chat.status_code == 200
    chat_body = r_chat.json()
    assert chat_body["status"] == "SUCCESS"
    assert "10.650.000 VNĐ" in chat_body["answer"]
    assert chat_body["references"][0]["type"] == "TOOL"
