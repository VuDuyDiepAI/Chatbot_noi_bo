# RAG_Core/services/local_kb_service.py
"""
Local Grounded Knowledge Base & Strict Internal Scope Guardrail for MB Bank
===========================================================================
Đảm bảo tính chuẩn mực của Chatbot Nội bộ Ngân hàng ngay cả khi chưa bật Docker/Milvus:
  1. Chặn cứng câu hỏi ngoài phạm vi nghiệp vụ ngân hàng / MB Bank (Out-of-Scope Guardrail).
  2. Quản lý kho văn bản nội bộ cục bộ (hỗ trợ tải file TXT/MD/CSV/DOCX/XLSX/PDF, chia chunk,
     theo dõi số hiệu & trạng thái hiệu lực active/amended/draft/expired, thêm FAQ).
  3. Tìm kiếm BM25 + Exact Legal-Code Boost có lọc văn bản hết hiệu lực:
     - Có văn bản khớp -> chỉ cung cấp đúng đoạn trích đó cho LLM tổng hợp kèm trích dẫn nguồn.
     - Không có văn bản khớp -> trả về phản hồi an toàn NOT_ENOUGH_INFO, tuyệt đối không tự bịa.
"""

from __future__ import annotations

from datetime import datetime
import io
import json
import logging
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional
import xml.etree.ElementTree as ET
import zipfile
import zlib

from config.settings import settings
from tools.hybrid_search import BM25Index
from utils.text_utils import extract_legal_codes, strip_accents, tokenize_vietnamese

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
KB_FILE = DATA_DIR / "local_kb.json"

# ─────────────────────────────────────────────────────────────────────────────
# SEED INTERNAL MB BANK DOCUMENTS (CLEARLY LABELED SAMPLE INTERNAL REGULATIONS)
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_SEED_DOCUMENTS: List[Dict[str, Any]] = [
    {
        "document_id": "qd_01_2025_mb_khcn",
        "filename": "Quy_dinh_cho_vay_mua_nha_KHCN_MB_2025.pdf",
        "doc_number": "01/2025/QĐ-MB",
        "effective_date": "2025-01-15",
        "effective_status": "active",
        "updated_at": "2025-01-15",
        "chunks": [
            {
                "chunk_id": "qd_01_2025_mb_khcn_c1",
                "section_path": "Điều 3 & Điều 4 — Điều kiện và Hạn mức vay mua nhà MB",
                "page_num": 2,
                "content": (
                    "Quy định sản phẩm Cho vay mua nhà ở đối với Khách hàng Cá nhân tại MB Bank (Số hiệu: 01/2025/QĐ-MB):\n"
                    "- Đối tượng & độ tuổi: Công dân Việt Nam có năng lực pháp luật dân sự, độ tuổi từ đủ 18 tuổi và không vượt quá 70 tuổi tại thời điểm kết thúc khoản vay; không phát sinh nợ xấu nhóm 2 trở lên trên CIC tại thời điểm thẩm định.\n"
                    "- Hạn mức tài trợ tối đa: Tối đa 80% giá trị hợp đồng mua bán hoặc giá trị định giá tài sản bảo đảm (lấy theo giá trị thấp hơn).\n"
                    "- Thời hạn cho vay tối đa: 240 tháng (20 năm). Lãi suất tham khảo ưu đãi: 6,50%/năm tính trên dư nợ giảm dần."
                ),
            },
            {
                "chunk_id": "qd_01_2025_mb_khcn_c2",
                "section_path": "Điều 6 — Hồ sơ vay vốn & Tài sản bảo đảm",
                "page_num": 4,
                "content": (
                    "Hồ sơ đề nghị vay vốn mua nhà tại MB Bank (Số hiệu: 01/2025/QĐ-MB) bắt buộc gồm 4 nhóm:\n"
                    "1. Hồ sơ nhân thân: CCCD gắn chip/Căn cước của khách hàng và người đồng trả nợ, giấy xác nhận tình trạng hôn nhân hoặc đăng ký kết hôn.\n"
                    "2. Hồ sơ mục đích sử dụng vốn: Hợp đồng mua bán/đặt cọc nhà ở, chứng từ thanh toán vốn tự có tối thiểu 20%, Giấy chứng nhận quyền sử dụng đất/quyền sở hữu nhà ở.\n"
                    "3. Hồ sơ nguồn thu nhập trả nợ: Hợp đồng lao động, sao kê lương qua tài khoản ngân hàng 06 tháng gần nhất hoặc chứng từ thu nhập từ hộ kinh doanh/cho thuê tài sản.\n"
                    "4. Hồ sơ tài sản bảo đảm: Chấp nhận thế chấp chính bất động sản hình thành từ vốn vay hoặc bất động sản độc lập thuộc sở hữu hợp pháp."
                ),
            },
        ],
    },
    {
        "document_id": "qd_18_2025_mb_sme",
        "filename": "Quy_trinh_tham_dinh_tin_dung_SME_MB_Biz_2025.pdf",
        "doc_number": "18/2025/QĐ-MB",
        "effective_date": "2025-02-01",
        "effective_status": "active",
        "updated_at": "2025-02-01",
        "chunks": [
            {
                "chunk_id": "qd_18_2025_mb_sme_c1",
                "section_path": "Chương II — Quy trình 5 bước thẩm định & giải ngân SME MB Biz",
                "page_num": 3,
                "content": (
                    "Quy trình cấp tín dụng Doanh nghiệp vừa và nhỏ — MB Biz (Số hiệu: 18/2025/QĐ-MB) gồm 05 bước kiểm soát:\n"
                    "- Bước 1 (Tiếp nhận & Sàng lọc KYC/CIC): RM kiểm tra hồ sơ pháp lý doanh nghiệp, tra cứu CIC doanh nghiệp & chủ doanh nghiệp/người bảo lãnh, chấm điểm xếp hạng tín dụng nội bộ.\n"
                    "- Bước 2 (Thẩm định tài chính & Phương án SXKD): Phân tích báo cáo tài chính 02 năm gần nhất, dòng tiền qua tài khoản, vòng quay vốn lưu động và tính khả thi của hợp đồng đầu ra.\n"
                    "- Bước 3 (Định giá Tài sản bảo đảm): Thực hiện định giá độc lập qua đơn vị quản lý TSBĐ của MB trước khi trình hạn mức.\n"
                    "- Bước 4 (Phê duyệt theo phân cấp thẩm quyền): Trình Chuyên gia Phê duyệt / Hội đồng Tín dụng theo ma trận phân quyền rủi ro.\n"
                    "- Bước 5 (Kiểm soát trước giải ngân & Giải ngân số): Bộ phận Hỗ trợ Tín dụng kiểm tra điều kiện tiên quyết, hoàn thiện công chứng/đăng ký giao dịch bảo đảm, hạch toán hạn mức trên Core T24 hoặc giải ngân trực tuyến qua BIZ MBBank (lãi suất tham khảo 6,80%/năm, kỳ hạn tối đa 120 tháng)."
                ),
            }
        ],
    },
    {
        "document_id": "hd_09_2025_biz_mb",
        "filename": "Huong_dan_phan_quyen_phe_duyet_BIZ_MBBank_2025.docx",
        "doc_number": "09/2025/HD-MB",
        "effective_date": "2025-03-01",
        "effective_status": "active",
        "updated_at": "2025-03-01",
        "chunks": [
            {
                "chunk_id": "hd_09_2025_biz_mb_c1",
                "section_path": "Mục 2 — Thiết lập vai trò & Ma trận phê duyệt trên BIZ MBBank",
                "page_num": 1,
                "content": (
                    "Hướng dẫn quản lý tài khoản và phân quyền giao dịch trên hệ thống Ngân hàng số BIZ MBBank (Số hiệu: 09/2025/HD-MB):\n"
                    "- Mô hình phân quyền chuẩn gồm 03 vai trò tách biệt: Người lập lệnh (Maker / Kế toán viên) -> Người kiểm soát (Checker / Kế toán trưởng) -> Người phê duyệt cuối (Approver / Chủ tài khoản hoặc Người đại diện theo ủy quyền).\n"
                    "- Cấu hình ma trận phê duyệt: Doanh nghiệp có thể thiết lập phê duyệt 01 cấp (Maker -> Approver) hoặc đa cấp theo ngưỡng số tiền giao dịch và loại nghiệp vụ (chuyển tiền trong/ngoài hệ thống, thanh toán lương lô, giải ngân online, bảo lãnh điện tử).\n"
                    "- Phương thức xác thực bắt buộc: Ký duyệt bằng Digital OTP trên ứng dụng BIZ MBBank hoặc Chữ ký số doanh nghiệp (USB Token / Remote Signing CA) theo đăng ký hợp đồng dịch vụ ngân hàng điện tử tại MB."
                ),
            }
        ],
    },
    {
        "document_id": "qd_22_2025_mb_oto",
        "filename": "Quy_dinh_cho_vay_mua_o_to_MB_2025.pdf",
        "doc_number": "22/2025/QĐ-MB",
        "effective_date": "2025-02-10",
        "effective_status": "active",
        "updated_at": "2025-02-10",
        "chunks": [
            {
                "chunk_id": "qd_22_2025_mb_oto_c1",
                "section_path": "Điều 2 — Chính sách cho vay mua ô tô MB Bank",
                "page_num": 1,
                "content": (
                    "Chính sách sản phẩm Cho vay mua ô tô tại MB Bank (Số hiệu: 22/2025/QĐ-MB):\n"
                    "- Tỷ lệ tài trợ tối đa: 80% giá trị xe ô tô mới (tối đa 70% đối với xe đã qua sử dụng đáp ứng quy định niên hạn của MB).\n"
                    "- Thời hạn vay tối đa: 96 tháng (08 năm); lãi suất tham khảo 6,90%/năm theo dư nợ giảm dần.\n"
                    "- Tài sản bảo đảm & Bảo hiểm: Chấp nhận thế chấp chính xe ô tô hình thành từ vốn vay (yêu cầu mua bảo hiểm vật chất xe chuyển quyền thụ hưởng cho MB Bank trong suốt thời gian vay) hoặc thế chấp bất động sản."
                ),
            }
        ],
    },
    {
        "document_id": "qd_04_2021_mb_cu",
        "filename": "Quy_dinh_vay_mua_nha_giai_doan_2021_Het_hieu_luc.pdf",
        "doc_number": "04/2021/QĐ-MB",
        "effective_date": "2021-06-01",
        "effective_status": "expired",
        "updated_at": "2025-01-15",
        "chunks": [
            {
                "chunk_id": "qd_04_2021_mb_cu_c1",
                "section_path": "Điều 3 — Hạn mức vay mua nhà giai đoạn 2021 (Đã hết hiệu lực)",
                "page_num": 2,
                "content": (
                    "Văn bản cũ 04/2021/QĐ-MB (ĐÃ HẾT HIỆU LỰC, được thay thế bởi 01/2025/QĐ-MB từ ngày 15/01/2025): "
                    "Hạn mức cho vay tối đa 70% giá trị tài sản bảo đảm, thời hạn tối đa 180 tháng."
                ),
            }
        ],
    },
]

DEFAULT_SEED_FAQS: List[Dict[str, Any]] = [
    {
        "faq_id": "faq_mb_hotline",
        "question": "Tổng đài hỗ trợ nội bộ và liên hệ đầu mối kỹ thuật MB Bank là số nào?",
        "answer": (
            "Cán bộ MB cần hỗ trợ tra cứu văn bản điều hành hoặc xử lý sự cố nghiệp vụ vui lòng liên hệ "
            "tổng đài hỗ trợ nội bộ **1900 545 426** hoặc gửi yêu cầu qua đầu mối Quản trị Tri thức Nội bộ MB."
        ),
        "created_at": "2025-01-15",
    }
]

# ─────────────────────────────────────────────────────────────────────────────
# OUT-OF-SCOPE GUARDRAIL PATTERNS (STRICT INTERNAL BANKING SCOPE)
# ─────────────────────────────────────────────────────────────────────────────
OUT_OF_SCOPE_KEYWORDS = (
    "nau an", "cong thuc mon", "cach nau", "pho bo", "bun cha", "lam banh",
    "thoi tiet", "du bao mua", "nhiet do hom nay",
    "bong da", "ngoai hang anh", "world cup", "ket qua tran", "ca cuoc",
    "xem boi", "tu vi", "cung hoang dao", "phong thuy tinh duyen",
    "viet tho", "ke chuyen cuoi", "sang tac nhac", "loi bai hat",
    "phim hay", "game ", "lien minh huyen thoai", "valorant",
    " giai phuong trinh", "tich phan", "dao ham", "code game",
    "viet code leetcode", "thuat toan sap xep", "viet web ban hang",
    "tong thong my", "thu do cua nuoc", "ai la nguoi phat minh",
)

BANKING_DOMAIN_TERMS = {
    "mb", "mbbank", "ngan hang", "quan doi", "vay", "tin dung", "lai suat",
    "tiet kiem", "khoan vay", "tra no", "du no", "giam dan", "emi", "tsbd",
    "tai san bao dam", "the chap", "tin chap", "sme", "khcn", "khdn", "biz",
    "t24", "core", "giai ngan", "tham dinh", "phe duyet", "phan quyen",
    "ho so", "han muc", "ky han", "dieu kien", "quy dinh", "quy trinh",
    "thong tu", "quyet dinh", "huong dan", "van ban", "hieu luc", "bieu phi",
    "bao lanh", "the tin dung", "chuyen khoan", "tai khoan", "cic", "kyc",
    "maker", "checker", "approver", "otp", "chu ky so", "mua nha", "mua o to",
    "sxkd", "von luu dong", "dao han", "tat toan", "phi phat",
}


def _slugify_doc_id(name: str) -> str:
    base = re.sub(r"\.[^.]+$", "", name or "tai_lieu_mb")
    ascii_s = strip_accents(base.lower())
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_s).strip("_")
    return slug[:64] or f"mb_doc_{int(time.time())}"


def _extract_docx_bytes(raw: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: List[str] = []
    for elem in root.iter():
        if elem.tag.endswith("}p"):
            texts = [t.text for t in elem.iter() if t.tag.endswith("}t") and t.text]
            line = "".join(texts).strip()
            if line:
                paragraphs.append(line)
    return "\n".join(paragraphs)


def _extract_xlsx_bytes(raw: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            s_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in s_root.iter():
                if si.tag.endswith("}si"):
                    shared.append("".join(t.text or "" for t in si.iter() if t.tag.endswith("}t")))
        lines: List[str] = []
        for sheet_name in sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")):
            w_root = ET.fromstring(zf.read(sheet_name))
            for row in w_root.iter():
                if row.tag.endswith("}row"):
                    vals = []
                    for c in row:
                        if not c.tag.endswith("}c"):
                            continue
                        c_type = c.attrib.get("t", "")
                        v_el = next((ch for ch in c if ch.tag.endswith("}v")), None)
                        if v_el is not None and v_el.text is not None:
                            if c_type == "s":
                                idx = int(v_el.text)
                                vals.append(shared[idx] if 0 <= idx < len(shared) else v_el.text)
                            else:
                                vals.append(v_el.text)
                    if vals:
                        lines.append(" | ".join(vals))
        return "\n".join(lines)


def _extract_pdf_bytes(raw: bytes) -> str:
    # 1. Prefer pdfplumber when installed
    try:
        import pdfplumber  # type: ignore

        pages = []
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            for idx, page in enumerate(pdf.pages, 1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    pages.append(f"[Trang {idx}]\n{txt}")
        if pages:
            return "\n\n".join(pages)
    except Exception:
        pass

    # 2. Try pypdf if installed
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(io.BytesIO(raw))
        pages = []
        for idx, page in enumerate(reader.pages, 1):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append(f"[Trang {idx}]\n{txt}")
        if pages:
            return "\n\n".join(pages)
    except Exception:
        pass

    # 3. Lightweight FlateDecode stream extractor fallback for basic text PDFs
    texts: List[str] = []
    for match in re.finditer(rb"stream[\r\n]+(.*?)[\r\n]+endstream", raw, flags=re.S):
        stream_data = match.group(1)
        for candidate in (stream_data,):
            try:
                decompressed = zlib.decompress(candidate)
            except Exception:
                decompressed = candidate
            for tj in re.findall(rb"\(([^()]{2,})\)\s*Tj", decompressed):
                try:
                    texts.append(tj.decode("utf-8", errors="ignore"))
                except Exception:
                    continue
    return " ".join(t for t in texts if t.strip())


def extract_text_from_upload(filename: str, raw: bytes) -> str:
    ext = Path(filename or "").suffix.lower()
    if ext in (".txt", ".md", ".csv", ".json"):
        for enc in ("utf-8-sig", "utf-8", "cp1258", "latin-1"):
            try:
                return raw.decode(enc)
            except Exception:
                continue
    if ext == ".docx":
        return _extract_docx_bytes(raw)
    if ext == ".xlsx":
        return _extract_xlsx_bytes(raw)
    if ext == ".pdf":
        return _extract_pdf_bytes(raw)
    raise ValueError(f"Định dạng '{ext}' cần bật dịch vụ OCR Docker (port 8022) để trích xuất.")


def _auto_detect_metadata(text: str) -> Dict[str, str]:
    meta: Dict[str, str] = {}
    m_num = re.search(
        r"\b(\d{1,5}\s*/\s*(?:\d{4}\s*/\s*)?[A-ZĐƯƠĂÂÊÔ]{1,6}(?:-[A-ZĐƯƠĂÂÊÔ0-9]{1,10})?)\b",
        text or "",
    )
    if m_num:
        meta["doc_number"] = re.sub(r"\s+", "", m_num.group(1))
    m_date = re.search(r"(\d{1,2})[/-](\d{1,2})[/-](20\d{2})", text or "")
    if m_date:
        d, m, y = int(m_date.group(1)), int(m_date.group(2)), int(m_date.group(3))
        if 1 <= m <= 12 and 1 <= d <= 31:
            meta["effective_date"] = f"{y:04d}-{m:02d}-{d:02d}"
    return meta


def _split_into_chunks(text: str, doc_id: str, max_chars: int = 900) -> List[Dict[str, Any]]:
    clean = re.sub(r"\r\n?", "\n", (text or "")).strip()
    if not clean:
        return []
    blocks = [b.strip() for b in re.split(r"\n{2,}", clean) if b.strip()]
    chunks: List[Dict[str, Any]] = []
    buf: List[str] = []
    cur_len = 0
    cur_section = "Nội dung văn bản"
    cur_page = 1

    for block in blocks:
        m_page = re.match(r"^\[Trang\s+(\d+)\]\s*(.*)$", block, flags=re.S)
        if m_page:
            cur_page = int(m_page.group(1))
            block = m_page.group(2).strip()
            if not block:
                continue
        first_line = block.splitlines()[0].strip()
        if re.match(r"^(Chương|Mục|Điều|Phần|\d+\.)\b", first_line, flags=re.I) and len(first_line) <= 100:
            cur_section = first_line

        if cur_len + len(block) > max_chars and buf:
            idx = len(chunks) + 1
            chunks.append(
                {
                    "chunk_id": f"{doc_id}_c{idx}",
                    "section_path": cur_section,
                    "page_num": cur_page,
                    "content": "\n\n".join(buf),
                }
            )
            buf = [buf[-1][-180:]] if len(buf[-1]) > 220 else []
            cur_len = sum(len(x) for x in buf)

        buf.append(block)
        cur_len += len(block)

    if buf:
        idx = len(chunks) + 1
        chunks.append(
            {
                "chunk_id": f"{doc_id}_c{idx}",
                "section_path": cur_section,
                "page_num": cur_page,
                "content": "\n\n".join(buf),
            }
        )
    return chunks


class LocalKnowledgeBaseService:
    """Thread-safe local JSON-backed knowledge store with BM25 + Lifecycle filtering."""

    def __init__(self, kb_path: Path = KB_FILE):
        self._path = kb_path
        self._lock = threading.RLock()
        self._documents: List[Dict[str, Any]] = []
        self._faqs: List[Dict[str, Any]] = []
        self._bm25_active = BM25Index()
        self._bm25_all = BM25Index()
        self._load_or_seed()

    def _load_or_seed(self) -> None:
        with self._lock:
            if self._path.is_file():
                try:
                    raw = json.loads(self._path.read_text(encoding="utf-8"))
                    self._documents = raw.get("documents") or []
                    self._faqs = raw.get("faqs") or []
                    self._rebuild_indices()
                    return
                except Exception as e:
                    logger.warning(f"Could not read local KB {self._path}: {e}; reseeding.")

            self._documents = json.loads(json.dumps(DEFAULT_SEED_DOCUMENTS))
            self._faqs = json.loads(json.dumps(DEFAULT_SEED_FAQS))
            self._save()
            self._rebuild_indices()

    def _save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"documents": self._documents, "faqs": self._faqs}
            self._path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            logger.warning(f"Could not persist local KB to {self._path}: {e}")

    def _flatten_chunks(self, include_expired: bool) -> List[Dict[str, Any]]:
        flat: List[Dict[str, Any]] = []
        for doc in self._documents:
            eff = (doc.get("effective_status") or "active").lower()
            if not include_expired and eff == "expired":
                continue
            for ch in doc.get("chunks", []):
                flat.append(
                    {
                        "chunk_id": ch.get("chunk_id"),
                        "document_id": doc.get("document_id"),
                        "filename": doc.get("filename"),
                        "doc_number": doc.get("doc_number", ""),
                        "effective_date": doc.get("effective_date", ""),
                        "effective_status": eff,
                        "section_path": ch.get("section_path", ""),
                        "page_num": ch.get("page_num", 1),
                        "content": ch.get("content", ""),
                    }
                )
        return flat

    def _rebuild_indices(self) -> None:
        self._bm25_active.build(self._flatten_chunks(include_expired=False), include_expired=False)
        self._bm25_all.build(self._flatten_chunks(include_expired=True), include_expired=True)

    # ── CRUD OPERATIONS FOR UI TAB "KHO VĂN BẢN" ──────────────────────────
    def list_documents(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = []
            for d in self._documents:
                items.append(
                    {
                        "document_id": d.get("document_id", ""),
                        "filename": d.get("filename", ""),
                        "doc_number": d.get("doc_number", ""),
                        "effective_date": d.get("effective_date", ""),
                        "effective_status": d.get("effective_status", "active"),
                        "chunk_count": len(d.get("chunks") or []),
                        "updated_at": d.get("updated_at", ""),
                    }
                )
            return items

    def list_faqs(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._faqs)

    def ingest_upload(
        self,
        filename: str,
        raw_bytes: bytes,
        document_id: Optional[str] = None,
        doc_number: Optional[str] = None,
        effective_date: Optional[str] = None,
        effective_status: str = "active",
        replaces_doc_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        text = extract_text_from_upload(filename, raw_bytes)
        if not text or len(text.strip()) < 15:
            raise ValueError("Không trích xuất được nội dung văn bản (file rỗng hoặc PDF scan cần OCR Docker).")

        doc_id = (document_id or "").strip() or _slugify_doc_id(filename)
        detected = _auto_detect_metadata(text[:2500])
        final_num = (doc_number or "").strip() or detected.get("doc_number", "")
        final_date = (effective_date or "").strip() or detected.get("effective_date", datetime.now().strftime("%Y-%m-%d"))
        final_status = (effective_status or "active").strip().lower()
        chunks = _split_into_chunks(text, doc_id)

        with self._lock:
            if replaces_doc_id:
                rep = replaces_doc_id.strip()
                for old in self._documents:
                    if old.get("document_id") == rep or (old.get("doc_number") and old.get("doc_number") == rep):
                        old["effective_status"] = "expired"
                        old["updated_at"] = datetime.now().strftime("%Y-%m-%d")

            self._documents = [d for d in self._documents if d.get("document_id") != doc_id]
            record = {
                "document_id": doc_id,
                "filename": filename,
                "doc_number": final_num,
                "effective_date": final_date,
                "effective_status": final_status,
                "updated_at": datetime.now().strftime("%Y-%m-%d"),
                "chunks": chunks,
            }
            self._documents.insert(0, record)
            self._save()
            self._rebuild_indices()

        return {
            "document_info": {
                "document_id": doc_id,
                "filename": filename,
                "doc_number": final_num,
                "effective_date": final_date,
                "effective_status": final_status,
            },
            "processing_stats": {
                "total_chunks": len(chunks),
                "stored_in_milvus": len(chunks),
            },
        }

    def update_status(
        self,
        document_id: str,
        effective_status: str,
        effective_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        target = (document_id or "").strip()
        with self._lock:
            for doc in self._documents:
                if doc.get("document_id") == target or (doc.get("doc_number") and doc.get("doc_number") == target):
                    doc["effective_status"] = effective_status.strip().lower()
                    if effective_date:
                        doc["effective_date"] = effective_date.strip()
                    doc["updated_at"] = datetime.now().strftime("%Y-%m-%d")
                    self._save()
                    self._rebuild_indices()
                    return doc
        raise KeyError(f"Không tìm thấy văn bản có mã '{target}'.")

    def delete_document(self, document_id: str) -> bool:
        target = (document_id or "").strip()
        with self._lock:
            before = len(self._documents)
            self._documents = [d for d in self._documents if d.get("document_id") != target]
            if len(self._documents) < before:
                self._save()
                self._rebuild_indices()
                return True
        return False

    def add_faq(self, question: str, answer: str) -> Dict[str, Any]:
        faq_id = f"faq_{int(time.time() * 1000)}"
        item = {
            "faq_id": faq_id,
            "question": question.strip(),
            "answer": answer.strip(),
            "created_at": datetime.now().strftime("%Y-%m-%d"),
        }
        with self._lock:
            self._faqs.insert(0, item)
            self._save()
        return item

    # ── STRICT INTERNAL ROUTING & GROUNDED RETRIEVAL ──────────────────────
    def is_out_of_scope(self, question: str, history: Optional[List[Any]] = None) -> bool:
        q_norm = " " + strip_accents((question or "").lower()).strip() + " "
        tokens = set(tokenize_vietnamese(question or ""))

        # Explicit non-banking topics
        if any(pat in q_norm for pat in OUT_OF_SCOPE_KEYWORDS):
            # Unless explicitly asking in banking context (rare)
            if not (tokens & {"ngan", "mb", "mbbank", "vay", "tin", "tai", "khoan"}):
                return True

        # Check if query contains any banking/document/corporate signal or legal code
        if extract_legal_codes(question or ""):
            return False
        for term in BANKING_DOMAIN_TERMS:
            if term in q_norm:
                return False

        # Short conversational follow-ups ("còn hồ sơ thì sao?", "chi tiết bước 2?") stay in scope if history exists
        followup_cues = ("con ", "the con", "chi tiet", "buoc ", "muc ", "y tren", "phan nay", "cai do", "neu vay", "vay thi")
        if history and len(history) >= 2 and (len(tokens) <= 8 or any(c in q_norm for c in followup_cues)):
            return False

        return True

    def search_grounded(
        self,
        question: str,
        history: Optional[List[Any]] = None,
        include_expired: bool = False,
        top_k: int = 4,
    ) -> Dict[str, Any]:
        """
        Search FAQ + active internal document chunks using BM25 + exact legal code boost.
        Also incorporates recent user question context on short follow-ups.
        """
        search_query = question or ""
        if history and len(tokenize_vietnamese(search_query)) <= 7:
            prev_users = []
            for m in reversed(history[-6:]):
                role = m.get("role") if isinstance(m, dict) else getattr(m, "role", "")
                content = m.get("content") if isinstance(m, dict) else getattr(m, "content", "")
                if role == "user" and content and content.strip() != search_query.strip():
                    prev_users.append(content.strip())
                    if len(prev_users) >= 1:
                        break
            if prev_users:
                search_query = f"{prev_users[0]} {search_query}"

        with self._lock:
            # 1. Check FAQ matches
            q_tokens = set(tokenize_vietnamese(search_query))
            matched_faqs = []
            for faq in self._faqs:
                f_tokens = set(tokenize_vietnamese(faq.get("question", "")))
                if not f_tokens:
                    continue
                overlap = len(q_tokens & f_tokens) / max(1, min(len(q_tokens), len(f_tokens)))
                if overlap >= 0.55:
                    matched_faqs.append((overlap, faq))
            matched_faqs.sort(key=lambda x: x[0], reverse=True)

            # 2. Search BM25 chunks (respecting FILTER_EXPIRED_DOCS unless include_expired=True)
            allow_expired = include_expired or (not settings.FILTER_EXPIRED_DOCS)
            idx = self._bm25_all if allow_expired else self._bm25_active
            hits = idx.search(search_query, top_k=top_k)

            # Exact legal-code boost (e.g. "01/2025/QĐ-MB")
            codes = extract_legal_codes(search_query)
            if codes:
                all_pool = self._flatten_chunks(include_expired=allow_expired)
                seen_ids = {h.get("chunk_id") for h in hits}
                for ch in all_pool:
                    hay = f"{ch.get('doc_number','')} {ch.get('content','')}".lower()
                    if any(c in hay or strip_accents(c) in strip_accents(hay) for c in codes):
                        if ch.get("chunk_id") not in seen_ids:
                            ch_copy = dict(ch)
                            ch_copy["bm25_score"] = 12.0
                            hits.insert(0, ch_copy)
                        else:
                            for h in hits:
                                if h.get("chunk_id") == ch.get("chunk_id"):
                                    h["bm25_score"] = float(h.get("bm25_score", 0.0)) + 10.0
                hits.sort(key=lambda x: float(x.get("bm25_score", 0.0)), reverse=True)
                hits = hits[:top_k]

            # Filter weak accidental boilerplate matches: if query has specific subject terms
            # beyond generic banking phrasing, require at least 40% of those specific terms to match!
            generic_boilerplate = {
                "quy", "dinh", "trinh", "chinh", "sach", "huong", "dan", "thong", "tu",
                "quyet", "cho", "vay", "tai", "mb", "mbbank", "bank", "ngan", "hang", "quan",
                "doi", "theo", "hien", "hanh", "gom", "nhung", "gi", "nao", "bao",
                "nhieu", "nhu", "the", "la", "co", "khong", "va", "cua", "voi", "khach",
                "ca", "nhan", "doanh", "nghiep", "san", "pham", "noi", "bo", "so",
                "hieu", "dieu", "kien", "han", "muc", "ho", "cap", "mua", "xin", "hoi",
            }
            specific_terms = {
                t for t in q_tokens if len(t) >= 2 and strip_accents(t) not in generic_boilerplate
            }

            top_score = float(hits[0].get("bm25_score", 0.0)) if hits else 0.0
            strong_hits = []
            for h in hits:
                sc = float(h.get("bm25_score", 0.0))
                if sc < 1.6 or (top_score > 0 and sc < top_score * 0.55):
                    continue
                if specific_terms and not codes:
                    doc_tokens = set(
                        tokenize_vietnamese(
                            f"{h.get('doc_number','')} {h.get('filename','')} {h.get('section_path','')} {h.get('content','')}"
                        )
                    )
                    if len(specific_terms & doc_tokens) / len(specific_terms) < 0.5:
                        continue
                strong_hits.append(h)

            return {
                "expanded_query": search_query,
                "faqs": [f for _, f in matched_faqs[:2]],
                "chunks": strong_hits,
            }


local_kb_service = LocalKnowledgeBaseService()
