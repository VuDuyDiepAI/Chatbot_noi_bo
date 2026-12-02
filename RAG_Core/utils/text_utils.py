# RAG_Core/utils/text_utils.py
"""
Tiện ích xử lý chuỗi dùng chung cho các node trong RAG Workflow:
  - Chuẩn hóa & format lịch sử hội thoại (hỗ trợ dict, Pydantic model, str)
  - Tokenize tiếng Việt giữ nguyên mã hiệu văn bản (vd: 01/2024/tt-nhnn)
  - Trích xuất mã hiệu văn bản / điều khoản để tăng trọng số khớp chính xác (Hybrid Search)
  - Phát hiện câu hỏi yêu cầu tra cứu văn bản cũ / hết hiệu lực
"""

import re
import unicodedata
from typing import Any, List


_TOKEN_RE = re.compile(
    r"[a-z0-9àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]+(?:[/\-][a-z0-9àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]+)*",
    re.IGNORECASE,
)

# Nhận diện mã hiệu văn bản pháp quy / ngân hàng: 01/2024/TT-NHNN, 78/2002/NĐ-CP, 1234/QĐ-NHCS, Điều 5, Khoản 2
_LEGAL_CODE_PATTERNS = [
    re.compile(r"\b\d{1,5}/\d{4}/[a-zđà-ỹ0-9\-]+\b", re.IGNORECASE),
    re.compile(r"\b\d{1,5}/(?:qđ|qd|tt|nđ|nd|cv|hd|tb|nq|ct|vbhn)[a-zđà-ỹ0-9\-]*\b", re.IGNORECASE),
    re.compile(r"\b(?:điều|dieu|khoản|khoan|mục|muc|phụ\s+lục|phu\s+luc)\s+\d+[a-z]?\b", re.IGNORECASE),
    re.compile(r"\b(?:vanbanden|vbd|hd)\d{4,}\b", re.IGNORECASE),
    re.compile(r"\b\d{6,}\b"),
]

_EXPIRED_INTENT_RE = re.compile(
    r"\b(hết\s+hiệu\s+lực|het\s+hieu\s+luc|văn\s+bản\s+cũ|van\s+ban\s+cu|"
    r"quy\s+định\s+cũ|quy\s+dinh\s+cu|đã\s+bị\s+thay\s+thế|da\s+bi\s+thay\s+the|"
    r"lịch\s+sử\s+sửa\s+đổi|trước\s+đây\s+quy\s+định)\b",
    re.IGNORECASE,
)

_VIETNAMESE_STOPWORDS = {
    "là", "của", "và", "có", "được", "trong", "với", "cho", "từ", "về",
    "một", "các", "những", "này", "đó", "khi", "để", "như", "sẽ", "đã",
    "thì", "mà", "ở", "tại", "bởi", "theo", "hay", "hoặc", "nhưng", "nếu",
    "bao", "nhiêu", "nào", "gì", "sao", "không", "tôi", "bạn", "xin", "hỏi",
}


def strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt để hỗ trợ khớp mã hiệu không dấu."""
    if not text:
        return ""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def tokenize_vietnamese(text: str, remove_stopwords: bool = True) -> List[str]:
    """
    Tokenize tiếng Việt giữ nguyên các mã hiệu có dấu '/' hoặc '-' (vd: 01/2024/tt-nhnn).
    Đồng thời tách thêm phần con khi gặp mã ghép để tăng khả năng khớp từng phần.
    """
    if not text:
        return []
    raw_tokens = _TOKEN_RE.findall(text.lower())
    tokens: List[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in _VIETNAMESE_STOPWORDS:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        tokens.append(tok)
        if "/" in tok or "-" in tok:
            for sub in re.split(r"[/\-]+", tok):
                if sub and (len(sub) > 1 or sub.isdigit()):
                    if not (remove_stopwords and sub in _VIETNAMESE_STOPWORDS):
                        tokens.append(sub)
    return tokens


def extract_legal_codes(text: str) -> List[str]:
    """Trích xuất danh sách mã hiệu văn bản / điều khoản xuất hiện trong câu hỏi."""
    if not text:
        return []
    found: List[str] = []
    seen = set()
    for pat in _LEGAL_CODE_PATTERNS:
        for m in pat.finditer(text):
            code = re.sub(r"\s+", " ", m.group(0).strip().lower())
            if code and code not in seen:
                seen.add(code)
                found.append(code)
    return found


def query_requests_expired_docs(query: str) -> bool:
    """True nếu người dùng chủ động hỏi về văn bản cũ / hết hiệu lực."""
    return bool(_EXPIRED_INTENT_RE.search(query or ""))


def format_history(
    history: List[Any],
    max_messages: int = 6,
    max_chars_per_msg: int = 250,
    user_label: str = "Người dùng",
    assistant_label: str = "Trợ lý",
) -> str:
    """
    Chuyển đổi lịch sử hội thoại sang văn bản an toàn cho mọi định dạng:
    List[dict], List[ChatMessage], hoặc List[str].
    """
    if not history:
        return "Không có lịch sử"

    recent = history[-max_messages:] if len(history) > max_messages else history
    lines: List[str] = []
    for msg in recent:
        if isinstance(msg, str):
            text = msg.strip()
            if text:
                lines.append(text[:max_chars_per_msg])
        elif isinstance(msg, dict):
            role = user_label if msg.get("role") == "user" else assistant_label
            content = str(msg.get("content", "") or "").strip()
            if content:
                lines.append(f"{role}: {content[:max_chars_per_msg]}")
        else:
            role_raw = getattr(msg, "role", "")
            content = str(getattr(msg, "content", "") or "").strip()
            role = user_label if role_raw == "user" else assistant_label
            if content:
                lines.append(f"{role}: {content[:max_chars_per_msg]}")

    return "\n".join(lines) if lines else "Không có lịch sử"
