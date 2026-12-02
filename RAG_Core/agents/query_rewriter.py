# RAG_Core/agents/query_rewriter.py
"""
QueryRewriter — Bước tự sửa truy vấn cho Corrective RAG (tối đa MAX_REWRITE_ATTEMPTS vòng).
Khi Grader chấm không có chunk nào đạt ngưỡng liên quan, viết lại câu truy vấn
bằng từ đồng nghĩa và thuật ngữ nghiệp vụ chính thức của Ngân hàng MB rồi tìm lại.
"""

import logging
from typing import Dict, Any

from models.llm_model import llm_model

logger = logging.getLogger(__name__)


class QueryRewriter:
    def __init__(self):
        self.name = "QUERY_REWRITER"
        self.prompt_template = """Bạn là chuyên gia tối ưu truy vấn tìm kiếm tài liệu nội bộ tại Ngân hàng TMCP Quân đội (MB Bank).

Câu hỏi ban đầu của người dùng: "{original_question}"
Truy vấn tìm kiếm trước đó (chưa tìm được tài liệu phù hợp): "{previous_query}"

Nhiệm vụ:
- Viết lại thành MỘT câu truy vấn tìm kiếm tiếng Việt rõ ràng hơn, súc tích hơn để tìm trong kho văn bản quy định / hướng dẫn nghiệp vụ MB Bank.
- Mở rộng các từ viết tắt phổ biến (ví dụ: MB -> Ngân hàng TMCP Quân đội, KHCN -> khách hàng cá nhân, KHDN -> khách hàng doanh nghiệp, SME -> doanh nghiệp vừa và nhỏ, TSBD -> tài sản bảo đảm, SXKD -> sản xuất kinh doanh, GDV -> giao dịch viên, QHKH -> quan hệ khách hàng).
- Giữ nguyên mọi số hiệu văn bản, số điều/khoản, tên màn hình/hệ thống nếu có.
- Bổ sung từ khóa nghiệp vụ tương đương nhưng KHÔNG bịa thêm sự kiện không có trong câu hỏi.
- CHỈ trả về duy nhất câu truy vấn đã viết lại, không giải thích, không thêm dấu ngoặc kép.

Truy vấn mới:"""

    def rewrite(self, original_question: str, previous_query: str) -> Dict[str, Any]:
        try:
            prompt = self.prompt_template.format(
                original_question=original_question,
                previous_query=previous_query,
            )
            rewritten = (llm_model.invoke(prompt) or "").strip()
            # Loại bỏ tiền tố thừa hoặc ngoặc kép nếu LLM thêm vào
            for prefix in ("Truy vấn mới:", "Câu hỏi mới:", "Query:"):
                if rewritten.lower().startswith(prefix.lower()):
                    rewritten = rewritten[len(prefix):].strip()
            rewritten = rewritten.strip('"\' \n')

            if not rewritten or len(rewritten) < 4 or rewritten.startswith("Lỗi xử lý:"):
                logger.warning("⚠️ QueryRewriter returned invalid query, keeping previous query")
                return {"rewritten_query": previous_query, "changed": False}

            changed = rewritten.lower() != (previous_query or "").strip().lower()
            logger.info(f"✏️ QueryRewriter: '{previous_query[:60]}' -> '{rewritten[:80]}'")
            return {"rewritten_query": rewritten, "changed": changed}

        except Exception as e:
            logger.error(f"❌ QueryRewriter error: {e}")
            return {"rewritten_query": previous_query, "changed": False}
