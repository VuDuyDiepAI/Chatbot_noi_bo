# RAG_Core/agents/supervisor.py
"""
SupervisorRouter — Node điều phối định tuyến (Intent Classification + Query Contextualization)
cho Routing RAG Workflow của Ngân hàng TMCP Quân đội (MB Bank).
"""

from typing import Dict, Any, List
import json
import logging
import re

from models.llm_model import llm_model
from utils.text_utils import format_history

logger = logging.getLogger(__name__)


class SupervisorAgent:
    def __init__(self):
        self.name = "SUPERVISOR"
        self.valid_routes = ["FAQ", "CALCULATOR", "HELLO", "CHATTER", "REPORTER", "OTHER"]
        self.classification_prompt = """Bạn là bộ điều phối định tuyến (Router) của trợ lý AI nội bộ tại Ngân hàng TMCP Quân đội (MB Bank).

Nhiệm vụ:
1. Dựa vào lịch sử hội thoại và câu hỏi hiện tại, xác định ngữ cảnh (context) mà người dùng đang đề cập đến.
2. Làm rõ câu hỏi nếu là câu hỏi nối tiếp (thay thế đại từ, bổ sung thông tin từ context).
3. Phân loại câu hỏi và chọn đúng nhánh xử lý phù hợp.

Các nhánh xử lý:
- HELLO:
    - Chào hỏi thông thường (xin chào, hello, hi, chào buổi sáng...).
    - Cảm ơn hoặc khen ngợi trợ lý ("cảm ơn bạn", "tuyệt vời"...).
    - Hỏi thăm hoặc yêu cầu giới thiệu bản thân ("bạn là ai", "bạn có thể làm gì"...).
- CALCULATOR:
    - Yêu cầu TÍNH TOÁN số liệu tài chính cụ thể: tính tiền lãi vay, tính lịch trả nợ hàng tháng (dư nợ giảm dần / trả đều), tính lãi gửi tiết kiệm khi người dùng cung cấp hoặc hỏi công thức tính với số tiền / kỳ hạn / lãi suất cụ thể.
    - Ví dụ: "Vay mua nhà 500 triệu lãi suất 6.5%/năm trong 60 tháng mỗi tháng trả bao nhiêu?", "Tính lãi vay mua ô tô 400 triệu trong 5 năm", "Gửi tiết kiệm 200 triệu 12 tháng lãi 5.1%/năm được bao nhiêu tiền lãi?".
- FAQ:
    - Câu hỏi tra cứu nghiệp vụ, quy trình, quy định, chính sách tín dụng, điều kiện/hồ sơ/hạn mức/lãi suất/biểu phí quy định trong văn bản nội bộ của MB Bank.
    - Hướng dẫn sử dụng hệ thống/công cụ/phần mềm nghiệp vụ nội bộ (T24 CoreBanking, App MBBank, BIZ MBBank, MB Workplace...).
    - Quy định nhân sự, văn bản pháp lý, thông tư, quyết định liên quan đến hoạt động của Ngân hàng TMCP Quân đội.
- CHATTER: Người dùng có dấu hiệu không hài lòng, bức xúc, cần được lắng nghe/an ủi.
- REPORTER: Người dùng phản ánh lỗi kỹ thuật, mất kết nối, hoặc hỏi tình trạng hoạt động của hệ thống.
- OTHER: Yêu cầu hoàn toàn nằm ngoài phạm vi nghiệp vụ nội bộ MB Bank (thời tiết, giải trí, lập trình cá nhân...).

Đầu vào:
Câu hỏi hiện tại: "{question}"
Lịch sử hội thoại:
{history}

YÊU CẦU QUAN TRỌNG:
- Nếu là câu hỏi follow-up (có đại từ "nó", "phần này", "ý trên", "cái đó", "thành phần thứ X", "chi tiết", "tiếp tục"...):
    - Viết lại `contextualized_question` bằng TIẾNG VIỆT ĐẦY ĐỦ – RÕ NGHĨA – CÓ NGỮ CẢNH.
- Nếu không phải follow-up: `contextualized_question` = câu hỏi gốc, `context_summary` = "Câu hỏi độc lập".

Trả về ĐÚNG định dạng JSON (không thêm text nào khác):
{{
  "is_followup": true hoặc false,
  "contextualized_question": "Câu hỏi đã làm rõ hoặc câu hỏi gốc",
  "context_summary": "Tóm tắt ngắn gọn ngữ cảnh bằng tiếng Việt",
  "agent": "FAQ" hoặc "CALCULATOR" hoặc "HELLO" hoặc "CHATTER" hoặc "REPORTER" hoặc "OTHER"
}}"""

    def classify_request(
        self,
        question: str,
        history: List[Any] = None,
    ) -> Dict[str, Any]:
        try:
            logger.info("-" * 50)
            logger.info("🧭 ROUTER CLASSIFICATION")
            logger.info(f"📝 Question: '{question}'")
            logger.info(f"📚 History Length: {len(history) if history else 0} messages")

            history_text = format_history(history or [], max_messages=6, max_chars_per_msg=200)
            prompt = self.classification_prompt.format(
                question=question,
                history=history_text,
            )

            response = llm_model.invoke(prompt)
            classification = self._parse_classification_response(response)

            route = (classification.get("agent") or "FAQ").upper().strip()
            is_followup = bool(classification.get("is_followup", False))
            contextualized_question = (classification.get("contextualized_question") or "").strip() or question
            context_summary = (classification.get("context_summary") or "").strip()

            if route not in self.valid_routes:
                logger.warning(f"⚠️  Invalid route '{route}' -> default to FAQ")
                route = "FAQ"

            logger.info(
                f"🎯 ROUTE={route} | followup={is_followup} | context_q='{contextualized_question[:80]}'"
            )

            return {
                "agent": route,
                "contextualized_question": contextualized_question,
                "context_summary": context_summary,
                "is_followup": is_followup,
                "reasoning": classification.get("reasoning", ""),
            }

        except Exception as e:
            logger.error(f"❌ Error in router classification: {e}", exc_info=True)
            return {
                "agent": "FAQ",
                "contextualized_question": question,
                "context_summary": "",
                "is_followup": False,
                "reasoning": "Error - default to FAQ",
            }

    def _parse_classification_response(self, response: str) -> Dict[str, Any]:
        try:
            json_match = re.search(r"\{[\s\S]*?\}", response or "")
            if json_match:
                parsed = json.loads(json_match.group(0))
                parsed.setdefault("is_followup", False)
                parsed.setdefault("contextualized_question", "")
                parsed.setdefault("context_summary", "")
                parsed.setdefault("agent", "FAQ")
                return parsed
        except Exception as e:
            logger.error(f"Error parsing router JSON response: {e}")

        return {
            "agent": "FAQ",
            "is_followup": False,
            "contextualized_question": "",
            "context_summary": "",
            "reasoning": "Parse fallback",
        }
