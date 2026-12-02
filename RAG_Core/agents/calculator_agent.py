# RAG_Core/agents/calculator_agent.py
"""
CalculatorHandler — Node xử lý tính toán lãi suất / lịch trả nợ / tiết kiệm cho Ngân hàng MB.
LLM chỉ dùng trích xuất tham số JSON khi regex chưa bắt đủ;
toàn bộ tính toán chạy bằng Python Decimal trong tools/banking_calculator.py.
"""

import asyncio
import json
import logging
import re
from typing import Any, AsyncIterator, Dict, Optional

from models.llm_model import llm_model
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

logger = logging.getLogger(__name__)


class CalculatorHandler:
    def __init__(self):
        self.name = "CALCULATOR"
        self.extract_prompt = """Trích xuất tham số tài chính từ câu hỏi tiếng Việt sau sang JSON.
Câu hỏi: "{question}"

Trả về ĐÚNG 1 JSON object (không thêm giải thích):
{{
  "calc_type": "declining_balance" hoặc "annuity" hoặc "simple_interest" hoặc "savings",
  "principal": số tiền VNĐ dạng số nguyên (ví dụ 500 triệu -> 500000000) hoặc null nếu thiếu,
  "annual_rate_pct": lãi suất phần trăm/năm dạng số thực (ví dụ 6.5) hoặc null nếu thiếu,
  "term_months": số tháng dạng số nguyên (ví dụ 5 năm -> 60) hoặc null nếu thiếu,
  "days": số ngày dạng số nguyên hoặc null,
  "program_name": tên sản phẩm MB Bank nếu được nhắc tới (vd "vay mua nhà", "vay mua ô tô", "vay SME") hoặc ""
}}"""

    def _extract_params(self, question: str) -> Dict[str, Any]:
        params = extract_financial_params_regex(question)
        has_duration = bool(params.get("term_months") or params.get("days"))
        if params.get("principal") and params.get("annual_rate_pct") is not None and has_duration:
            logger.info(f"Calculator parsed directly via regex: {params}")
            return params

        try:
            raw = llm_model.invoke(self.extract_prompt.format(question=question))
            match = re.search(r"\{[\s\S]*?\}", raw or "")
            if match:
                parsed = json.loads(match.group(0))
                for k in ("calc_type", "principal", "annual_rate_pct", "term_months", "days"):
                    if parsed.get(k) is not None and params.get(k) is None:
                        params[k] = parsed[k]
                if parsed.get("calc_type"):
                    params["calc_type"] = parsed["calc_type"]
                if not params.get("program") and parsed.get("program_name"):
                    prog = lookup_mb_product(parsed["program_name"])
                    if prog:
                        params["program"] = prog
                        if params.get("annual_rate_pct") is None:
                            params["annual_rate_pct"] = prog["annual_rate_pct"]
        except Exception as e:
            logger.warning(f"Calculator LLM extraction fallback failed: {e}")

        return params

    def _compute_answer(self, question: str) -> Dict[str, Any]:
        params = self._extract_params(question)
        principal = params.get("principal")
        annual_rate = params.get("annual_rate_pct")
        term_months = params.get("term_months")
        days = params.get("days")
        calc_type = params.get("calc_type", "declining_balance")
        program_info: Optional[Dict[str, Any]] = params.get("program")

        missing = []
        if not principal:
            missing.append("**số tiền vay/gửi** (ví dụ: 500 triệu đồng)")
        if annual_rate is None:
            missing.append("**lãi suất (%/năm)** hoặc **tên sản phẩm MB Bank** (ví dụ: vay mua nhà 6,5%/năm)")
        if not term_months and not days:
            missing.append("**kỳ hạn** (ví dụ: 60 tháng hoặc 5 năm)")

        if missing:
            rates_preview = "\n".join(
                f"- **{info['name']}**: {info['annual_rate_pct']:.2f}%/năm"
                for info in MB_PRODUCT_RATES.values()
            )
            answer = (
                "Để tính toán chính xác bằng công cụ tài chính, bạn vui lòng bổ sung thêm:\n"
                + "\n".join(f"- {item}" for item in missing)
                + "\n\n**Biểu lãi suất tham khảo một số sản phẩm Ngân hàng MB:**\n"
                + rates_preview
                + "\n\n*Ví dụ: \"Vay mua nhà 500 triệu trong 60 tháng theo dư nợ giảm dần mỗi tháng trả bao nhiêu?\"*"
            )
            return {
                "status": "NEED_MORE_INFO",
                "answer": answer,
                "references": [{"document_id": "mb_financial_calculator", "type": "TOOL"}],
                "next_agent": "end",
            }

        try:
            if calc_type == "savings":
                result = calculate_savings_interest(
                    principal=float(principal),
                    annual_rate_pct=float(annual_rate),
                    term_months=int(term_months or 12),
                )
            elif calc_type == "annuity":
                result = calculate_annuity_loan(
                    principal=float(principal),
                    annual_rate_pct=float(annual_rate),
                    term_months=int(term_months),
                )
            elif calc_type == "simple_interest" or (days and not term_months):
                result = calculate_simple_interest(
                    principal=float(principal),
                    annual_rate_pct=float(annual_rate),
                    term_months=int(term_months) if term_months else None,
                    days=int(days) if days else None,
                )
            else:
                result = calculate_declining_balance_loan(
                    principal=float(principal),
                    annual_rate_pct=float(annual_rate),
                    term_months=int(term_months),
                )

            answer = format_calculation_markdown(result, program_info=program_info)
            return {
                "status": "SUCCESS",
                "answer": answer,
                "calculation": result,
                "references": [
                    {
                        "document_id": "mb_financial_calculator",
                        "type": "TOOL",
                        "description": f"Công cụ tính toán tài chính MB ({result.get('method_label', '')})",
                    }
                ],
                "next_agent": "end",
            }
        except Exception as e:
            logger.error(f"Calculator computation error: {e}")
            return {
                "status": "ERROR",
                "answer": f"Không thể tính toán với dữ liệu đầu vào ({e}). Vui lòng kiểm tra lại số tiền, lãi suất và kỳ hạn.",
                "references": [],
                "next_agent": "end",
            }

    def process(self, question: str, **kwargs) -> Dict[str, Any]:
        return self._compute_answer(question)

    async def process_streaming(self, question: str, **kwargs) -> AsyncIterator[str]:
        res = self._compute_answer(question)
        text = res.get("answer", "")
        for line in text.splitlines(keepends=True):
            yield line
            await asyncio.sleep(0.005)
