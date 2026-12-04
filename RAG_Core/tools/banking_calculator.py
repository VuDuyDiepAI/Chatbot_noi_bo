# RAG_Core/tools/banking_calculator.py
"""
Công cụ tính toán tài chính & tra cứu biểu lãi suất tham khảo Ngân hàng MB (MB Bank)
=====================================================================================
Mọi phép tính lãi vay, lịch trả nợ, lãi tiền gửi đều thực hiện bằng số học chính xác
(Decimal / làm tròn VND), không để LLM tự nhẩm toán gây sai số nghiệp vụ.
"""

from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional
import re

from utils.text_utils import strip_accents


def _round_vnd(value: Decimal) -> int:
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def format_vnd(amount: int | float | Decimal) -> str:
    return f"{int(round(float(amount))):,}".replace(",", ".") + " VNĐ"


# ============================================================================
# BIỂU LÃI SUẤT THAM KHẢO CÁC SẢN PHẨM TÍN DỤNG & TIỀN GỬI NGÂN HÀNG MB
# Lưu ý: Mức lãi suất mang tính tham khảo; đối chiếu biểu lãi suất điều hành
# hiện hành của Ngân hàng TMCP Quân đội (MB) tại thời điểm giải ngân/mở sổ.
# ============================================================================

MB_PRODUCT_RATES: Dict[str, Dict[str, Any]] = {
    "vay_mua_nha": {
        "name": "Cho vay mua nhà / Bất động sản (MB Home Loan)",
        "category": "Cho vay cá nhân",
        "calc_type": "declining_balance",
        "annual_rate_pct": 6.50,
        "monthly_rate_pct": 0.5417,
        "max_term_months": 240,
        "keywords": ["mua nha", "bat dong san", "home loan", "nha o", "can ho"],
        "note": "Ưu đãi cố định kỳ đầu tham khảo 6,50%/năm, thời hạn tối đa đến 20 năm.",
    },
    "vay_sxkd_sme": {
        "name": "Cho vay Sản xuất Kinh doanh (MB Biz / SME)",
        "category": "Khách hàng doanh nghiệp",
        "calc_type": "declining_balance",
        "annual_rate_pct": 6.80,
        "monthly_rate_pct": 0.5667,
        "max_term_months": 120,
        "keywords": ["sxkd", "san xuat kinh doanh", "sme", "doanh nghiep", "mb biz", "von luu dong"],
        "note": "Tài trợ bổ sung vốn lưu động / đầu tư trung dài hạn cho khách hàng SME & hộ kinh doanh.",
    },
    "vay_mua_o_to": {
        "name": "Cho vay mua ô tô (MB Auto Loan)",
        "category": "Cho vay cá nhân",
        "calc_type": "declining_balance",
        "annual_rate_pct": 6.90,
        "monthly_rate_pct": 0.5750,
        "max_term_months": 96,
        "keywords": ["o to", "xe hoi", "auto loan", "mua xe"],
        "note": "Tài trợ tối đa 80% giá trị xe, thời hạn linh hoạt đến 8 năm (96 tháng).",
    },
    "vay_tieu_dung_tsbd": {
        "name": "Cho vay Tiêu dùng có tài sản bảo đảm",
        "category": "Cho vay cá nhân",
        "calc_type": "declining_balance",
        "annual_rate_pct": 7.90,
        "monthly_rate_pct": 0.6583,
        "max_term_months": 120,
        "keywords": ["tieu dung", "the chap", "tai san bao dam", "tsbd"],
        "note": "Phục vụ nhu cầu tiêu dùng gia đình, sửa chữa nhà ở với lãi suất ưu đãi theo dư nợ giảm dần.",
    },
    "vay_tin_chap": {
        "name": "Cho vay Tín chấp theo lương / CBNV",
        "category": "Cho vay cá nhân",
        "calc_type": "annuity",
        "annual_rate_pct": 9.50,
        "monthly_rate_pct": 0.7917,
        "max_term_months": 60,
        "keywords": ["tin chap", "theo luong", "cbnv", "khong tai san"],
        "note": "Không cần tài sản bảo đảm, giải ngân nhanh trên App MBBank, kỳ hạn tối đa 60 tháng.",
    },
    "tiet_kiem_6t": {
        "name": "Tiền gửi Tiết kiệm số App MBBank (Kỳ hạn 6 tháng)",
        "category": "Tiền gửi tiết kiệm",
        "calc_type": "savings",
        "annual_rate_pct": 4.40,
        "monthly_rate_pct": 0.3667,
        "max_term_months": 6,
        "keywords": ["tiet kiem 6 thang", "gui 6 thang"],
        "note": "Mở sổ trực tuyến 24/7 trên App MBBank, hưởng biên độ ưu đãi so với tại quầy.",
    },
    "tiet_kiem_12t": {
        "name": "Tiền gửi Tiết kiệm số App MBBank (Kỳ hạn 12 tháng)",
        "category": "Tiền gửi tiết kiệm",
        "calc_type": "savings",
        "annual_rate_pct": 5.10,
        "monthly_rate_pct": 0.4250,
        "max_term_months": 12,
        "keywords": ["tiet kiem", "gui tien", "tiet kiem so", "app mbbank", "gui 12 thang"],
        "note": "Lĩnh lãi cuối kỳ hoặc định kỳ linh hoạt, áp dụng cho tiền gửi trực tuyến App MBBank.",
    },
}


def lookup_mb_product(text: str) -> Optional[Dict[str, Any]]:
    """Tra cứu sản phẩm tín dụng / tiền gửi Ngân hàng MB dựa trên từ khóa trong câu hỏi."""
    if not text:
        return None
    norm = strip_accents(text.lower())
    for key, info in MB_PRODUCT_RATES.items():
        if key in norm:
            return {"program_key": key, **info}
        for kw in info["keywords"]:
            if strip_accents(kw.lower()) in norm:
                return {"program_key": key, **info}
    return None


# ============================================================================
# HÀM TÍNH TOÁN TÀI CHÍNH CHÍNH XÁC (DETERMINISTIC PYTHON DECIMAL)
# ============================================================================

def calculate_declining_balance_loan(
    principal: float,
    annual_rate_pct: float,
    term_months: int,
) -> Dict[str, Any]:
    """
    Tính lịch trả nợ theo phương thức DƯ NỢ GIẢM DẦN:
      - Gốc trả đều hàng tháng = principal / term_months (tháng cuối bù làm tròn)
      - Lãi hàng tháng = dư_nợ_đầu_kỳ * (annual_rate_pct / 100 / 12)
    """
    if principal <= 0 or annual_rate_pct < 0 or term_months <= 0:
        raise ValueError("Số tiền vay, lãi suất và kỳ hạn phải hợp lệ (> 0).")

    p = Decimal(str(principal))
    monthly_rate = Decimal(str(annual_rate_pct)) / Decimal("100") / Decimal("12")
    base_principal_per_month = Decimal(_round_vnd(p / Decimal(term_months)))

    remaining = p
    schedule: List[Dict[str, int]] = []
    total_interest = 0
    total_paid = 0

    for month in range(1, term_months + 1):
        interest = _round_vnd(remaining * monthly_rate)
        if month == term_months:
            principal_pay = _round_vnd(remaining)
        else:
            principal_pay = int(base_principal_per_month)
        payment = principal_pay + interest
        remaining = max(Decimal("0"), remaining - Decimal(principal_pay))

        total_interest += interest
        total_paid += payment
        schedule.append({
            "month": month,
            "principal_pay": principal_pay,
            "interest_pay": interest,
            "total_pay": payment,
            "remaining_balance": _round_vnd(remaining),
        })

    return {
        "method": "declining_balance",
        "method_label": "Trả gốc đều, lãi tính trên dư nợ giảm dần",
        "principal": _round_vnd(p),
        "annual_rate_pct": float(annual_rate_pct),
        "monthly_rate_pct": round(float(annual_rate_pct) / 12.0, 4),
        "term_months": int(term_months),
        "first_month_payment": schedule[0]["total_pay"],
        "last_month_payment": schedule[-1]["total_pay"],
        "monthly_principal": schedule[0]["principal_pay"],
        "total_interest": total_interest,
        "total_payment": total_paid,
        "schedule": schedule,
    }


def calculate_annuity_loan(
    principal: float,
    annual_rate_pct: float,
    term_months: int,
) -> Dict[str, Any]:
    """Tính lịch trả nợ theo phương thức NIÊN KIM CỐ ĐỊNH (trả đều gốc + lãi hàng tháng / EMI)."""
    if principal <= 0 or annual_rate_pct < 0 or term_months <= 0:
        raise ValueError("Số tiền vay, lãi suất và kỳ hạn phải hợp lệ (> 0).")

    p = Decimal(str(principal))
    r = Decimal(str(annual_rate_pct)) / Decimal("100") / Decimal("12")

    if r == 0:
        emi_val = _round_vnd(p / Decimal(term_months))
    else:
        factor = (Decimal("1") + r) ** term_months
        emi_val = _round_vnd(p * (r * factor) / (factor - Decimal("1")))

    remaining = p
    schedule: List[Dict[str, int]] = []
    total_interest = 0
    total_paid = 0

    for month in range(1, term_months + 1):
        interest = _round_vnd(remaining * r)
        if month == term_months:
            principal_pay = _round_vnd(remaining)
            payment = principal_pay + interest
        else:
            payment = emi_val
            principal_pay = max(0, payment - interest)
        remaining = max(Decimal("0"), remaining - Decimal(principal_pay))

        total_interest += interest
        total_paid += payment
        schedule.append({
            "month": month,
            "principal_pay": principal_pay,
            "interest_pay": interest,
            "total_pay": payment,
            "remaining_balance": _round_vnd(remaining),
        })

    return {
        "method": "annuity",
        "method_label": "Trả góp cố định hàng tháng (niên kim / EMI)",
        "principal": _round_vnd(p),
        "annual_rate_pct": float(annual_rate_pct),
        "monthly_rate_pct": round(float(annual_rate_pct) / 12.0, 4),
        "term_months": int(term_months),
        "monthly_payment": emi_val,
        "first_month_payment": schedule[0]["total_pay"],
        "last_month_payment": schedule[-1]["total_pay"],
        "total_interest": total_interest,
        "total_payment": total_paid,
        "schedule": schedule,
    }


def calculate_simple_interest(
    principal: float,
    annual_rate_pct: float,
    term_months: Optional[int] = None,
    days: Optional[int] = None,
) -> Dict[str, Any]:
    """Tính lãi đơn (trả gốc cuối kỳ, trả lãi định kỳ hoặc theo số ngày thực tế / 365)."""
    if principal <= 0 or annual_rate_pct < 0:
        raise ValueError("Số tiền và lãi suất phải hợp lệ.")
    if not term_months and not days:
        raise ValueError("Cần cung cấp số tháng hoặc số ngày.")

    p = Decimal(str(principal))
    rate = Decimal(str(annual_rate_pct)) / Decimal("100")

    if days is not None and days > 0:
        interest = _round_vnd(p * rate * Decimal(days) / Decimal("365"))
        period_desc = f"{days} ngày (cơ sở 365 ngày/năm)"
        monthly_interest = _round_vnd(p * rate / Decimal("12"))
    else:
        interest = _round_vnd(p * rate * Decimal(term_months) / Decimal("12"))
        period_desc = f"{term_months} tháng"
        monthly_interest = _round_vnd(p * rate / Decimal("12"))

    principal_int = _round_vnd(p)
    return {
        "method": "simple_interest",
        "method_label": "Tính lãi đơn (gốc giữ nguyên trong kỳ)",
        "principal": principal_int,
        "annual_rate_pct": float(annual_rate_pct),
        "monthly_interest": monthly_interest,
        "period_description": period_desc,
        "total_interest": interest,
        "total_payment": principal_int + interest,
    }


def calculate_savings_interest(
    principal: float,
    annual_rate_pct: float,
    term_months: int,
    compound_monthly: bool = False,
) -> Dict[str, Any]:
    """Tính tiền lãi gửi tiết kiệm (lãi đơn cuối kỳ hoặc lãi nhập gốc hàng tháng)."""
    if principal <= 0 or annual_rate_pct < 0 or term_months <= 0:
        raise ValueError("Số tiền gửi, lãi suất và kỳ hạn phải hợp lệ (> 0).")

    p = Decimal(str(principal))
    rate = Decimal(str(annual_rate_pct)) / Decimal("100")

    if compound_monthly:
        monthly_r = rate / Decimal("12")
        final_amount = _round_vnd(p * ((Decimal("1") + monthly_r) ** term_months))
        interest = final_amount - _round_vnd(p)
        label = "Tiết kiệm lãi nhập gốc hàng tháng"
    else:
        interest = _round_vnd(p * rate * Decimal(term_months) / Decimal("12"))
        final_amount = _round_vnd(p) + interest
        label = "Tiết kiệm lĩnh lãi cuối kỳ (lãi đơn)"

    return {
        "method": "savings",
        "method_label": label,
        "principal": _round_vnd(p),
        "annual_rate_pct": float(annual_rate_pct),
        "term_months": int(term_months),
        "total_interest": interest,
        "final_amount": final_amount,
    }


# ============================================================================
# REGEX PARSER TIẾNG VIỆT
# ============================================================================

def extract_financial_params_regex(text: str) -> Dict[str, Any]:
    """Trích xuất nhanh tham số tài chính từ câu hỏi tiếng Việt."""
    params: Dict[str, Any] = {}
    t_lower = (text or "").lower()
    t_ascii = strip_accents(t_lower)

    if any(k in t_ascii for k in ("tiet kiem", "gui tien", "gui ngan hang", "so tiet kiem")):
        params["calc_type"] = "savings"
    elif any(k in t_ascii for k in ("tra deu", "nien kim", "emi", "co dinh hang thang")):
        params["calc_type"] = "annuity"
    elif any(k in t_ascii for k in ("lai don", "goc cuoi ky", "ngay")):
        params["calc_type"] = "simple_interest"
    else:
        params["calc_type"] = "declining_balance"

    amt_match = re.search(
        r"(\d+(?:[.,]\d+)?)\s*(tỷ|ty|triệu|trieu|tr|nghìn|nghin|ngàn|ngan|k)\b",
        t_lower,
    )
    if amt_match:
        num_str = amt_match.group(1).replace(",", ".")
        unit = strip_accents(amt_match.group(2))
        val = float(num_str)
        if unit == "ty":
            params["principal"] = val * 1_000_000_000
        elif unit in ("trieu", "tr"):
            params["principal"] = val * 1_000_000
        elif unit in ("nghin", "ngan", "k"):
            params["principal"] = val * 1_000
    else:
        raw_vnd = re.search(r"\b(\d{1,3}(?:[.,]\d{3}){2,})\s*(?:vnđ|vnd|đồng|dong|đ)?\b", t_lower)
        if raw_vnd:
            digits = re.sub(r"[.,]", "", raw_vnd.group(1))
            params["principal"] = float(digits)

    rate_month = re.search(r"(\d+(?:[.,]\d+)?)\s*%\s*/?\s*(?:tháng|thang)", t_lower)
    rate_year = re.search(r"(\d+(?:[.,]\d+)?)\s*%\s*(?:/?\s*(?:năm|nam))?", t_lower)
    if rate_month:
        params["annual_rate_pct"] = round(float(rate_month.group(1).replace(",", ".")) * 12.0, 4)
    elif rate_year:
        params["annual_rate_pct"] = float(rate_year.group(1).replace(",", "."))

    year_m = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:năm|nam)\b", t_lower)
    month_m = re.search(r"(\d+)\s*(?:tháng|thang)\b", t_lower)
    day_m = re.search(r"(\d+)\s*(?:ngày|ngay)\b", t_lower)
    if month_m:
        params["term_months"] = int(month_m.group(1))
    elif year_m:
        prefix = t_lower[max(0, year_m.start() - 3):year_m.start()]
        if "%" not in prefix and "/" not in prefix:
            params["term_months"] = int(round(float(year_m.group(1).replace(",", ".")) * 12))
    if day_m:
        params["days"] = int(day_m.group(1))

    prog = lookup_mb_product(text)
    if prog:
        params["program"] = prog
        if "annual_rate_pct" not in params:
            params["annual_rate_pct"] = prog["annual_rate_pct"]

    return params


def format_calculation_markdown(
    result: Dict[str, Any], program_info: Optional[Dict[str, Any]] = None
) -> str:
    """Định dạng kết quả tính toán thành bảng Markdown sắc nét cho cán bộ MB Bank."""
    method = result.get("method")
    lines: List[str] = [f"### Kết quả tính toán — {result.get('method_label', '')}"]

    if program_info:
        lines.append(
            f"- **Sản phẩm áp dụng (tham khảo)**: {program_info['name']} "
            f"({program_info['annual_rate_pct']:.2f}%/năm)"
        )

    lines.append(f"- **Số tiền gốc**: **{format_vnd(result['principal'])}**")
    lines.append(f"- **Lãi suất**: **{result['annual_rate_pct']}%/năm**")

    if method in ("declining_balance", "annuity"):
        lines.append(f"- **Kỳ hạn**: **{result['term_months']} tháng**")
        lines.append("")
        lines.append("| Chỉ tiêu | Giá trị |")
        lines.append("| :--- | ---: |")
        if method == "declining_balance":
            lines.append(f"| Gốc trả mỗi tháng | {format_vnd(result['monthly_principal'])} |")
            lines.append(f"| Kỳ đầu tiên (cao nhất) | **{format_vnd(result['first_month_payment'])}** |")
            lines.append(f"| Kỳ cuối cùng (thấp nhất) | {format_vnd(result['last_month_payment'])} |")
        else:
            lines.append(f"| Số tiền trả cố định hàng tháng | **{format_vnd(result['monthly_payment'])}** |")
        lines.append(f"| Tổng tiền lãi dự kiến | **{format_vnd(result['total_interest'])}** |")
        lines.append(f"| Tổng gốc + lãi phải trả | **{format_vnd(result['total_payment'])}** |")

        schedule = result.get("schedule") or []
        if schedule:
            preview_rows = schedule[:3]
            if len(schedule) > 4:
                preview_rows = schedule[:3] + [None, schedule[-1]]
            elif len(schedule) == 4:
                preview_rows = schedule

            lines.append("")
            lines.append("**Lịch trả nợ tóm tắt:**")
            lines.append("| Kỳ | Tiền gốc | Tiền lãi | Tổng phải trả | Dư nợ còn lại |")
            lines.append("| :---: | ---: | ---: | ---: | ---: |")
            for row in preview_rows:
                if row is None:
                    lines.append("| ... | ... | ... | ... | ... |")
                else:
                    lines.append(
                        f"| Tháng {row['month']} | {format_vnd(row['principal_pay'])} | "
                        f"{format_vnd(row['interest_pay'])} | **{format_vnd(row['total_pay'])}** | "
                        f"{format_vnd(row['remaining_balance'])} |"
                    )

    elif method == "simple_interest":
        lines.append(f"- **Thời gian tính lãi**: **{result['period_description']}**")
        lines.append(f"- **Tiền lãi bình quân 1 tháng**: {format_vnd(result['monthly_interest'])}")
        lines.append(f"- **Tổng tiền lãi**: **{format_vnd(result['total_interest'])}**")
        lines.append(f"- **Tổng gốc + lãi**: **{format_vnd(result['total_payment'])}**")

    elif method == "savings":
        lines.append(f"- **Kỳ hạn gửi**: **{result['term_months']} tháng**")
        lines.append(f"- **Tiền lãi dự kiến**: **{format_vnd(result['total_interest'])}**")
        lines.append(f"- **Tổng nhận được khi đáo hạn**: **{format_vnd(result['final_amount'])}**")

    lines.append("")
    lines.append(
        "> *Lưu ý: Kết quả được tính chính xác bằng công cụ tài chính tự động để tham khảo. "
        "Vui lòng đối chiếu biểu lãi suất và quyết định điều hành hiện hành của Ngân hàng TMCP Quân đội (MB) khi trình duyệt.*"
    )
    return "\n".join(lines)


def _read_three_digits(n: int, full_zero: bool) -> str:
    digits = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
    tram = n // 100
    chuc = (n % 100) // 10
    donvi = n % 10
    parts = []

    if tram > 0 or full_zero:
        parts.append(f"{digits[tram]} trăm")

    if chuc > 1:
        parts.append(f"{digits[chuc]} mươi")
        if donvi == 1:
            parts.append("mốt")
        elif donvi == 4:
            parts.append("tư")
        elif donvi == 5:
            parts.append("lăm")
        elif donvi > 0:
            parts.append(digits[donvi])
    elif chuc == 1:
        parts.append("mười")
        if donvi == 5:
            parts.append("lăm")
        elif donvi > 0:
            parts.append(digits[donvi])
    elif chuc == 0 and donvi > 0:
        if tram > 0 or full_zero:
            parts.append("lẻ")
        parts.append(digits[donvi])

    return " ".join(parts)


def vnd_to_vietnamese_words(amount: int) -> str:
    """Đọc số tiền VNĐ sang chữ tiếng Việt chuẩn ngân hàng (VD: 500000000 -> 'Năm trăm triệu đồng')."""
    n = int(round(abs(amount)))
    if n == 0:
        return "Không đồng"

    units = ["", "nghìn", "triệu", "tỷ", "nghìn tỷ", "triệu tỷ"]
    groups = []
    temp = n
    while temp > 0:
        groups.append(temp % 1000)
        temp //= 1000

    words = []
    top_idx = len(groups) - 1
    for idx in range(top_idx, -1, -1):
        g = groups[idx]
        if g == 0:
            continue
        segment = _read_three_digits(g, full_zero=(idx < top_idx))
        unit_lbl = units[idx] if idx < len(units) else ""
        words.append(f"{segment} {unit_lbl}".strip())

    sentence = " ".join(words).strip()
    return (sentence[0].upper() + sentence[1:] + " đồng") if sentence else "Không đồng"
