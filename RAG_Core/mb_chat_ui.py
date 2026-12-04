# RAG_Core/mb_chat_ui.py
"""
MB Bank AI Workplace — Trợ lý Nghiệp vụ Nội bộ Ngân hàng TMCP Quân đội (MB)
===========================================================================
Thiết kế tối giản, sang trọng theo chuẩn FinTech hiện đại:
  - Logo chính thức Ngân hàng TMCP Quân đội (MB)
  - Không dùng emoji màu mè, không hiển thị thông số kỹ thuật/debug ở giao diện người dùng
  - 4 không gian làm việc gọn gàng:
      1. Trợ lý AI (Tra cứu quy định, sản phẩm, tính lãi vay qua chat SSE streaming)
      2. Tính lãi & Khoản vay (Công cụ Python Decimal chính xác tức thì, xuất Excel CSV)
      3. Kho văn bản (Nạp văn bản nội bộ, kiểm soát hiệu lực, thêm FAQ)
      4. Biểu lãi suất MB (Danh mục lãi suất tham khảo & tính thử 1 chạm)

Chạy: streamlit run mb_chat_ui.py
"""

import base64
from datetime import datetime
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, Generator, List

import requests
import streamlit as st

from tools.banking_calculator import (
    MB_PRODUCT_RATES,
    calculate_annuity_loan,
    calculate_declining_balance_loan,
    calculate_savings_interest,
    calculate_simple_interest,
    format_vnd,
    vnd_to_vietnamese_words,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG & OFFICIAL MB LOGO
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_RAG_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8522").rstrip("/")
DEFAULT_DOC_URL = os.getenv("DOC_API_URL", "http://127.0.0.1:8022").rstrip("/")
LOGO_PATH = Path(__file__).resolve().parent / "assets" / "mb_logo.png"
BANNER_PATH = Path(__file__).resolve().parent / "assets" / "mb_hero_banner.jpg"


@st.cache_data
def get_mb_logo_b64() -> str:
    if LOGO_PATH.is_file():
        return base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return ""


@st.cache_data
def get_mb_banner_b64() -> str:
    if BANNER_PATH.is_file():
        return base64.b64encode(BANNER_PATH.read_bytes()).decode("ascii")
    return ""


NAV_ITEMS = [
    ("chat", "Trợ lý AI"),
    ("calculator", "Tính lãi & Khoản vay"),
    ("documents", "Kho văn bản"),
    ("rates", "Biểu lãi suất MB"),
]

SUGGESTION_CARDS = [
    {
        "key": "home_loan",
        "category": "TÍN DỤNG CÁ NHÂN",
        "accent": "cat-blue",
        "title": "Điều kiện & hạn mức vay mua nhà MB",
        "desc": "Tiêu chí xét duyệt, tỷ lệ tài trợ tối đa và quy định tài sản bảo đảm.",
        "cta": "Tra cứu quy định",
        "action": "chat",
        "prompt": "Điều kiện, hạn mức và hồ sơ vay vốn mua nhà tại MB Bank theo quy định hiện hành gồm những gì?",
    },
    {
        "key": "sme_credit",
        "category": "DOANH NGHIỆP SME",
        "accent": "cat-navy",
        "title": "Quy trình thẩm định tín dụng MB Biz",
        "desc": "Trình tự phê duyệt hạn mức vốn lưu động và chốt kiểm soát trước giải ngân.",
        "cta": "Xem quy trình",
        "action": "chat",
        "prompt": "Quy trình thẩm định, phê duyệt và giải ngân tín dụng doanh nghiệp SME tại MB Bank gồm các bước nào?",
    },
    {
        "key": "loan_schedule",
        "category": "TÍNH TOÁN TÀI CHÍNH",
        "accent": "cat-red",
        "title": "Tính lịch trả nợ vay mua nhà 500 triệu",
        "desc": "Tính chính xác gốc, lãi từng kỳ theo dư nợ giảm dần và xuất bảng Excel CSV.",
        "cta": "Mở công cụ tính",
        "action": "calculator",
        "preset": "vay_mua_nha",
        "amount": 500_000_000,
        "term": 60,
    },
    {
        "key": "biz_mbbank",
        "category": "NGÂN HÀNG SỐ",
        "accent": "cat-slate",
        "title": "Hướng dẫn phân quyền trên BIZ MBBank",
        "desc": "Thiết lập ma trận phê duyệt, tài khoản lập lệnh và kiểm soát giao dịch số.",
        "cta": "Tra cứu hướng dẫn",
        "action": "chat",
        "prompt": "Hướng dẫn quản lý tài khoản và phân quyền phê duyệt giao dịch trên hệ thống BIZ MBBank?",
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# LUXURY MINIMALIST MB BANK DESIGN SYSTEM (2026)
# ─────────────────────────────────────────────────────────────────────────────
LUXURY_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');

:root {
    --mb-blue: #141ED2;
    --mb-blue-hover: #0E17B0;
    --mb-blue-tint: #F1F3FF;
    --mb-blue-border: #D4DAFF;
    --mb-red: #EB2D4B;
    --mb-ink: #0B122E;
    --mb-text: #27314A;
    --mb-muted: #64748B;
    --mb-subtle-text: #94A3B8;
    --mb-canvas: #F9FAFC;
    --mb-surface: #FFFFFF;
    --mb-surface-alt: #F4F6FA;
    --mb-border: #E8ECF4;
    --mb-border-hover: #CBD3E6;
}

/* Base Canvas & Clean Typography */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background: var(--mb-canvas) !important;
    color: var(--mb-ink) !important;
    -webkit-font-smoothing: antialiased;
}

/* Remove Default Streamlit Chrome */
#MainMenu, footer { visibility: hidden !important; height: 0 !important; }
[data-testid="stHeader"] {
    background: transparent !important;
    height: 2px !important;
    min-height: 2px !important;
}
[data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }

/* Signature 2.5px MB Hairline Bar */
[data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed;
    top: 0; left: 0; right: 0;
    height: 2.5px;
    background: linear-gradient(90deg, #141ED2 0%, #141ED2 78%, #EB2D4B 100%);
    z-index: 999999;
}

/* Full-Bleed Main Shell + Centered Workspace Body */
[data-testid="stMainBlockContainer"],
.block-container {
    padding: 0 0 0.25rem 0 !important;
    max-width: 100% !important;
}
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:has(style) {
    display: none !important;
}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"],
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] {
    gap: 0 !important;
}
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:has(.mb-banner-shell) {
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    position: sticky !important;
    top: 2.5px !important;
    z-index: 900 !important;
}
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:has(.mb-banner-shell.mb-banner-expanded) {
    position: relative !important;
    top: 0 !important;
}
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:has(.mb-banner-shell) [data-testid="stMarkdown"],
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:has(.mb-banner-shell) [data-testid="stMarkdownContainer"] {
    margin: 0 !important;
    padding: 0 !important;
}
.st-key-mb_workspace_body {
    width: 100% !important;
    max-width: 1180px !important;
    margin: 0 auto !important;
    padding: 0.6rem 2.2rem 0 2.2rem !important;
    box-sizing: border-box !important;
}
.st-key-mb_workspace_body [data-testid="stVerticalBlock"] {
    gap: 0.5rem !important;
}

/* ── SIDEBAR (QUIET LUXURY ARCHITECTURAL RAIL — FLUSH TO TOP) ── */
[data-testid="stSidebar"] {
    background: var(--mb-surface) !important;
    border-right: 1px solid var(--mb-border) !important;
    min-width: 262px !important;
    max-width: 268px !important;
}
[data-testid="stSidebar"] > div:first-child {
    padding-top: 0 !important;
}
[data-testid="stSidebarContent"] {
    padding: 0 !important;
    position: relative !important;
}
/* Float collapse << button neatly inside top-right corner of the 56px brand header */
[data-testid="stSidebarHeader"] {
    position: absolute !important;
    top: 10px !important;
    right: 10px !important;
    height: 36px !important;
    min-height: 36px !important;
    width: auto !important;
    padding: 0 !important;
    margin: 0 !important;
    background: transparent !important;
    z-index: 30 !important;
}
[data-testid="stSidebarUserContent"] {
    padding: 2.5px 1rem 1rem 1rem !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 4px !important;
}
/* Cancel Streamlit's default -1rem negative bottom margin on st.markdown blocks */
[data-testid="stSidebar"] .stElementContainer,
[data-testid="stSidebar"] [data-testid="stElementContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdown"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    margin-top: 0 !important;
    margin-bottom: 0 !important;
}
[data-testid="stSidebar"] hr {
    margin: 10px 0 !important;
    border-color: #EFF2F7 !important;
}

.sb-brand {
    height: 54px;
    margin: 0 -1rem 12px -1rem;
    padding: 0 44px 0 1.15rem;
    border-bottom: 1px solid var(--mb-border);
    display: flex;
    align-items: center;
    gap: 9px;
    box-sizing: border-box;
    background: var(--mb-surface);
}
.sb-brand img {
    height: 24px;
    width: auto;
    display: block;
    flex-shrink: 0;
}
.sb-brand-sep {
    width: 1px;
    height: 15px;
    background: #DDE3EF;
    flex-shrink: 0;
}
.sb-brand-sub {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--mb-muted);
    letter-spacing: 0.01em;
    white-space: nowrap;
}

.sb-group-label {
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--mb-subtle-text);
    padding: 12px 12px 4px 12px;
    margin: 0;
    line-height: 1.4;
    display: block;
}

/* Exact Streamlit 1.67 Button Selectors — Guaranteed Left Alignment in Sidebar */
[data-testid="stSidebar"] .stButton {
    width: 100% !important;
    margin: 0 !important;
}
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
    background: var(--mb-blue) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Be Vietnam Pro', sans-serif !important;
    font-size: 0.83rem !important;
    font-weight: 600 !important;
    height: 40px !important;
    min-height: 40px !important;
    padding: 0 14px !important;
    box-shadow: 0 2px 10px rgba(20, 30, 210, 0.2) !important;
    transition: background 0.15s ease, box-shadow 0.15s ease !important;
}
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover {
    background: var(--mb-blue-hover) !important;
    box-shadow: 0 4px 14px rgba(20, 30, 210, 0.28) !important;
}

[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    text-align: left !important;
    background: transparent !important;
    color: var(--mb-text) !important;
    border: 1px solid transparent !important;
    border-radius: 9px !important;
    font-family: 'Be Vietnam Pro', sans-serif !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    height: 38px !important;
    min-height: 38px !important;
    padding: 0 12px 0 16px !important;
    margin: 0 !important;
    box-shadow: none !important;
    transition: background 0.14s ease, color 0.14s ease !important;
}
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] > *,
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] div,
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] span,
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] p {
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    text-align: left !important;
    margin: 0 !important;
    line-height: 1.3 !important;
}
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
    background: var(--mb-surface-alt) !important;
    color: var(--mb-ink) !important;
}

/* Active Nav Pill (exact same 38px height & left padding as inactive nav buttons) */
.nav-active-pill {
    position: relative;
    display: flex;
    align-items: center;
    height: 38px;
    min-height: 38px;
    padding: 0 12px 0 16px;
    margin: 0;
    border-radius: 9px;
    background: var(--mb-blue-tint);
    color: var(--mb-blue);
    font-size: 0.84rem;
    font-weight: 600;
    line-height: 1.3;
    box-sizing: border-box;
}
.nav-active-pill::before {
    content: "";
    position: absolute;
    left: 4px;
    top: 8px;
    bottom: 8px;
    width: 2.5px;
    border-radius: 99px;
    background: var(--mb-blue);
}

.sb-footer {
    margin-top: 16px;
    padding: 12px 10px 4px 10px;
    border-top: 1px solid #EFF2F7;
    font-size: 0.72rem;
    color: var(--mb-subtle-text);
    line-height: 1.6;
}
.sb-footer strong {
    color: var(--mb-muted);
    font-weight: 600;
}

/* ── BRIGHT SUNLIT MB BANK 2026 BANNER SHELL (mbbank.com.vn STYLE) ── */
.mb-banner-shell {
    position: relative;
    width: 100%;
    overflow: hidden;
    background: #FFFFFF;
    border-bottom: 1px solid #E2ECF9;
    box-shadow: 0 4px 20px rgba(20, 30, 210, 0.045);
}

/* Layer 1: Official MB Soft Sky-Blue Top Utility Strip */
.mb-sky-strip {
    width: 100%;
    height: 34px;
    background: linear-gradient(90deg, #E5F0FF 0%, #EEF6FF 55%, #E7F1FF 100%);
    border-bottom: 1px solid #DAE7FA;
    display: flex;
    align-items: center;
}
.mb-sky-inner {
    width: 100%;
    max-width: 1180px;
    margin: 0 auto;
    padding: 0 2.2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    box-sizing: border-box;
}
.mb-sky-left {
    display: flex;
    align-items: center;
    gap: 18px;
    min-width: 0;
}
.mb-sky-pill {
    display: inline-flex;
    align-items: center;
    background: var(--mb-blue);
    color: #FFFFFF;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 4px 13px;
    border-radius: 999px;
    letter-spacing: 0.01em;
    white-space: nowrap;
    box-shadow: 0 2px 8px rgba(20, 30, 210, 0.18);
}
.mb-sky-link {
    font-size: 0.74rem;
    font-weight: 500;
    color: #2A3B63;
    white-space: nowrap;
}
.mb-sky-right {
    display: flex;
    align-items: center;
    gap: 14px;
    font-size: 0.74rem;
    color: #364970;
    font-variant-numeric: tabular-nums;
    flex-shrink: 0;
}
.mb-sky-right strong {
    color: #0D1B4C;
    font-weight: 600;
}
.mb-sky-sep {
    width: 1px;
    height: 12px;
    background: #C7D8F2;
}
.mb-vn-chip {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: var(--mb-blue);
    background: #FFFFFF;
    border: 1px solid #CFDDF5;
    border-radius: 5px;
    padding: 2px 6px;
}

/* Layer 2: Sunlit Glass Skyscraper Banner Surface */
.mb-light-banner {
    position: relative;
    width: 100%;
    background-color: #F7FAFF;
    background-size: cover;
    background-position: right 56%;
    background-repeat: no-repeat;
}
.mb-light-banner.mb-light-compact {
    background: linear-gradient(90deg, #FFFFFF 0%, #F7FAFF 70%, #EDF4FF 100%) !important;
}
.mb-app-header {
    position: relative;
    z-index: 2;
    width: 100%;
    max-width: 1180px;
    margin: 0 auto;
    height: 44px;
    padding: 0 2.2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    box-sizing: border-box;
}
.mb-hdr-left {
    display: flex;
    align-items: center;
    gap: 11px;
    min-width: 0;
}
.mb-hdr-indicator {
    width: 3px;
    height: 17px;
    border-radius: 99px;
    background: linear-gradient(180deg, #141ED2 0%, #EB2D4B 100%);
    flex-shrink: 0;
}
.mb-hdr-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #0D1B4C;
    letter-spacing: -0.01em;
    white-space: nowrap;
}
.mb-hdr-divider {
    width: 1px;
    height: 14px;
    background: #D5E0F2;
    flex-shrink: 0;
}
.mb-hdr-sub {
    font-size: 0.78rem;
    font-weight: 500;
    color: #4D6085;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
/* Signature MB Violet-to-Cobalt Gradient Action Pill (matching mbbank.com.vn CTA) */
.mb-cta-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 15px 6px 8px;
    border-radius: 999px;
    background: linear-gradient(90deg, #8E74FF 0%, #5262F6 50%, #141ED2 100%);
    color: #FFFFFF;
    box-shadow: 0 4px 14px rgba(20, 30, 210, 0.22);
    flex-shrink: 0;
}
.mb-cta-avatar {
    width: 24px;
    height: 24px;
    border-radius: 50%;
    background: rgba(255, 255, 255, 0.95);
    color: var(--mb-blue);
    font-size: 0.64rem;
    font-weight: 800;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.mb-cta-text {
    font-size: 0.75rem;
    font-weight: 600;
    color: #FFFFFF;
    white-space: nowrap;
    letter-spacing: 0.01em;
}

/* Integrated Bright Sunlit Hero Section (Aligned to 1180px Architectural Grid) */
.mb-banner-hero {
    position: relative;
    z-index: 2;
    width: 100%;
    max-width: 1180px;
    margin: 0 auto;
    padding: 4px 2.2rem 14px 2.2rem;
    box-sizing: border-box;
}
.mb-banner-copy {
    max-width: 600px;
}
.mb-banner-greeting {
    font-size: 0.82rem;
    font-weight: 500;
    color: #334155;
    margin-bottom: 2px;
}
.mb-banner-display {
    font-size: 1.54rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.2;
    background: linear-gradient(90deg, #0D1B4C 0%, #141ED2 58%, #3E7BFF 100%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 5px;
}
.mb-banner-lead {
    font-size: 0.8rem;
    color: #475569;
    line-height: 1.42;
    max-width: 580px;
    margin: 0;
}
@media (max-width: 1060px) {
    .mb-sky-link, .mb-hdr-sub, .mb-hdr-divider, .mb-sky-sep, .mb-vn-chip {
        display: none;
    }
    .mb-sky-inner, .mb-app-header, .mb-banner-hero {
        padding-left: 18px;
        padding-right: 18px;
    }
}

/* ── LUXURY BORDERED CARDS (MB AIRY SKY HARMONY) ── */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--mb-surface) !important;
    border: 1px solid #E3ECF8 !important;
    border-radius: 16px !important;
    padding: 0.08rem 0.3rem !important;
    box-shadow: 0 2px 10px rgba(20, 30, 210, 0.032) !important;
    transition: border-color 0.16s ease, box-shadow 0.16s ease !important;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: #B8CAFA !important;
    box-shadow: 0 8px 24px rgba(20, 30, 210, 0.075) !important;
}

.card-cat {
    display: inline-block;
    font-size: 0.63rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    margin-bottom: 3px;
}
.cat-blue { color: var(--mb-blue); }
.cat-navy { color: #1E293B; }
.cat-red { color: var(--mb-red); }
.cat-slate { color: #475569; }

.card-headline {
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--mb-ink);
    line-height: 1.32;
    margin-bottom: 2px;
}
.card-summary {
    font-size: 0.78rem;
    color: var(--mb-muted);
    line-height: 1.4;
    min-height: 20px;
    margin-bottom: 4px;
}

/* Main Area Buttons — Soft MB Sky-Ice Pill */
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"] {
    background: #F0F5FF !important;
    color: var(--mb-blue) !important;
    border: 1px solid #D4E2FD !important;
    border-radius: 10px !important;
    font-family: 'Be Vietnam Pro', sans-serif !important;
    font-size: 0.79rem !important;
    font-weight: 600 !important;
    padding: 0.34rem 0.85rem !important;
    transition: all 0.15s ease !important;
}
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"] p {
    color: var(--mb-blue) !important;
}
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:hover {
    background: var(--mb-blue) !important;
    color: #FFFFFF !important;
    border-color: var(--mb-blue) !important;
}
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:hover p {
    color: #FFFFFF !important;
}
[data-testid="stMain"] button[data-testid="stBaseButton-primary"] {
    background: var(--mb-blue) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    font-family: 'Be Vietnam Pro', sans-serif !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    box-shadow: 0 3px 10px rgba(20, 30, 210, 0.2) !important;
}
[data-testid="stMain"] button[data-testid="stBaseButton-primary"]:hover {
    background: var(--mb-blue-hover) !important;
}

/* MB Royal Blue Styling for st.pills */
button[data-testid="stBaseButton-pills"] {
    background: var(--mb-surface) !important;
    color: var(--mb-text) !important;
    border: 1px solid var(--mb-border) !important;
    border-radius: 999px !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
}
button[data-testid="stBaseButton-pills"]:hover {
    border-color: var(--mb-blue) !important;
    color: var(--mb-blue) !important;
}
button[data-testid="stBaseButton-pillsActive"] {
    background: var(--mb-blue-tint) !important;
    color: var(--mb-blue) !important;
    border: 1px solid var(--mb-blue) !important;
    border-radius: 999px !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
}

/* High-Contrast Light Form Widgets (Labels, Inputs, Date, Textarea, Select) */
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {
    color: var(--mb-text) !important;
    font-size: 0.81rem !important;
    font-weight: 500 !important;
    opacity: 1 !important;
}
[data-baseweb="input"],
[data-baseweb="base-input"],
[data-baseweb="textarea"],
[data-baseweb="select"] > div {
    background-color: var(--mb-surface) !important;
    border-color: #DCE2EF !important;
    border-radius: 10px !important;
    color: var(--mb-ink) !important;
}
[data-baseweb="input"] input,
[data-baseweb="base-input"] input,
[data-baseweb="textarea"] textarea,
[data-testid="stDateInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stTextInput"] input {
    color: var(--mb-ink) !important;
    -webkit-text-fill-color: var(--mb-ink) !important;
    background-color: transparent !important;
    font-family: 'Be Vietnam Pro', sans-serif !important;
    font-size: 0.85rem !important;
}
[data-baseweb="input"] input::placeholder,
[data-baseweb="textarea"] textarea::placeholder,
[data-testid="stDateInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder,
[data-testid="stTextInput"] input::placeholder {
    color: #94A3B8 !important;
    -webkit-text-fill-color: #94A3B8 !important;
    opacity: 1 !important;
}

/* Architectural Single-Row MB Rate Strip */
.rate-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    background: var(--mb-surface);
    border: 1px solid var(--mb-border);
    border-radius: 14px;
    margin-top: 6px;
    overflow: hidden;
    box-shadow: 0 1px 2px rgba(11, 18, 46, 0.03);
}
.rate-cell {
    padding: 9px 16px;
    border-right: 1px solid #EFF2F7;
}
.rate-cell:last-child { border-right: none; }
.rate-cell-lbl {
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--mb-muted);
    margin-bottom: 4px;
}
.rate-cell-num {
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--mb-ink);
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
}
.rate-cell-num span {
    font-size: 0.74rem;
    font-weight: 500;
    color: var(--mb-muted);
    margin-left: 2px;
}
.rate-cell-sub {
    font-size: 0.7rem;
    color: var(--mb-subtle-text);
    margin-top: 2px;
}

/* ── FINTECH KPI METRICS (CALCULATOR) ── */
.kpi-grid-4 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 14px;
}
.kpi-box {
    background: var(--mb-surface);
    border: 1px solid var(--mb-border);
    border-radius: 14px;
    padding: 16px 18px;
}
.kpi-blue { border-top: 2.5px solid var(--mb-blue); }
.kpi-red { border-top: 2.5px solid var(--mb-red); }
.kpi-slate { border-top: 2.5px solid #94A3B8; }
.kpi-ink { border-top: 2.5px solid var(--mb-ink); }
.kpi-lbl {
    font-size: 0.74rem;
    font-weight: 500;
    color: var(--mb-muted);
    margin-bottom: 5px;
}
.kpi-num {
    font-size: 1.32rem;
    font-weight: 700;
    color: var(--mb-ink);
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
}
.kpi-blue .kpi-num { color: var(--mb-blue); }
.kpi-red .kpi-num { color: var(--mb-red); }
.kpi-sub {
    font-size: 0.72rem;
    color: var(--mb-subtle-text);
    margin-top: 3px;
}

.ratio-wrap {
    background: var(--mb-surface);
    border: 1px solid var(--mb-border);
    border-radius: 14px;
    padding: 14px 18px;
    margin-bottom: 14px;
}
.ratio-top {
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    margin-bottom: 9px;
}
.ratio-bar {
    height: 8px;
    border-radius: 99px;
    background: #EAEDF4;
    overflow: hidden;
    display: flex;
}
.ratio-p { background: var(--mb-blue); }
.ratio-i { background: var(--mb-red); }

/* ── CHAT MESSAGES ── */
[data-testid="stChatMessage"] {
    background: transparent !important;
    padding: 6px 0 !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"])
[data-testid="stChatMessageContent"] > div:first-child {
    background: var(--mb-surface) !important;
    border: 1px solid var(--mb-border) !important;
    border-radius: 16px !important;
    padding: 20px 24px !important;
    box-shadow: 0 2px 12px rgba(11, 18, 46, 0.035) !important;
    color: var(--mb-ink) !important;
    font-size: 0.93rem !important;
    line-height: 1.75 !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
[data-testid="stChatMessageContent"] > div:first-child {
    background: var(--mb-blue) !important;
    border-radius: 16px 4px 16px 16px !important;
    padding: 12px 18px !important;
    color: #FFFFFF !important;
    max-width: 72% !important;
    margin-left: auto !important;
    box-shadow: 0 4px 14px rgba(20, 30, 210, 0.2) !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
[data-testid="stChatMessageContent"] > div:first-child p {
    color: #FFFFFF !important;
}

/* References Tray */
.ref-tray {
    margin-top: 12px;
    background: var(--mb-surface-alt);
    border: 1px solid var(--mb-border);
    border-radius: 12px;
    padding: 12px 16px;
}
.ref-tray-title {
    font-size: 0.68rem;
    font-weight: 700;
    color: var(--mb-muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 8px;
}
.ref-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    padding: 8px 11px;
    margin-bottom: 6px;
    background: var(--mb-surface);
    border: 1px solid var(--mb-border);
    border-radius: 8px;
    font-size: 0.8rem;
}
.ref-row:last-child { margin-bottom: 0; }
.ref-badge {
    background: var(--mb-blue-tint); color: var(--mb-blue);
    font-size: 0.64rem; font-weight: 700;
    padding: 2px 7px; border-radius: 4px;
}
.ref-code {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem; font-weight: 500;
    background: #F1F5F9; color: var(--mb-ink);
    padding: 2px 7px; border-radius: 4px;
}
.ref-ok { background: #ECFDF5; color: #047857; font-size: 0.68rem; font-weight: 600; padding: 2px 8px; border-radius: 99px; }
.ref-warn { background: #FFFBEB; color: #B45309; font-size: 0.68rem; font-weight: 600; padding: 2px 8px; border-radius: 99px; }
.ref-exp { background: #FEF2F2; color: #DC2626; font-size: 0.68rem; font-weight: 600; padding: 2px 8px; border-radius: 99px; }
.ref-open {
    font-size: 0.74rem; font-weight: 600; color: var(--mb-blue) !important;
    text-decoration: none !important;
    background: var(--mb-blue-tint); padding: 4px 10px; border-radius: 6px;
}
.ref-open:hover { background: var(--mb-blue); color: #FFFFFF !important; }

/* ── FLOATING MB IRIDESCENT-BORDER CHAT PILL (EXACT 1180px GRID ALIGNMENT) ── */
[data-testid="stBottom"] {
    background: var(--mb-canvas) !important;
    padding: 0 !important;
}
[data-testid="stBottom"] [data-testid="stBottomBlockContainer"] {
    max-width: 1180px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 0.35rem 2.2rem 0.75rem 2.2rem !important;
    box-sizing: border-box !important;
}
[data-testid="stChatInput"] {
    max-width: 100% !important;
    width: 100% !important;
    margin: 0 !important;
}
[data-testid="stChatInput"] > div {
    background:
        linear-gradient(#FFFFFF, #FFFFFF) padding-box,
        linear-gradient(90deg, #2A58FF 0%, #8E74FF 55%, #F26B8A 100%) border-box !important;
    border: 1.5px solid transparent !important;
    border-radius: 999px !important;
    box-shadow: 0 6px 22px rgba(20, 30, 210, 0.07) !important;
    padding: 3px 8px 3px 14px !important;
    align-items: center !important;
}
[data-testid="stChatInput"] > div:not(:focus-within) {
    max-height: 48px !important;
}
[data-testid="stChatInput"] > div:focus-within {
    box-shadow: 0 0 0 3px rgba(20, 30, 210, 0.12), 0 8px 26px rgba(20, 30, 210, 0.1) !important;
}
[data-testid="stChatInputTextArea"] {
    min-height: 38px !important;
    line-height: 1.45 !important;
}
[data-testid="stChatInputSubmitButton"] {
    background: linear-gradient(135deg, #5262F6 0%, #141ED2 100%) !important;
    color: #FFFFFF !important;
    border-radius: 999px !important;
}
[data-testid="stChatInputSubmitButton"]:hover {
    background: var(--mb-blue-hover) !important;
}

.page-title {
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--mb-ink);
    margin: 0 0 4px 0;
}
.page-desc {
    font-size: 0.86rem;
    color: var(--mb-muted);
    margin: 0 0 18px 0;
}
</style>
"""


# ─────────────────────────────────────────────────────────────────────────────
# STATE & API HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "rag_url": DEFAULT_RAG_URL,
        "doc_url": DEFAULT_DOC_URL,
        "active_tab": "chat",
        "sessions": [
            {"id": "s1", "title": "Cuộc trò chuyện mới", "messages": [], "created": time.strftime("%H:%M")}
        ],
        "active_session_id": "s1",
        "pending_prompt": None,
        "calc_preset": "vay_mua_nha",
        "calc_type": "declining_balance",
        "calc_principal": 500_000_000,
        "calc_rate": 6.50,
        "calc_term": 60,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def get_active_session() -> Dict[str, Any]:
    for s in st.session_state.sessions:
        if s["id"] == st.session_state.active_session_id:
            return s
    return st.session_state.sessions[0]


def create_new_session():
    sid = f"s_{int(time.time() * 1000)}"
    st.session_state.sessions.insert(
        0,
        {"id": sid, "title": "Cuộc trò chuyện mới", "messages": [], "created": time.strftime("%H:%M")},
    )
    st.session_state.active_session_id = sid
    st.session_state.active_tab = "chat"


def greeting_by_time() -> str:
    h = datetime.now().hour
    if h < 12:
        return "Chào buổi sáng,"
    if h < 18:
        return "Chào buổi chiều,"
    return "Chào buổi tối,"


def format_vn_date() -> str:
    days = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
    now = datetime.now()
    return f"{days[now.weekday()]}, {now.strftime('%d/%m/%Y')}"


def stream_chat(base_url: str, question: str, history: list) -> Generator:
    payload = {"question": question, "history": history, "stream": True}
    try:
        with requests.post(f"{base_url}/chat", json=payload, stream=True, timeout=150) as resp:
            if resp.status_code != 200:
                detail = ""
                try:
                    detail = resp.json().get("detail", "")
                except Exception:
                    pass
                yield ("error", detail or f"Hệ thống tạm gián đoạn (HTTP {resp.status_code}).")
                return
            for raw in resp.iter_lines():
                if not raw:
                    continue
                line = raw.decode("utf-8")
                if not line.startswith("data: "):
                    continue
                try:
                    data = json.loads(line[6:])
                except json.JSONDecodeError:
                    continue
                t = data.get("type")
                if t == "chunk":
                    yield ("chunk", data.get("content", ""))
                elif t == "references":
                    yield ("references", data.get("references", []))
                elif t == "error":
                    yield ("error", data.get("content", "Đã xảy ra lỗi khi xử lý yêu cầu."))
    except requests.exceptions.ConnectionError:
        yield ("error", "Không thể kết nối tới máy chủ xử lý. Vui lòng kiểm tra dịch vụ API nội bộ.")
    except requests.exceptions.Timeout:
        yield ("error", "Yêu cầu quá thời gian chờ. Vui lòng thử lại.")
    except Exception as e:
        yield ("error", str(e))


def clean_filename(raw: str) -> str:
    if not raw:
        return "Tài liệu"
    name = raw.split("/")[-1]
    name = re.sub(r"\.(docx|pdf|xlsx?|pptx?|txt)$", "", name, flags=re.I)
    cleaned = name.replace("_", " ").replace("-", " ").strip()
    if len(cleaned) > 84:
        return cleaned[:83].rstrip() + "…"
    return cleaned


def build_references_html(refs: List[Dict[str, Any]]) -> str:
    if not refs:
        return ""
    rows = []
    seen = set()
    type_map = {"DOCUMENT": "VĂN BẢN", "FAQ": "FAQ", "TOOL": "CÔNG CỤ", "SUPPORT": "HỖ TRỢ"}

    for ref in refs:
        doc_id = ref.get("document_id", "")
        fname = ref.get("filename", "") or ref.get("description", "") or doc_id
        key = doc_id or fname
        if not key or key in seen:
            continue
        seen.add(key)

        badge = type_map.get(ref.get("type", "DOCUMENT"), ref.get("type", "NGUỒN"))
        display = clean_filename(fname) or clean_filename(doc_id)
        doc_num = ref.get("doc_number", "")
        eff = (ref.get("effective_status") or "").lower()
        page = ref.get("page_num")
        sec = ref.get("section_path", "")
        url = ref.get("url", "")

        code_html = f'<span class="ref-code">{doc_num}</span>' if doc_num else ""
        st_html = ""
        if eff == "active":
            st_html = '<span class="ref-ok">Còn hiệu lực</span>'
        elif eff == "amended":
            st_html = '<span class="ref-warn">Đã sửa đổi</span>'
        elif eff == "expired":
            st_html = '<span class="ref-exp">Hết hiệu lực</span>'

        meta = []
        if sec:
            meta.append(sec[:44])
        if page:
            meta.append(f"Trang {page}")
        meta_html = f'<span style="color:#64748B;font-size:0.74rem">· {" · ".join(meta)}</span>' if meta else ""
        link_html = f'<a class="ref-open" href="{url}" target="_blank">Mở tài liệu</a>' if url else ""

        rows.append(
            f'<div class="ref-row">'
            f'<div style="display:flex;align-items:center;gap:7px;flex-wrap:wrap">'
            f'<span class="ref-badge">{badge}</span>{code_html}'
            f'<strong>{display}</strong>{st_html}{meta_html}'
            f'</div>{link_html}</div>'
        )

    if not rows:
        return ""
    return (
        f'<div class="ref-tray">'
        f'<div class="ref-tray-title">Tài liệu căn cứ ({len(rows)})</div>'
        f'{"".join(rows)}</div>'
    )


def build_session_markdown(session: Dict[str, Any]) -> str:
    lines = [
        f"# Biên bản Tra cứu Nghiệp vụ MB Bank — {session['title']}",
        f"> Xuất lúc: {datetime.now().strftime('%d/%m/%Y %H:%M')}",
        "",
    ]
    for m in session["messages"]:
        who = "## Câu hỏi" if m["role"] == "user" else "## Trợ lý AI MB Bank"
        lines.extend([who, "", m["content"], ""])
        if m.get("refs"):
            lines.append("**Tài liệu căn cứ:**")
            for idx, r in enumerate(m["refs"], 1):
                lines.append(
                    f"{idx}. {r.get('filename') or r.get('document_id')} "
                    f"({r.get('doc_number') or r.get('type')}) {r.get('url') or ''}"
                )
            lines.append("")
        lines.extend(["---", ""])
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — OFFICIAL MB LOGO + CLEAN TEXT NAVIGATION (ZERO EMOJIS, ZERO DEBUG)
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar():
    logo_b64 = get_mb_logo_b64()
    with st.sidebar:
        if logo_b64:
            st.markdown(
                f"""
                <div class="sb-brand">
                  <img src="data:image/png;base64,{logo_b64}" alt="MB Bank" />
                  <span class="sb-brand-sep"></span>
                  <span class="sb-brand-sub">AI Nội bộ</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="sb-brand">
                  <div style="font-size:1.15rem;font-weight:800;color:#141ED2">MB Bank</div>
                  <span class="sb-brand-sep"></span>
                  <span class="sb-brand-sub">AI Nội bộ</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if st.button("+ Cuộc trò chuyện mới", type="primary", width="stretch", key="sb_new"):
            create_new_session()
            st.rerun()

        st.markdown('<div class="sb-group-label">Nghiệp vụ</div>', unsafe_allow_html=True)

        for tab_id, label in NAV_ITEMS:
            if st.session_state.active_tab == tab_id:
                st.markdown(f'<div class="nav-active-pill">{label}</div>', unsafe_allow_html=True)
            else:
                if st.button(label, key=f"nav_{tab_id}", width="stretch"):
                    st.session_state.active_tab = tab_id
                    st.rerun()

        st.markdown("---")
        st.markdown('<div class="sb-group-label">Gần đây</div>', unsafe_allow_html=True)

        for sess in st.session_state.sessions[:7]:
            title = sess["title"][:28] + ("…" if len(sess["title"]) > 28 else "")
            if st.button(title, key=f"sess_{sess['id']}", width="stretch"):
                st.session_state.active_session_id = sess["id"]
                st.session_state.active_tab = "chat"
                st.rerun()

        st.markdown(
            """
            <div class="sb-footer">
              <strong>Ngân hàng TMCP Quân đội (MB)</strong><br />
              Hỗ trợ nội bộ · 1900 545 426
            </div>
            """,
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# FULL-WIDTH HORIZONTAL APP HEADER BAR (EXECUTIVE MB BANK)
# ─────────────────────────────────────────────────────────────────────────────
HEADER_META = {
    "chat": ("Trợ lý Nghiệp vụ AI", "Ngân hàng TMCP Quân đội · Hệ thống tra cứu & tư vấn nội bộ"),
    "calculator": ("Tính lãi & Khoản vay", "Ước tính gốc, lãi từng kỳ theo chuẩn biểu lãi suất MB"),
    "documents": ("Kho văn bản nội bộ", "Quản trị quy định, thông tư & trạng thái hiệu lực"),
    "rates": ("Biểu lãi suất MB", "Danh mục lãi suất tín dụng & tiền gửi tham khảo"),
}


def render_app_header(show_home_hero: bool = False):
    title, subtitle = HEADER_META.get(
        st.session_state.active_tab,
        ("Trợ lý Nghiệp vụ AI", "Ngân hàng TMCP Quân đội · Hệ thống nội bộ"),
    )
    shell_cls = "mb-banner-shell mb-banner-expanded" if show_home_hero else "mb-banner-shell"
    banner_b64 = get_mb_banner_b64() if show_home_hero else ""
    if show_home_hero and banner_b64:
        banner_bg_style = (
            'style="background-image: '
            'linear-gradient(90deg, #FFFFFF 0%, rgba(255,255,255,0.95) 38%, '
            'rgba(245,250,255,0.62) 56%, rgba(235,245,255,0.06) 100%), '
            f'url(\'data:image/jpeg;base64,{banner_b64}\');"'
        )
        light_cls = "mb-light-banner"
    elif show_home_hero:
        banner_bg_style = 'style="background: linear-gradient(120deg, #FFFFFF 0%, #EEF5FF 55%, #DCEBFF 100%);"'
        light_cls = "mb-light-banner"
    else:
        banner_bg_style = ""
        light_cls = "mb-light-banner mb-light-compact"

    hero_html = ""
    if show_home_hero:
        hero_html = f"""
          <div class="mb-banner-hero">
            <div class="mb-banner-copy">
              <div class="mb-banner-greeting">{greeting_by_time()} chào mừng bạn đến với</div>
              <div class="mb-banner-display">MB — Trợ lý Nghiệp vụ AI<br />Hỗ trợ tra cứu &amp; tính toán dẫn đầu</div>
              <p class="mb-banner-lead">
                Tra cứu quy định, sản phẩm tín dụng, biểu phí nội bộ MB Bank và tính toán lịch trả nợ chi tiết theo dư nợ giảm dần.
              </p>
            </div>
          </div>
        """

    st.markdown(
        f"""
        <section class="{shell_cls}">
          <div class="mb-sky-strip">
            <div class="mb-sky-inner">
              <div class="mb-sky-left">
                <span class="mb-sky-pill">Khối Nghiệp vụ Nội bộ</span>
                <span class="mb-sky-link">Tín dụng Cá nhân</span>
                <span class="mb-sky-link">Doanh nghiệp SME</span>
                <span class="mb-sky-link">Ngân hàng Số</span>
              </div>
              <div class="mb-sky-right">
                <span>{format_vn_date()}</span>
                <span class="mb-sky-sep"></span>
                <span>Hỗ trợ nội bộ <strong>1900 545 426</strong></span>
                <span class="mb-vn-chip">VN</span>
              </div>
            </div>
          </div>
          <div class="{light_cls}" {banner_bg_style}>
            <header class="mb-app-header">
              <div class="mb-hdr-left">
                <span class="mb-hdr-indicator"></span>
                <span class="mb-hdr-title">{title}</span>
                <span class="mb-hdr-divider"></span>
                <span class="mb-hdr-sub">{subtitle}</span>
              </div>
              <div class="mb-cta-pill">
                <span class="mb-cta-avatar">MB</span>
                <span class="mb-cta-text">Cán bộ MB · Khối Nghiệp vụ</span>
              </div>
            </header>
            {hero_html}
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# VIEW 1: TRỢ LÝ AI (EDITORIAL LUXURY HOME + STREAMING CHAT)
# ─────────────────────────────────────────────────────────────────────────────
def render_chat_view(user_input: str | None = None):
    session = get_active_session()

    if not session["messages"]:
        # 4 Minimalist Luxury Cards (Zero Emojis)
        row1 = st.columns(2, gap="medium")
        row2 = st.columns(2, gap="medium")
        for col, card in zip([row1[0], row1[1], row2[0], row2[1]], SUGGESTION_CARDS):
            with col:
                with st.container(border=True):
                    st.markdown(
                        f"""
                        <div class="card-cat {card['accent']}">{card['category']}</div>
                        <div class="card-headline">{card['title']}</div>
                        <div class="card-summary">{card['desc']}</div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if st.button(f"{card['cta']}  →", key=f"card_{card['key']}", width="stretch"):
                        if card["action"] == "calculator":
                            st.session_state.calc_preset = card["preset"]
                            st.session_state.calc_rate = MB_PRODUCT_RATES[card["preset"]]["annual_rate_pct"]
                            st.session_state.calc_principal = card["amount"]
                            st.session_state.calc_term = card["term"]
                            st.session_state.active_tab = "calculator"
                        else:
                            st.session_state.pending_prompt = card["prompt"]
                        st.rerun()

        # Architectural Single-Row MB Rate Strip
        st.markdown(
            """
            <div class="rate-strip">
              <div class="rate-cell">
                <div class="rate-cell-lbl">Vay mua nhà MB</div>
                <div class="rate-cell-num">6,50%<span>/năm</span></div>
                <div class="rate-cell-sub">Tối đa 240 tháng</div>
              </div>
              <div class="rate-cell">
                <div class="rate-cell-lbl">Vay SXKD SME</div>
                <div class="rate-cell-num">6,80%<span>/năm</span></div>
                <div class="rate-cell-sub">Tối đa 120 tháng</div>
              </div>
              <div class="rate-cell">
                <div class="rate-cell-lbl">Vay mua ô tô MB</div>
                <div class="rate-cell-num">6,90%<span>/năm</span></div>
                <div class="rate-cell-sub">Tối đa 96 tháng</div>
              </div>
              <div class="rate-cell">
                <div class="rate-cell-lbl">Tiết kiệm số 12T</div>
                <div class="rate-cell-num">5,10%<span>/năm</span></div>
                <div class="rate-cell-sub">App MBBank 24/7</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        c_left, c_del, c_right = st.columns([3.2, 0.9, 1.05], vertical_alignment="center")
        with c_left:
            st.markdown(
                f'<div style="font-size:0.98rem;font-weight:700;padding-top:4px;color:#0B122E">'
                f'{session["title"]} '
                f'<span style="font-size:0.76rem;font-weight:500;color:#64748B">'
                f'· {len(session["messages"])} tin nhắn</span></div>',
                unsafe_allow_html=True,
            )
        with c_del:
            if st.button("Xóa hội thoại", key="del_cur_sess", width="stretch"):
                st.session_state.sessions = [
                    s for s in st.session_state.sessions if s["id"] != session["id"]
                ]
                if not st.session_state.sessions:
                    create_new_session()
                else:
                    st.session_state.active_session_id = st.session_state.sessions[0]["id"]
                st.rerun()
        with c_right:
            st.download_button(
                "Xuất biên bản",
                data=build_session_markdown(session).encode("utf-8"),
                file_name=f"mb_bien_ban_{int(time.time())}.md",
                mime="text/markdown",
                width="stretch",
            )

        for msg in session["messages"]:
            avatar = ":material/auto_awesome:" if msg["role"] == "assistant" else ":material/person:"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                refs_html = build_references_html(msg.get("refs", []))
                if refs_html:
                    st.markdown(refs_html, unsafe_allow_html=True)
                meta_parts = [msg.get("ts", "")]
                if msg.get("elapsed"):
                    meta_parts.append(f"{msg['elapsed']}s")
                st.markdown(
                    f'<div style="font-size:0.7rem;color:#94A3B8;margin-top:6px">'
                    f'{" · ".join(p for p in meta_parts if p)}</div>',
                    unsafe_allow_html=True,
                )

    question = st.session_state.pending_prompt or (user_input.strip() if user_input else None)
    st.session_state.pending_prompt = None

    if question:
        if not session["messages"]:
            session["title"] = question[:40] + ("…" if len(question) > 40 else "")

        session["messages"].append({"role": "user", "content": question, "ts": time.strftime("%H:%M")})
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(question)

        t0 = time.time()
        with st.chat_message("assistant", avatar=":material/auto_awesome:"):
            placeholder = st.empty()
            placeholder.markdown(
                '<div style="font-size:0.84rem;color:#64748B;font-style:italic">'
                'Đang đối chiếu kho văn bản nội bộ MB &amp; tổng hợp phản hồi...</div>',
                unsafe_allow_html=True,
            )
            full_text = ""
            references: List[Dict[str, Any]] = []
            error_msg = None

            api_history = [
                {"role": m["role"], "content": m["content"]}
                for m in session["messages"][-20:]
                if m["role"] in ("user", "assistant")
            ]
            for ev_type, payload in stream_chat(st.session_state.rag_url, question, api_history):
                if ev_type == "chunk":
                    full_text += payload
                    placeholder.markdown(full_text + "▌")
                elif ev_type == "references":
                    references = payload
                elif ev_type == "error":
                    error_msg = payload

            if error_msg and not full_text:
                full_text = f"> {error_msg}"

            placeholder.markdown(full_text)
            refs_html = build_references_html(references)
            if refs_html:
                st.markdown(refs_html, unsafe_allow_html=True)

        session["messages"].append(
            {
                "role": "assistant",
                "content": full_text,
                "refs": references,
                "ts": time.strftime("%H:%M"),
                "elapsed": f"{time.time() - t0:.1f}",
            }
        )
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# VIEW 2: TÍNH LÃI & KHOẢN VAY (MB FINTECH WORKBENCH)
# ─────────────────────────────────────────────────────────────────────────────
def render_calculator_view():
    st.markdown(
        '<div class="page-title">Tính lãi &amp; Lịch trả nợ MB Bank</div>'
        '<div class="page-desc">Ước tính gốc, lãi từng kỳ chính xác tuyệt đối cho các sản phẩm tín dụng và tiền gửi tại MB.</div>',
        unsafe_allow_html=True,
    )

    prog_labels = {
        "vay_mua_nha": "Vay mua nhà · 6,5%",
        "vay_sxkd_sme": "Vay SXKD SME · 6,8%",
        "vay_mua_o_to": "Vay mua ô tô · 6,9%",
        "vay_tieu_dung_tsbd": "Vay tiêu dùng · 7,9%",
        "vay_tin_chap": "Vay tín chấp · 9,5%",
        "tiet_kiem_12t": "Tiết kiệm số 12T · 5,1%",
        "custom": "Tự nhập thông số",
    }
    selected_prog = st.pills(
        "Sản phẩm MB Bank",
        options=list(prog_labels.keys()),
        format_func=lambda k: prog_labels[k],
        default=st.session_state.calc_preset,
        key="mb_prog_pills",
        label_visibility="collapsed",
    )
    if selected_prog and selected_prog != st.session_state.calc_preset:
        st.session_state.calc_preset = selected_prog
        if selected_prog in MB_PRODUCT_RATES:
            info = MB_PRODUCT_RATES[selected_prog]
            st.session_state.calc_rate = float(info["annual_rate_pct"])
            st.session_state.calc_type = info.get("calc_type", "declining_balance")
            if info.get("calc_type") == "savings":
                st.session_state.calc_term = int(info["max_term_months"])
        st.rerun()

    left_col, right_col = st.columns([1, 1.55], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown('<div style="font-weight:600;font-size:0.9rem;margin-bottom:10px;color:#0B122E">Thông số khoản vay / tiền gửi</div>', unsafe_allow_html=True)

            method_map = {
                "declining_balance": "Dư nợ giảm dần (Gốc đều)",
                "annuity": "Trả góp cố định hàng tháng (EMI)",
                "simple_interest": "Lãi đơn (Gốc cuối kỳ)",
                "savings": "Tiền gửi tiết kiệm",
            }
            method_keys = list(method_map.keys())
            default_idx = method_keys.index(st.session_state.calc_type) if st.session_state.calc_type in method_keys else 0
            calc_type = st.selectbox(
                "Phương thức tính",
                options=method_keys,
                index=default_idx,
                format_func=lambda x: method_map[x],
            )
            st.session_state.calc_type = calc_type

            principal = st.number_input(
                "Số tiền gốc (VNĐ)",
                min_value=1_000_000,
                max_value=100_000_000_000,
                value=int(st.session_state.calc_principal),
                step=10_000_000,
                format="%d",
            )
            st.session_state.calc_principal = int(principal)
            st.markdown(
                f'<div style="font-size:0.76rem;color:#141ED2;font-weight:600;'
                f'margin:-4px 0 8px 2px;font-variant-numeric:tabular-nums">'
                f'{format_vnd(int(principal))} · '
                f'<span style="font-weight:500;color:#475569">{vnd_to_vietnamese_words(int(principal))}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            q_amts = {
                100_000_000: "100 triệu",
                300_000_000: "300 triệu",
                500_000_000: "500 triệu",
                1_000_000_000: "1 tỷ",
                2_000_000_000: "2 tỷ",
            }
            picked_amt = st.pills(
                "Chọn nhanh mức tiền",
                options=list(q_amts.keys()),
                format_func=lambda v: q_amts[v],
                default=int(principal) if int(principal) in q_amts else None,
                key="mb_qamt_pills",
                label_visibility="collapsed",
            )
            if picked_amt and picked_amt != int(st.session_state.calc_principal):
                st.session_state.calc_principal = int(picked_amt)
                st.rerun()

            c1, c2 = st.columns(2)
            with c1:
                rate = st.number_input(
                    "Lãi suất (%/năm)",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(st.session_state.calc_rate),
                    step=0.1,
                    format="%.2f",
                )
                st.session_state.calc_rate = float(rate)
            with c2:
                term = st.number_input(
                    "Kỳ hạn (tháng)",
                    min_value=1,
                    max_value=360,
                    value=int(st.session_state.calc_term),
                    step=6,
                )
                st.session_state.calc_term = int(term)

            compound = False
            if calc_type == "savings":
                compound = st.toggle("Lãi nhập gốc hàng tháng", value=False)

    if calc_type == "declining_balance":
        res = calculate_declining_balance_loan(principal, rate, int(term))
        k1_lbl, k1_val, k1_sub = "Kỳ đầu tiên (cao nhất)", res["first_month_payment"], f"Gốc đều {format_vnd(res['monthly_principal'])}/tháng"
        k2_lbl, k2_val, k2_sub = "Kỳ cuối cùng (thấp nhất)", res["last_month_payment"], f"Kỳ hạn {term} tháng"
        total_val = res["total_payment"]
    elif calc_type == "annuity":
        res = calculate_annuity_loan(principal, rate, int(term))
        k1_lbl, k1_val, k1_sub = "Trả góp cố định / tháng", res["monthly_payment"], "Đều nhau suốt kỳ hạn"
        k2_lbl, k2_val, k2_sub = "Kỳ cuối cùng", res["last_month_payment"], f"Kỳ hạn {term} tháng"
        total_val = res["total_payment"]
    elif calc_type == "simple_interest":
        res = calculate_simple_interest(principal, rate, term_months=int(term))
        k1_lbl, k1_val, k1_sub = "Tiền lãi bình quân / tháng", res["monthly_interest"], "Gốc giữ nguyên trong kỳ"
        k2_lbl, k2_val, k2_sub = "Số tiền gốc ban đầu", res["principal"], res["period_description"]
        total_val = res["total_payment"]
    else:
        res = calculate_savings_interest(principal, rate, int(term), compound_monthly=compound)
        k1_lbl, k1_val, k1_sub = "Tổng nhận khi đáo hạn", res["final_amount"], res["method_label"]
        k2_lbl, k2_val, k2_sub = "Số tiền gửi ban đầu", res["principal"], f"Kỳ hạn {term} tháng"
        total_val = res["final_amount"]

    total_interest = res["total_interest"]
    monthly_rate = rate / 12.0
    p_pct = (res["principal"] / max(1, res["principal"] + total_interest)) * 100
    i_pct = 100.0 - p_pct

    with right_col:
        st.markdown(
            f"""
            <div class="kpi-grid-4">
              <div class="kpi-box kpi-blue">
                <div class="kpi-lbl">{k1_lbl}</div>
                <div class="kpi-num">{format_vnd(k1_val)}</div>
                <div class="kpi-sub">{k1_sub}</div>
              </div>
              <div class="kpi-box kpi-slate">
                <div class="kpi-lbl">{k2_lbl}</div>
                <div class="kpi-num">{format_vnd(k2_val)}</div>
                <div class="kpi-sub">{k2_sub}</div>
              </div>
              <div class="kpi-box kpi-red">
                <div class="kpi-lbl">Tổng tiền lãi dự kiến</div>
                <div class="kpi-num">{format_vnd(total_interest)}</div>
                <div class="kpi-sub">Quy đổi {monthly_rate:.3f}%/tháng</div>
              </div>
              <div class="kpi-box kpi-ink">
                <div class="kpi-lbl">Tổng gốc + lãi toàn kỳ</div>
                <div class="kpi-num">{format_vnd(total_val)}</div>
                <div class="kpi-sub">Nghĩa vụ dự kiến toàn kỳ</div>
              </div>
            </div>

            <div class="ratio-wrap">
              <div class="ratio-top">
                <span style="font-weight:600;color:#0B122E">Tỷ trọng Gốc / Lãi</span>
                <span style="color:#64748B;font-variant-numeric:tabular-nums">
                  <strong style="color:#141ED2">Gốc {p_pct:.1f}%</strong> ·
                  <strong style="color:#EB2D4B">Lãi {i_pct:.1f}%</strong>
                </span>
              </div>
              <div class="ratio-bar">
                <div class="ratio-p" style="width:{p_pct:.1f}%"></div>
                <div class="ratio-i" style="width:{i_pct:.1f}%"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        schedule = res.get("schedule") or []
        if schedule:
            with st.container(border=True):
                h_l, h_r1, h_r2 = st.columns([2.2, 1.05, 1.25])
                h_l.markdown(f"**Lịch trả nợ chi tiết ({len(schedule)} kỳ)**")

                csv_lines = ["Ky,Tien_goc_VND,Tien_lai_VND,Tong_phai_tra_VND,Du_no_con_lai_VND"] + [
                    f"Thang {r['month']},{r['principal_pay']},{r['interest_pay']},{r['total_pay']},{r['remaining_balance']}"
                    for r in schedule
                ]
                h_r1.download_button(
                    "Xuất CSV",
                    data=("\ufeff" + "\n".join(csv_lines)).encode("utf-8"),
                    file_name=f"mb_lich_tra_no_{term}thang.csv",
                    mime="text/csv",
                    width="stretch",
                )
                if h_r2.button("Hỏi trợ lý AI", type="primary", width="stretch"):
                    p_tr = principal / 1_000_000
                    st.session_state.pending_prompt = (
                        f"Tôi đang tính khoản vay tại MB Bank số tiền {p_tr:g} triệu đồng, "
                        f"lãi suất {rate}%/năm trong {term} tháng. "
                        "Hãy cho biết điều kiện, hồ sơ vay vốn và quy định áp dụng hiện hành?"
                    )
                    st.session_state.active_tab = "chat"
                    st.rerun()

                display_rows = [
                    {
                        "Kỳ": f"Tháng {r['month']}",
                        "Tiền gốc": format_vnd(r["principal_pay"]),
                        "Tiền lãi": format_vnd(r["interest_pay"]),
                        "Tổng phải trả": format_vnd(r["total_pay"]),
                        "Dư nợ còn lại": format_vnd(r["remaining_balance"]),
                    }
                    for r in schedule
                ]
                st.dataframe(display_rows, width="stretch", height=340, hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# VIEW 3: KHO VĂN BẢN & KIỂM SOÁT HIỆU LỰC
# ─────────────────────────────────────────────────────────────────────────────
def _fetch_kb_documents(rag_url: str, doc_url: str) -> List[Dict[str, Any]]:
    docs: List[Dict[str, Any]] = []
    seen = set()
    # 1. Try Milvus Document API if running
    try:
        r = requests.get(f"{doc_url}/api/v1/documents/urls?limit=200", timeout=1.2)
        if r.ok:
            for item in r.json().get("documents", []):
                did = item.get("document_id", "")
                if did and did not in seen:
                    seen.add(did)
                    docs.append(
                        {
                            "document_id": did,
                            "filename": item.get("filename", did),
                            "doc_number": item.get("doc_number", ""),
                            "effective_date": item.get("effective_date", ""),
                            "effective_status": item.get("effective_status", "active"),
                            "chunk_count": item.get("chunk_count", "-"),
                        }
                    )
    except Exception:
        pass

    # 2. Merge Local Grounded Knowledge Base
    try:
        r_loc = requests.get(f"{rag_url}/api/local-kb/documents", timeout=3)
        if r_loc.ok:
            for item in r_loc.json().get("documents", []):
                did = item.get("document_id", "")
                if did and did not in seen:
                    seen.add(did)
                    docs.append(item)
    except Exception:
        pass
    return docs


def render_documents_view():
    status_label_map = {
        "active": "Còn hiệu lực",
        "amended": "Đã sửa đổi / bổ sung",
        "draft": "Dự thảo",
        "expired": "Hết hiệu lực",
    }

    h1, h2 = st.columns([3.2, 1.1], vertical_alignment="center")
    with h1:
        st.markdown(
            '<div class="page-title">Kho văn bản nội bộ MB Bank</div>'
            '<div class="page-desc">Quản trị thông tư, quyết định, hướng dẫn nghiệp vụ và kiểm soát trạng thái hiệu lực văn bản.</div>',
            unsafe_allow_html=True,
        )
    with h2:
        if st.button("Đồng bộ chỉ mục", width="stretch"):
            try:
                r = requests.post(f"{st.session_state.rag_url}/hybrid-index/refresh", timeout=5)
                if r.ok:
                    st.success("Đã đồng bộ lại chỉ mục tìm kiếm.")
                else:
                    st.error(f"Lỗi đồng bộ (HTTP {r.status_code}).")
            except Exception as e:
                st.error(f"Không thể kết nối máy chủ: {e}")

    kb_docs = _fetch_kb_documents(st.session_state.rag_url, st.session_state.doc_url)

    # ── DANH MỤC VĂN BẢN HIỆN CÓ TRONG KHO TRI THỨC ────────────────────────
    with st.container(border=True):
        active_cnt = sum(1 for d in kb_docs if (d.get("effective_status") or "active") == "active")
        expired_cnt = sum(1 for d in kb_docs if (d.get("effective_status") or "") == "expired")
        st.markdown(
            f'<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px">'
            f'<span style="font-weight:700;font-size:0.92rem;color:#0B122E">Danh mục văn bản nội bộ hiện có ({len(kb_docs)})</span>'
            f'<span style="font-size:0.76rem;color:#64748B">'
            f'<strong style="color:#047857">{active_cnt} còn hiệu lực</strong> · '
            f'<strong style="color:#DC2626">{expired_cnt} hết hiệu lực</strong></span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if kb_docs:
            table_rows = [
                {
                    "Số hiệu": d.get("doc_number") or "—",
                    "Tên văn bản": d.get("filename") or d.get("document_id"),
                    "Mã tài liệu": d.get("document_id"),
                    "Ngày hiệu lực": d.get("effective_date") or "—",
                    "Trạng thái": status_label_map.get(d.get("effective_status", "active"), d.get("effective_status", "")),
                    "Số đoạn": d.get("chunk_count", "—"),
                }
                for d in kb_docs
            ]
            st.dataframe(table_rows, width="stretch", height=210, hide_index=True)
        else:
            st.info("Chưa có văn bản nào trong kho. Hãy tải văn bản lên ở biểu mẫu bên dưới.")

    col_left, col_right = st.columns([1.2, 1], gap="large")

    with col_left:
        with st.container(border=True):
            st.markdown("**Tải lên văn bản mới**")
            uploaded = st.file_uploader(
                "Chọn hoặc kéo thả file (PDF, DOCX, XLSX, TXT)",
                type=["pdf", "docx", "doc", "xlsx", "xls", "txt", "md", "csv", "png", "jpg", "jpeg", "tiff"],
            )
            c1, c2 = st.columns(2)
            doc_id = c1.text_input("Mã tài liệu (tùy chọn)", placeholder="Tự tạo từ tên file")
            doc_num = c2.text_input("Số hiệu văn bản", placeholder="VD: 128/QĐ-MB")

            c3, c4 = st.columns(2)
            eff_date = c3.date_input("Ngày hiệu lực", value=None)
            eff_status = c4.selectbox(
                "Trạng thái hiệu lực",
                ["active", "amended", "draft", "expired"],
                format_func=lambda x: status_label_map[x],
            )
            replaces_id = st.text_input(
                "Thay thế văn bản cũ (tùy chọn)",
                placeholder="Mã hoặc số hiệu văn bản cũ sẽ tự chuyển sang Hết hiệu lực",
            )

            if st.button("Xử lý & lưu vào kho tri thức", type="primary", width="stretch"):
                if not uploaded:
                    st.warning("Vui lòng chọn file tài liệu trước khi tải lên.")
                else:
                    with st.spinner("Đang trích xuất nội dung và lưu trữ..."):
                        data = {"effective_status": eff_status}
                        if doc_id.strip():
                            data["document_id"] = doc_id.strip()
                        if doc_num.strip():
                            data["doc_number"] = doc_num.strip()
                        if eff_date:
                            data["effective_date"] = eff_date.strftime("%Y-%m-%d")
                        if replaces_id.strip():
                            data["replaces_doc_id"] = replaces_id.strip()

                        saved_ok = False
                        # 1. Try full OCR/Milvus Document API first; fallback seamlessly to Local Grounded KB
                        try:
                            resp = requests.post(
                                f"{st.session_state.doc_url}/api/v1/process-document",
                                files={"file": (uploaded.name, uploaded.getvalue())},
                                data=data,
                                timeout=(2.0, 300.0),
                            )
                            if resp.ok:
                                body = resp.json()
                                stats = body.get("processing_stats", {})
                                info = body.get("document_info", {})
                                st.success(
                                    f"Đã lưu tài liệu `{info.get('document_id')}` vào Milvus "
                                    f"({stats.get('stored_in_milvus', 0)}/{stats.get('total_chunks', 0)} đoạn)."
                                )
                                requests.post(f"{st.session_state.rag_url}/hybrid-index/refresh", timeout=3)
                                saved_ok = True
                        except Exception:
                            pass

                        if not saved_ok:
                            try:
                                resp_loc = requests.post(
                                    f"{st.session_state.rag_url}/api/local-kb/upload",
                                    files={"file": (uploaded.name, uploaded.getvalue())},
                                    data=data,
                                    timeout=60,
                                )
                                if resp_loc.ok:
                                    body = resp_loc.json()
                                    stats = body.get("processing_stats", {})
                                    info = body.get("document_info", {})
                                    st.success(
                                        f"Đã lưu văn bản `{info.get('document_id')}` "
                                        f"({stats.get('total_chunks', 0)} đoạn) vào kho tri thức nội bộ."
                                    )
                                    time.sleep(0.4)
                                    st.rerun()
                                else:
                                    st.error(f"Không thể xử lý file: {resp_loc.text[:250]}")
                            except Exception as e:
                                st.error(f"Lỗi kết nối máy chủ xử lý văn bản: {e}")

    with col_right:
        with st.container(border=True):
            st.markdown("**Cập nhật trạng thái hiệu lực**")
            doc_options = [d["document_id"] for d in kb_docs] + ["__custom__"]
            doc_labels = {
                d["document_id"]: f"{d.get('doc_number') or d['document_id']} — {d.get('filename') or d['document_id']}"
                for d in kb_docs
            }
            doc_labels["__custom__"] = "Nhập mã tài liệu khác..."
            picked_doc = st.selectbox(
                "Chọn văn bản cần cập nhật",
                options=doc_options,
                format_func=lambda k: doc_labels.get(k, k),
            )
            upd_id = (
                st.text_input("Nhập mã tài liệu", placeholder="VD: qd_01_2025_mb_khcn")
                if picked_doc == "__custom__"
                else picked_doc
            )

            u1, u2 = st.columns(2)
            new_st = u1.selectbox(
                "Trạng thái mới",
                ["expired", "amended", "active", "draft"],
                format_func=lambda x: status_label_map[x],
            )
            new_dt = u2.date_input("Ngày áp dụng", value=None, key="upd_eff_dt")
            b_upd, b_del = st.columns([1.6, 1])
            if b_upd.button("Cập nhật hiệu lực", width="stretch"):
                if not upd_id.strip():
                    st.warning("Vui lòng chọn hoặc nhập mã tài liệu.")
                else:
                    payload = {"effective_status": new_st}
                    if new_dt:
                        payload["effective_date"] = new_dt.strftime("%Y-%m-%d")
                    updated_ok = False
                    try:
                        r = requests.patch(
                            f"{st.session_state.doc_url}/api/v1/document/status/{upd_id.strip()}",
                            json=payload,
                            timeout=(1.5, 15.0),
                        )
                        if r.ok:
                            updated_ok = True
                    except Exception:
                        pass
                    try:
                        r_loc = requests.patch(
                            f"{st.session_state.rag_url}/api/local-kb/status/{upd_id.strip()}",
                            json=payload,
                            timeout=10,
                        )
                        if r_loc.ok:
                            updated_ok = True
                    except Exception:
                        pass

                    if updated_ok:
                        st.success(f"Đã cập nhật trạng thái `{upd_id}`.")
                        time.sleep(0.3)
                        st.rerun()
                    else:
                        st.error(f"Không tìm thấy văn bản `{upd_id}` để cập nhật.")

            if b_del.button("Xóa văn bản", width="stretch"):
                if upd_id.strip():
                    try:
                        requests.delete(f"{st.session_state.rag_url}/api/local-kb/document/{upd_id.strip()}", timeout=10)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Không thể xóa: {e}")

        with st.container(border=True):
            st.markdown("**Thêm nhanh câu hỏi thường gặp (FAQ)**")
            fq = st.text_input("Câu hỏi nghiệp vụ", placeholder="VD: Hạn mức chuyển khoản tối đa trên BIZ MBBank?")
            fa = st.text_area("Nội dung trả lời chuẩn", height=90, placeholder="Nhập câu trả lời kèm văn bản căn cứ...")
            if st.button("Lưu vào kho FAQ", width="stretch"):
                if not fq.strip() or not fa.strip():
                    st.warning("Vui lòng nhập đầy đủ câu hỏi và câu trả lời.")
                else:
                    saved_faq = False
                    try:
                        r = requests.post(
                            f"{st.session_state.doc_url}/api/v1/faq/add",
                            json={"question": fq.strip(), "answer": fa.strip()},
                            timeout=(1.5, 15.0),
                        )
                        if r.ok:
                            st.success(f"Đã lưu FAQ `{r.json().get('faq_id')}`.")
                            saved_faq = True
                    except Exception:
                        pass
                    if not saved_faq:
                        try:
                            r_loc = requests.post(
                                f"{st.session_state.rag_url}/api/local-kb/faq",
                                json={"question": fq.strip(), "answer": fa.strip()},
                                timeout=10,
                            )
                            if r_loc.ok:
                                st.success(f"Đã lưu FAQ `{r_loc.json().get('faq_id')}` vào kho tri thức nội bộ.")
                            else:
                                st.error(f"Lỗi: {r_loc.text[:200]}")
                        except Exception as e:
                            st.error(f"Lỗi kết nối máy chủ: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# VIEW 4: BIỂU LÃI SUẤT THAM KHẢO MB BANK
# ─────────────────────────────────────────────────────────────────────────────
def render_rates_view():
    st.markdown(
        '<div class="page-title">Biểu lãi suất tham khảo Ngân hàng MB</div>'
        '<div class="page-desc">Chọn bất kỳ sản phẩm nào để mở nhanh bảng tính gốc, lãi chi tiết từng kỳ.</div>',
        unsafe_allow_html=True,
    )

    for key, info in MB_PRODUCT_RATES.items():
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([2.7, 1.0, 1.0, 1.05], vertical_alignment="center")
            c1.markdown(
                f"<div style='font-size:0.66rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#141ED2;margin-bottom:3px'>{info['category']}</div>"
                f"<div style='font-weight:600;font-size:0.94rem;color:#0B122E'>{info['name']}</div>"
                f"<div style='font-size:0.78rem;color:#64748B;margin-top:2px'>{info['note']}</div>",
                unsafe_allow_html=True,
            )
            c2.markdown(
                f"<div style='font-size:0.7rem;color:#94A3B8'>Lãi suất / năm</div>"
                f"<div style='font-size:1.14rem;font-weight:700;color:#141ED2;font-variant-numeric:tabular-nums'>"
                f"{info['annual_rate_pct']:.2f}%</div>",
                unsafe_allow_html=True,
            )
            c3.markdown(
                f"<div style='font-size:0.7rem;color:#94A3B8'>Kỳ hạn tối đa</div>"
                f"<div style='font-size:0.94rem;font-weight:600;color:#0B122E;font-variant-numeric:tabular-nums'>"
                f"{info['max_term_months']} tháng</div>",
                unsafe_allow_html=True,
            )
            if c4.button("Tính thử →", key=f"rt_{key}", width="stretch"):
                st.session_state.calc_preset = key
                st.session_state.calc_rate = float(info["annual_rate_pct"])
                st.session_state.calc_type = info.get("calc_type", "declining_balance")
                st.session_state.calc_term = min(60, int(info["max_term_months"]))
                st.session_state.active_tab = "calculator"
                st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY
# ─────────────────────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="MB Bank · Trợ lý AI Nghiệp vụ",
        page_icon=str(LOGO_PATH) if LOGO_PATH.is_file() else "MB",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()
    st.markdown(LUXURY_CSS, unsafe_allow_html=True)

    render_sidebar()

    tab = st.session_state.active_tab
    active_sess = get_active_session()
    show_home_hero = (tab == "chat") and (not active_sess["messages"]) and (not st.session_state.pending_prompt)
    render_app_header(show_home_hero=show_home_hero)
    user_input = None
    if tab == "chat":
        user_input = st.chat_input(
            "Nhập câu hỏi nghiệp vụ MB Bank, số hiệu văn bản hoặc yêu cầu tính lãi vay..."
        )

    with st.container(key="mb_workspace_body"):
        if tab == "calculator":
            render_calculator_view()
        elif tab == "documents":
            render_documents_view()
        elif tab == "rates":
            render_rates_view()
        else:
            render_chat_view(user_input)


if __name__ == "__main__":
    main()
