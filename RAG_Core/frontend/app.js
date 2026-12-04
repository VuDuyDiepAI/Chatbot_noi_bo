/* ==========================================================================
   MB Bank AI Workplace — Client Application (Clean, Zero Emojis, Zero CDN)
   ========================================================================== */

(() => {
  "use strict";

  const STORAGE_SESSIONS = "mb_bank_sessions_v2";
  const DOC_API_BASE = "http://localhost:8022";

  const VIEW_TITLES = {
    chat: ["Trợ lý Nghiệp vụ AI", "Ngân hàng TMCP Quân đội · Hệ thống tra cứu & tư vấn nội bộ"],
    calculator: ["Tính lãi & Khoản vay", "Ước tính gốc, lãi từng kỳ theo chuẩn biểu lãi suất MB"],
    documents: ["Kho văn bản nội bộ", "Quản trị quy định, thông tư & trạng thái hiệu lực"],
    rates: ["Biểu lãi suất MB", "Danh mục lãi suất tín dụng & tiền gửi tham khảo"],
  };

  let sessions = loadSessions();
  let activeSessionId = null;
  let isStreaming = false;
  let currentAbortController = null;
  let lastCalcResult = null;
  let selectedUploadFile = null;

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function formatVnd(n) {
    return Math.round(Number(n) || 0).toLocaleString("vi-VN") + " VNĐ";
  }

  function fmtTime(ts) {
    return (ts ? new Date(ts) : new Date()).toLocaleTimeString("vi-VN", {
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function formatVnDate() {
    const days = ["Chủ Nhật", "Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy"];
    const d = new Date();
    const pad = (x) => String(x).padStart(2, "0");
    return `${days[d.getDay()]}, ${pad(d.getDate())}/${pad(d.getMonth() + 1)}/${d.getFullYear()}`;
  }

  function greetingByTime() {
    const h = new Date().getHours();
    if (h < 12) return "Chào buổi sáng,";
    if (h < 18) return "Chào buổi chiều,";
    return "Chào buổi tối,";
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function sanitizeUrl(url) {
    const t = String(url || "").trim();
    return /^(https?:\/\/|\/)/i.test(t) ? t : "#";
  }

  function showToast(msg, ms = 2500) {
    const el = $("#toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.remove("show"), ms);
  }

  // Safe Markdown Renderer
  function renderInlineMd(raw) {
    let s = escapeHtml(raw);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, url) => {
      return `<a href="${escapeHtml(sanitizeUrl(url))}" target="_blank" rel="noopener noreferrer">${label}</a>`;
    });
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*])\*([^*]+)\*(?!\*)/g, "$1<em>$2</em>");
    return s;
  }

  function renderMarkdown(md) {
    if (!md) return "";
    const lines = String(md).replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];
      if (line.trim().startsWith("```")) {
        const code = [];
        i++;
        while (i < lines.length && !lines[i].trim().startsWith("```")) {
          code.push(lines[i]);
          i++;
        }
        i++;
        out.push(`<pre><code>${escapeHtml(code.join("\n"))}</code></pre>`);
        continue;
      }

      if (
        line.trim().startsWith("|") &&
        i + 1 < lines.length &&
        /^\|[\s:|-]+\|$/.test(lines[i + 1].trim())
      ) {
        const parseRow = (r) => r.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
        const headers = parseRow(line);
        const aligns = parseRow(lines[i + 1]).map((sep) =>
          sep.startsWith(":") && sep.endsWith(":") ? "center" : sep.endsWith(":") ? "right" : "left"
        );
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().startsWith("|")) {
          rows.push(parseRow(lines[i]));
          i++;
        }
        const th = headers.map((h, idx) => `<th style="text-align:${aligns[idx] || "left"}">${renderInlineMd(h)}</th>`).join("");
        const tr = rows
          .map((r) => `<tr>${r.map((c, idx) => `<td style="text-align:${aligns[idx] || "left"}">${renderInlineMd(c)}</td>`).join("")}</tr>`)
          .join("");
        out.push(`<table><thead><tr>${th}</tr></thead><tbody>${tr}</tbody></table>`);
        continue;
      }

      const hm = line.match(/^(#{1,4})\s+(.+)$/);
      if (hm) {
        out.push(`<h${hm[1].length}>${renderInlineMd(hm[2])}</h${hm[1].length}>`);
        i++;
        continue;
      }

      if (line.trim().startsWith(">")) {
        const q = [];
        while (i < lines.length && lines[i].trim().startsWith(">")) {
          q.push(lines[i].trim().replace(/^>\s?/, ""));
          i++;
        }
        out.push(`<blockquote>${q.map(renderInlineMd).join("<br>")}</blockquote>`);
        continue;
      }

      if (/^\s*[-*•]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
          items.push(`<li>${renderInlineMd(lines[i].replace(/^\s*[-*•]\s+/, ""))}</li>`);
          i++;
        }
        out.push(`<ul>${items.join("")}</ul>`);
        continue;
      }

      if (/^\s*\d+[.)]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) {
          items.push(`<li>${renderInlineMd(lines[i].replace(/^\s*\d+[.)]\s+/, ""))}</li>`);
          i++;
        }
        out.push(`<ol>${items.join("")}</ol>`);
        continue;
      }

      if (!line.trim()) {
        i++;
        continue;
      }

      const p = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !lines[i].trim().startsWith("```") &&
        !lines[i].trim().startsWith("|") &&
        !lines[i].trim().startsWith(">") &&
        !/^#{1,4}\s+/.test(lines[i]) &&
        !/^\s*[-*•]\s+/.test(lines[i]) &&
        !/^\s*\d+[.)]\s+/.test(lines[i])
      ) {
        p.push(renderInlineMd(lines[i]));
        i++;
      }
      out.push(`<p>${p.join("<br>")}</p>`);
    }
    return out.join("");
  }

  // Sessions
  function loadSessions() {
    try {
      const raw = JSON.parse(localStorage.getItem(STORAGE_SESSIONS) || "[]");
      return Array.isArray(raw) ? raw : [];
    } catch {
      return [];
    }
  }

  function persistSessions() {
    try {
      localStorage.setItem(STORAGE_SESSIONS, JSON.stringify(sessions.slice(0, 30)));
    } catch {}
  }

  function getActiveSession() {
    return sessions.find((s) => s.id === activeSessionId) || sessions[0];
  }

  function createSession(render = true) {
    const sess = {
      id: "s_" + Date.now() + "_" + Math.random().toString(36).slice(2, 6),
      title: "Cuộc trò chuyện mới",
      createdAt: Date.now(),
      messages: [],
    };
    sessions.unshift(sess);
    activeSessionId = sess.id;
    persistSessions();
    if (render) {
      switchView("chat");
      renderSessionList();
      renderChatMessages();
      $("#chatInput").focus();
    }
    return sess;
  }

  function deleteSession(id, e) {
    if (e) e.stopPropagation();
    sessions = sessions.filter((s) => s.id !== id);
    if (!sessions.length) createSession(false);
    else if (activeSessionId === id) activeSessionId = sessions[0].id;
    persistSessions();
    renderSessionList();
    renderChatMessages();
  }

  if (sessions.length) activeSessionId = sessions[0].id;
  else createSession(false);

  let currentView = "chat";
  let ratesLoaded = false;

  function updateBannerState() {
    const sess = getActiveSession();
    const expand = currentView === "chat" && (!sess || sess.messages.length === 0) && !isStreaming;
    const shell = $("#mbBannerShell");
    if (shell) shell.classList.toggle("mb-banner-expanded", expand);
  }

  // Navigation
  function switchView(viewName) {
    currentView = viewName;
    $$(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === viewName));
    $$(".view-panel").forEach((p) => p.classList.toggle("active", p.id === `view-${viewName}`));
    const meta = VIEW_TITLES[viewName] || VIEW_TITLES.chat;
    $("#topbarTitle").textContent = meta[0];
    if ($("#topbarSubtitle")) $("#topbarSubtitle").textContent = meta[1];
    $("#exportChatBtn").style.display = viewName === "chat" ? "" : "none";
    $("#sidebar").classList.remove("open");
    $("#sidebarBackdrop").hidden = true;
    updateBannerState();
    if (viewName === "calculator" && !lastCalcResult) runCalculation();
    if (viewName === "documents") loadKbDocuments();
    if (viewName === "rates" && !ratesLoaded) loadReferenceRates();
  }

  function renderSessionList() {
    const list = $("#sessionList");
    list.innerHTML = "";
    sessions.forEach((sess) => {
      const el = document.createElement("div");
      el.className = `session-item${sess.id === activeSessionId ? " active" : ""}`;
      el.innerHTML = `
        <span class="session-title" title="${escapeHtml(sess.title)}">${escapeHtml(sess.title)}</span>
        <button class="session-del" aria-label="Xóa">×</button>
      `;
      el.addEventListener("click", () => {
        activeSessionId = sess.id;
        switchView("chat");
        renderSessionList();
        renderChatMessages();
      });
      el.querySelector(".session-del").addEventListener("click", (ev) => deleteSession(sess.id, ev));
      list.appendChild(el);
    });
  }

  function buildReferencesHtml(refs) {
    if (!refs || !refs.length) return "";
    const seen = new Set();
    const rows = [];
    const typeLabels = { DOCUMENT: "VĂN BẢN", FAQ: "FAQ", TOOL: "CÔNG CỤ", SUPPORT: "HỖ TRỢ" };
    const statusMap = {
      active: { text: "Còn hiệu lực", cls: "status-active" },
      amended: { text: "Đã sửa đổi", cls: "status-amended" },
      expired: { text: "Hết hiệu lực", cls: "status-expired" },
    };

    for (const ref of refs) {
      const key = ref.document_id || ref.filename || ref.description;
      if (!key || seen.has(key)) continue;
      seen.add(key);

      const badge = typeLabels[ref.type] || ref.type || "NGUỒN";
      const name = String(ref.filename || ref.description || ref.document_id || "Tài liệu")
        .split("/").pop().replace(/\.(pdf|docx?|xlsx?|txt)$/i, "").replace(/[_]+/g, " ");
      const code = ref.doc_number ? `<span class="ref-doc-code">${escapeHtml(ref.doc_number)}</span>` : "";
      const stObj = statusMap[(ref.effective_status || "").toLowerCase()];
      const stHtml = stObj ? `<span class="ref-status-pill ${stObj.cls}">${stObj.text}</span>` : "";
      const link = ref.url ? `<a class="ref-link-btn" href="${escapeHtml(sanitizeUrl(ref.url))}" target="_blank">Mở tài liệu</a>` : "";

      rows.push(`
        <div class="ref-row">
          <div class="ref-main">
            <span class="ref-type-badge">${escapeHtml(badge)}</span>
            ${code}
            <strong>${escapeHtml(name.slice(0, 75))}</strong>
            ${stHtml}
          </div>
          ${link}
        </div>
      `);
    }
    if (!rows.length) return "";
    return `<div class="refs-tray"><div class="refs-title">Tài liệu căn cứ (${rows.length})</div><div class="refs-list">${rows.join("")}</div></div>`;
  }

  function createMessageNode(msg, live = false) {
    const row = document.createElement("div");
    row.className = `msg-row ${msg.role}`;
    if (msg.role === "user") {
      row.innerHTML = `<div class="user-bubble">${escapeHtml(msg.content)}</div><div class="msg-meta">${fmtTime(msg.ts)}</div>`;
      return row;
    }

    const elapsed = msg.elapsedSec ? ` · ${msg.elapsedSec}s` : "";
    const body = live && !msg.content
      ? `<span style="color:#64748B;font-style:italic">Đang đối chiếu kho văn bản nội bộ MB &amp; tổng hợp phản hồi...</span>`
      : renderMarkdown(msg.content);
    row.innerHTML = `
      <article class="assistant-card">
        <div class="assistant-card-header">
          <div class="assistant-identity">
            <span class="assistant-name">Trợ lý AI MB Bank</span>
            <span class="assistant-time">${fmtTime(msg.ts)}${elapsed}</span>
          </div>
          <button class="copy-btn" type="button">Sao chép</button>
        </div>
        <div class="assistant-body">${body}</div>
        ${buildReferencesHtml(msg.refs)}
      </article>
    `;
    row.querySelector(".copy-btn").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(msg.content || "");
        showToast("Đã sao chép nội dung");
      } catch {}
    });
    return row;
  }

  function scrollToBottom(force = false) {
    const area = $("#chatScrollArea");
    if (force || area.scrollHeight - area.scrollTop - area.clientHeight < 140) {
      area.scrollTop = area.scrollHeight;
    }
  }

  function renderChatMessages() {
    const sess = getActiveSession();
    const list = $("#messagesList");
    const welcome = $("#welcomeState");
    updateBannerState();
    if (!sess || !sess.messages.length) {
      welcome.style.display = "";
      list.innerHTML = "";
      return;
    }
    welcome.style.display = "none";
    list.innerHTML = "";
    sess.messages.forEach((m) => list.appendChild(createMessageNode(m, false)));
    scrollToBottom(true);
  }

  async function sendChatMessage(raw) {
    const question = (raw || "").trim();
    if (!question || isStreaming) return;

    const sess = getActiveSession();
    if (sess.messages.length === 0) {
      sess.title = question.length > 40 ? question.slice(0, 40) + "…" : question;
      renderSessionList();
    }

    const userMsg = { role: "user", content: question, ts: Date.now() };
    const botMsg = { role: "assistant", content: "", refs: [], ts: Date.now(), elapsedSec: null };
    sess.messages.push(userMsg, botMsg);
    persistSessions();

    $("#welcomeState").style.display = "none";
    updateBannerState();
    const list = $("#messagesList");
    list.appendChild(createMessageNode(userMsg, false));
    const liveNode = createMessageNode(botMsg, true);
    list.appendChild(liveNode);
    scrollToBottom(true);

    const apiHistory = sess.messages.slice(-21, -1).map((m) => ({ role: m.role, content: m.content }));
    isStreaming = true;
    currentAbortController = new AbortController();
    $("#sendBtn").disabled = true;
    $("#stopStreamBtn").hidden = false;

    const t0 = performance.now();
    const bodyEl = liveNode.querySelector(".assistant-body");
    const timeEl = liveNode.querySelector(".assistant-time");

    try {
      const resp = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, history: apiHistory, stream: true }),
        signal: currentAbortController.signal,
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buf = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith("data: ")) continue;
          let payload;
          try { payload = JSON.parse(line.slice(6)); } catch { continue; }
          if (payload.type === "chunk" && payload.content) {
            botMsg.content += payload.content;
            bodyEl.innerHTML = renderMarkdown(botMsg.content);
            scrollToBottom(false);
          } else if (payload.type === "references") {
            botMsg.refs = payload.references || [];
          } else if (payload.type === "error") {
            botMsg.content += `\n\n> ${payload.content || "Đã xảy ra lỗi."}`;
          }
        }
      }
    } catch (err) {
      botMsg.content = err.name === "AbortError"
        ? (botMsg.content || "") + "\n\n*(Đã dừng theo yêu cầu)*"
        : `> Không thể kết nối máy chủ xử lý (${err.message}).`;
    } finally {
      const sec = ((performance.now() - t0) / 1000).toFixed(1);
      botMsg.elapsedSec = sec;
      bodyEl.innerHTML = renderMarkdown(botMsg.content || "Không có phản hồi.");
      timeEl.textContent = `${fmtTime(botMsg.ts)} · ${sec}s`;
      const refsHtml = buildReferencesHtml(botMsg.refs);
      if (refsHtml) liveNode.querySelector(".assistant-card").insertAdjacentHTML("beforeend", refsHtml);

      isStreaming = false;
      currentAbortController = null;
      $("#sendBtn").disabled = false;
      $("#stopStreamBtn").hidden = true;
      persistSessions();
      scrollToBottom(true);
    }
  }

  function exportActiveSession() {
    const sess = getActiveSession();
    if (!sess || !sess.messages.length) return showToast("Chưa có nội dung để xuất");
    const lines = [`# Biên bản Tra cứu MB Bank — ${sess.title}`, ""];
    sess.messages.forEach((m) => {
      lines.push(m.role === "user" ? "## Câu hỏi" : "## Trợ lý AI MB Bank", "", m.content || "", "", "---", "");
    });
    const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `mb_bien_ban_${Date.now()}.md`;
    a.click();
    URL.revokeObjectURL(a.href);
    showToast("Đã xuất biên bản tra cứu");
  }

  // Calculator
  async function runCalculation() {
    const calcType = $("#calcType").value;
    const principal = Number($("#calcPrincipal").value);
    const annualRate = Number($("#calcRate").value);
    const termMonths = Number($("#calcTerm").value);
    const compoundMonthly = $("#calcCompound").checked;
    if (!principal || principal <= 0 || annualRate < 0 || !termMonths) return;

    try {
      const resp = await fetch("/api/calculate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          calc_type: calcType,
          principal,
          annual_rate_pct: annualRate,
          term_months: termMonths,
          compound_monthly: compoundMonthly,
        }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      renderCalculationResult(data.result);
    } catch (err) {
      showToast(`Lỗi tính toán: ${err.message}`);
    }
  }

  function renderCalculationResult(res) {
    lastCalcResult = res;
    if ($("#calcPrincipalWords") && res.principal_words) {
      $("#calcPrincipalWords").innerHTML = `${escapeHtml(formatVnd(res.principal))} · <span style="font-weight:500;color:#475569">${escapeHtml(res.principal_words)}</span>`;
    }
    const method = res.method;
    const monthlyRate = (res.annual_rate_pct / 12).toFixed(3);

    if (method === "declining_balance") {
      $("#kpiPrimaryLabel").textContent = "Kỳ đầu tiên (cao nhất)";
      $("#kpiPrimaryVal").textContent = formatVnd(res.first_month_payment);
      $("#kpiPrimarySub").textContent = `Gốc đều ${formatVnd(res.monthly_principal)}/tháng`;
      $("#kpiSecondaryLabel").textContent = "Kỳ cuối cùng (thấp nhất)";
      $("#kpiSecondaryVal").textContent = formatVnd(res.last_month_payment);
      $("#kpiSecondarySub").textContent = `Kỳ hạn ${res.term_months} tháng`;
      $("#kpiTotalVal").textContent = formatVnd(res.total_payment);
    } else if (method === "annuity") {
      $("#kpiPrimaryLabel").textContent = "Trả góp cố định / tháng";
      $("#kpiPrimaryVal").textContent = formatVnd(res.monthly_payment);
      $("#kpiPrimarySub").textContent = "Đều nhau suốt kỳ hạn";
      $("#kpiSecondaryLabel").textContent = "Kỳ cuối cùng";
      $("#kpiSecondaryVal").textContent = formatVnd(res.last_month_payment);
      $("#kpiSecondarySub").textContent = `Kỳ hạn ${res.term_months} tháng`;
      $("#kpiTotalVal").textContent = formatVnd(res.total_payment);
    } else if (method === "simple_interest") {
      $("#kpiPrimaryLabel").textContent = "Tiền lãi bình quân / tháng";
      $("#kpiPrimaryVal").textContent = formatVnd(res.monthly_interest);
      $("#kpiPrimarySub").textContent = "Gốc giữ nguyên trong kỳ";
      $("#kpiSecondaryLabel").textContent = "Kỳ hạn áp dụng";
      $("#kpiSecondaryVal").textContent = res.period_description;
      $("#kpiSecondarySub").textContent = "Tính lãi đơn";
      $("#kpiTotalVal").textContent = formatVnd(res.total_payment);
    } else {
      $("#kpiPrimaryLabel").textContent = "Tổng nhận khi đáo hạn";
      $("#kpiPrimaryVal").textContent = formatVnd(res.final_amount);
      $("#kpiPrimarySub").textContent = res.method_label;
      $("#kpiSecondaryLabel").textContent = "Số tiền gửi ban đầu";
      $("#kpiSecondaryVal").textContent = formatVnd(res.principal);
      $("#kpiSecondarySub").textContent = `Kỳ hạn ${res.term_months} tháng`;
      $("#kpiTotalVal").textContent = formatVnd(res.final_amount);
    }

    $("#kpiInterestVal").textContent = formatVnd(res.total_interest);
    $("#kpiInterestSub").textContent = `Quy đổi ${monthlyRate}%/tháng`;

    const total = Math.max(1, res.principal + res.total_interest);
    const pPct = (res.principal / total) * 100;
    const iPct = 100 - pPct;
    $("#ratioPrincipalBar").style.width = `${pPct.toFixed(1)}%`;
    $("#ratioInterestBar").style.width = `${iPct.toFixed(1)}%`;
    $("#ratioLegend").textContent = `Gốc ${pPct.toFixed(1)}% · Lãi ${iPct.toFixed(1)}%`;

    const schedule = res.schedule || [];
    const card = $("#scheduleCard");
    if (schedule.length) {
      card.style.display = "";
      $("#exportCsvBtn").disabled = false;
      $("#scheduleCountBadge").textContent = `${schedule.length} kỳ`;
      $("#scheduleTableBody").innerHTML = schedule
        .map(
          (r) => `<tr>
            <td>Tháng ${r.month}</td>
            <td class="num">${formatVnd(r.principal_pay)}</td>
            <td class="num">${formatVnd(r.interest_pay)}</td>
            <td class="num"><strong>${formatVnd(r.total_pay)}</strong></td>
            <td class="num">${formatVnd(r.remaining_balance)}</td>
          </tr>`
        ).join("");
    } else {
      card.style.display = "none";
      $("#exportCsvBtn").disabled = true;
    }
  }

  function exportScheduleCsv() {
    if (!lastCalcResult || !lastCalcResult.schedule) return;
    const header = ["Ky", "Tien_goc_VND", "Tien_lai_VND", "Tong_phai_tra_VND", "Du_no_con_lai_VND"];
    const rows = lastCalcResult.schedule.map((r) => [`Thang ${r.month}`, r.principal_pay, r.interest_pay, r.total_pay, r.remaining_balance]);
    const csv = "\uFEFF" + [header, ...rows].map((r) => r.join(",")).join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    a.download = `mb_lich_tra_no_${lastCalcResult.term_months}thang.csv`;
    a.click();
    showToast("Đã xuất file CSV");
  }

  // Document Center & MB Reference Rates
  function setBanner(sel, ok, text) {
    const el = $(sel);
    el.hidden = false;
    el.className = `result-banner ${ok ? "ok" : "err"}`;
    el.textContent = text;
  }

  async function loadKbDocuments() {
    const tbody = $("#kbDocsTableBody");
    const badge = $("#kbDocsSummaryBadge");
    if (!tbody) return;
    try {
      const resp = await fetch("/api/local-kb/documents");
      const data = await resp.json();
      const docs = data.documents || [];
      const activeCnt = docs.filter((d) => (d.effective_status || "active") === "active").length;
      const expCnt = docs.filter((d) => d.effective_status === "expired").length;
      if (badge) badge.textContent = `${docs.length} văn bản · ${activeCnt} còn hiệu lực · ${expCnt} hết hiệu lực`;

      const statusLabels = {
        active: '<span class="ref-status-pill status-active">Còn hiệu lực</span>',
        amended: '<span class="ref-status-pill status-amended">Đã sửa đổi</span>',
        draft: '<span class="ref-status-pill">Dự thảo</span>',
        expired: '<span class="ref-status-pill status-expired">Hết hiệu lực</span>',
      };
      tbody.innerHTML = docs.map((d) => `
        <tr>
          <td class="mono-num"><strong>${escapeHtml(d.doc_number || "—")}</strong></td>
          <td>${escapeHtml(d.filename || d.document_id)}</td>
          <td class="mono-num"><code>${escapeHtml(d.document_id)}</code></td>
          <td class="mono-num">${escapeHtml(d.effective_date || "—")}</td>
          <td>${statusLabels[d.effective_status || "active"] || escapeHtml(d.effective_status)}</td>
          <td class="num"><button type="button" class="btn-outline btn-sm pick-doc-btn" data-docid="${escapeHtml(d.document_id)}">Chọn sửa</button></td>
        </tr>
      `).join("");

      tbody.querySelectorAll(".pick-doc-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          $("#statusDocId").value = btn.dataset.docid;
          $("#statusDocId").focus();
          showToast(`Đã chọn ${btn.dataset.docid}`);
        });
      });
    } catch {
      if (badge) badge.textContent = "Chưa tải được danh mục";
    }
  }

  async function loadReferenceRates() {
    const box = $("#ratesListContainer");
    if (!box) return;
    try {
      const resp = await fetch("/api/rates");
      const data = await resp.json();
      const programs = data.programs || {};
      ratesLoaded = true;
      box.innerHTML = Object.entries(programs).map(([key, info]) => `
        <div class="rate-row-card">
          <div>
            <div class="rate-row-cat">${escapeHtml(info.category || "SẢN PHẨM MB")}</div>
            <div class="rate-row-name">${escapeHtml(info.name)}</div>
            <div class="rate-row-note">${escapeHtml(info.note || "")}</div>
          </div>
          <div>
            <div class="kpi-label">Lãi suất / năm</div>
            <div class="rate-row-val">${Number(info.annual_rate_pct).toFixed(2)}%</div>
          </div>
          <div>
            <div class="kpi-label">Kỳ hạn tối đa</div>
            <div style="font-weight:600" class="mono-num">${escapeHtml(info.max_term_months)} tháng</div>
          </div>
          <div>
            <button type="button" class="btn-outline btn-sm try-rate-btn"
              data-rate="${escapeHtml(info.annual_rate_pct)}"
              data-term="${Math.min(60, Number(info.max_term_months) || 60)}"
              data-type="${escapeHtml(info.calc_type || "declining_balance")}">Tính thử →</button>
          </div>
        </div>
      `).join("");

      box.querySelectorAll(".try-rate-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          $("#calcRate").value = btn.dataset.rate;
          $("#calcTerm").value = btn.dataset.term;
          $("#calcType").value = btn.dataset.type;
          $("#savingsCompoundWrap").hidden = $("#calcType").value !== "savings";
          switchView("calculator");
          runCalculation();
        });
      });
    } catch {
      box.innerHTML = '<div class="card">Không tải được biểu lãi suất tham khảo.</div>';
    }
  }

  async function handleDocumentUpload(e) {
    e.preventDefault();
    if (!selectedUploadFile) return showToast("Vui lòng chọn file tài liệu");
    const btn = $("#uploadDocBtn");
    btn.disabled = true;
    btn.textContent = "Đang xử lý…";
    const fd = new FormData();
    fd.append("file", selectedUploadFile);
    if ($("#metaDocId").value.trim()) fd.append("document_id", $("#metaDocId").value.trim());
    if ($("#metaDocNumber").value.trim()) fd.append("doc_number", $("#metaDocNumber").value.trim());
    if ($("#metaEffectiveDate").value) fd.append("effective_date", $("#metaEffectiveDate").value);
    fd.append("effective_status", $("#metaStatus").value);
    if ($("#metaReplacesId").value.trim()) fd.append("replaces_doc_id", $("#metaReplacesId").value.trim());
    try {
      let resp;
      try {
        resp = await fetch(`${DOC_API_BASE}/api/v1/process-document`, { method: "POST", body: fd });
      } catch {
        resp = await fetch("/api/local-kb/upload", { method: "POST", body: fd });
      }
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      setBanner("#uploadResultBox", true, `Đã lưu tài liệu ${data.document_info.document_id}.`);
      fetch("/hybrid-index/refresh", { method: "POST" }).catch(() => {});
      loadKbDocuments();
    } catch (err) {
      setBanner("#uploadResultBox", false, `Không thể nạp tài liệu: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "Xử lý & lưu vào kho tri thức";
    }
  }

  async function handleStatusUpdate(e) {
    e.preventDefault();
    const docId = $("#statusDocId").value.trim();
    if (!docId) return;
    const payload = { effective_status: $("#newEffectiveStatus").value };
    if ($("#newEffectiveDate").value) payload.effective_date = $("#newEffectiveDate").value;
    try {
      let resp;
      try {
        resp = await fetch(`${DOC_API_BASE}/api/v1/document/status/${encodeURIComponent(docId)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
      } catch {
        resp = await fetch(`/api/local-kb/status/${encodeURIComponent(docId)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
      }
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      setBanner("#statusResultBox", !data.warning, data.warning || `Đã cập nhật trạng thái cho ${docId}.`);
      loadKbDocuments();
    } catch (err) {
      setBanner("#statusResultBox", false, `Lỗi cập nhật: ${err.message}`);
    }
  }

  async function handleAddFaq(e) {
    e.preventDefault();
    const question = $("#faqQuestion").value.trim();
    const answer = $("#faqAnswer").value.trim();
    if (!question || !answer) return;
    try {
      let resp;
      try {
        resp = await fetch(`${DOC_API_BASE}/api/v1/faq/add`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, answer }),
        });
      } catch {
        resp = await fetch("/api/local-kb/faq", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, answer }),
        });
      }
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      setBanner("#faqResultBox", true, `Đã lưu FAQ (${data.faq_id}).`);
      $("#faqQuestion").value = "";
      $("#faqAnswer").value = "";
    } catch (err) {
      setBanner("#faqResultBox", false, `Lỗi lưu FAQ: ${err.message}`);
    }
  }

  function bindEvents() {
    $$(".nav-item").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));
    $("#menuToggleBtn").addEventListener("click", () => {
      $("#sidebar").classList.add("open");
      $("#sidebarBackdrop").hidden = false;
    });
    $("#closeSidebarBtn").addEventListener("click", () => {
      $("#sidebar").classList.remove("open");
      $("#sidebarBackdrop").hidden = true;
    });
    $("#sidebarBackdrop").addEventListener("click", () => {
      $("#sidebar").classList.remove("open");
      $("#sidebarBackdrop").hidden = true;
    });

    $("#newSessionBtn").addEventListener("click", () => createSession(true));
    $("#clearAllSessionsBtn").addEventListener("click", () => {
      sessions = [];
      createSession(true);
      showToast("Đã xóa lịch sử");
    });
    $("#exportChatBtn").addEventListener("click", exportActiveSession);

    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        createSession(true);
      }
    });

    $$(".action-card").forEach((c) =>
      c.addEventListener("click", () => {
        if (c.dataset.openCalc === "true") {
          $("#calcPrincipal").value = "500000000";
          $("#calcRate").value = "6.5";
          $("#calcTerm").value = "60";
          $("#calcType").value = "declining_balance";
          switchView("calculator");
          runCalculation();
        } else {
          sendChatMessage(c.dataset.prompt);
        }
      })
    );

    const input = $("#chatInput");
    input.addEventListener("input", () => {
      input.style.height = "auto";
      input.style.height = Math.min(input.scrollHeight, 160) + "px";
    });
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        const v = input.value;
        input.value = "";
        input.style.height = "auto";
        sendChatMessage(v);
      }
    });
    $("#sendBtn").addEventListener("click", () => {
      const v = input.value;
      input.value = "";
      input.style.height = "auto";
      sendChatMessage(v);
    });
    $("#stopStreamBtn").addEventListener("click", () => {
      if (currentAbortController) currentAbortController.abort();
    });

    $("#calcType").addEventListener("change", () => {
      $("#savingsCompoundWrap").hidden = $("#calcType").value !== "savings";
      runCalculation();
    });
    $("#runCalcBtn").addEventListener("click", runCalculation);
    ["#calcPrincipal", "#calcRate", "#calcTerm", "#calcCompound"].forEach((s) => $(s).addEventListener("change", runCalculation));
    $$(".amt-chip").forEach((c) => c.addEventListener("click", () => { $("#calcPrincipal").value = c.dataset.amt; runCalculation(); }));
    $$(".preset-chip").forEach((c) =>
      c.addEventListener("click", () => {
        $$(".preset-chip").forEach((x) => x.classList.remove("active"));
        c.classList.add("active");
        $("#calcRate").value = c.dataset.rate;
        $("#calcTerm").value = c.dataset.term;
        if (c.dataset.type) $("#calcType").value = c.dataset.type;
        $("#savingsCompoundWrap").hidden = $("#calcType").value !== "savings";
        runCalculation();
      })
    );
    $("#exportCsvBtn").addEventListener("click", exportScheduleCsv);
    $("#askAiCalcBtn").addEventListener("click", () => {
      const p = Number($("#calcPrincipal").value) / 1_000_000;
      const r = $("#calcRate").value;
      const t = $("#calcTerm").value;
      switchView("chat");
      sendChatMessage(`Tôi đang tính khoản vay tại MB Bank số tiền ${p} triệu đồng, lãi suất ${r}%/năm trong ${t} tháng. Hãy cho biết điều kiện và hồ sơ vay vốn theo quy định hiện hành?`);
    });

    const dz = $("#dropzone");
    const fi = $("#docFileInput");
    dz.addEventListener("click", () => fi.click());
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      if (e.dataTransfer.files[0]) {
        selectedUploadFile = e.dataTransfer.files[0];
        $("#dropzoneTitle").textContent = `Đã chọn: ${selectedUploadFile.name}`;
      }
    });
    fi.addEventListener("change", () => {
      if (fi.files[0]) {
        selectedUploadFile = fi.files[0];
        $("#dropzoneTitle").textContent = `Đã chọn: ${selectedUploadFile.name}`;
      }
    });
    $("#uploadDocForm").addEventListener("submit", handleDocumentUpload);
    $("#updateStatusForm").addEventListener("submit", handleStatusUpdate);
    $("#addFaqForm").addEventListener("submit", handleAddFaq);
    $("#refreshBm25Btn").addEventListener("click", async () => {
      try {
        await fetch("/hybrid-index/refresh", { method: "POST" });
        showToast("Đã đồng bộ lại chỉ mục tìm kiếm");
      } catch {
        showToast("Không thể đồng bộ chỉ mục");
      }
    });
  }

  $("#topbarDate").textContent = formatVnDate();
  $("#welcomeGreeting").textContent = greetingByTime();
  renderSessionList();
  renderChatMessages();
  bindEvents();
})();
