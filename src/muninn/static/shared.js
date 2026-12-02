// Общие утилиты: запросы к API, бейджи, мини-рендер markdown. Без фреймворков.
"use strict";

const STATUS_RU = {
  queued: "в очереди",
  running: "обрабатывается",
  done: "готово",
  failed: "ошибка",
  canceling: "отменяется",
  canceled: "отменено",
};
const STAGE_RU = {
  decode: "декодирование",
  diarize: "диаризация",
  transcribe: "распознавание",
  render: "сборка транскрипта",
  summarize: "саммари",
};

function csrfToken() {
  const match = document.cookie.match(/(?:^|;\s*)muninn_csrf=([^;]+)/);
  return match ? decodeURIComponent(match[1]) : "";
}

async function api(path, options = {}) {
  const headers = options.body instanceof FormData ? {} : { "Content-Type": "application/json" };
  const method = (options.method || "GET").toUpperCase();
  // double-submit CSRF: токен из нек HttpOnly-куки кладём в заголовок на каждой записи
  if (method !== "GET" && method !== "HEAD") headers["X-CSRF-Token"] = csrfToken();
  const response = await fetch(path, { ...options, headers });
  if (response.status === 401 && path !== "/api/login") {
    location.href = "/login"; // сессия протухла посреди работы — не ломаем страницу, а на логин
  }
  const text = await response.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = { detail: text }; }
  if (!response.ok) {
    const detail = data && (data.detail ?? data.error);
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail || response.status));
  }
  return data;
}

/* Кто вошёл: рендерим в шапке «юзер · [выйти]», возвращаем объект me —
   по нему index.js решает, показывать ли панель настроек и бейдж «чужая». */
async function loadWhoami(box) {
  try {
    const me = await api("/api/me");
    box.replaceChildren(
      el("span", { class: "muted nowrap" }, me.username + (me.is_admin ? " · admin" : "")),
      el("button", { id: "logout", onclick: logout }, "выйти"),
    );
    return me;
  } catch (error) {
    return null;
  }
}

async function logout() {
  try { await api("/api/logout", { method: "POST" }); } catch (error) { /* сессии нет — всё равно уводим */ }
  location.href = "/login";
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "html") node.innerHTML = value;
    else if (value !== null && value !== undefined) node.setAttribute(key, value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined) continue;
    node.appendChild(typeof child === "object" ? child : document.createTextNode(String(child)));
  }
  return node;
}

function statusBadge(status) {
  const cls = { done: "ok", failed: "err", running: "warn", canceling: "warn" }[status] || "muted";
  return el("span", { class: `badge ${cls}` }, STATUS_RU[status] || status);
}

function progressBar(job) {
  const cls = job.status === "done" ? "done" : job.status === "failed" ? "failed" : "";
  const width = job.status === "done" ? 100 : Math.round((job.progress || 0) * 100);
  return el("div", { class: `bar ${cls}` }, el("span", { style: `width:${width}%` }));
}

function plural(n, one, few, many) {
  const mod10 = n % 10;
  const mod100 = n % 100;
  if (mod10 === 1 && mod100 !== 11) return one;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return few;
  return many;
}

function fmtDuration(seconds) {
  if (seconds === null || seconds === undefined) return "—";
  const total = Math.round(seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  return hours ? `${hours} ч ${minutes} мин` : `${minutes} мин`;
}

function fmtTime(iso) {
  if (!iso) return "—";
  const date = new Date(iso);
  return date.toLocaleString("ru-RU", { day: "2-digit", month: "2-digit",
                                        hour: "2-digit", minute: "2-digit" });
}

// Минимальный markdown: заголовки, списки, таблицы, жирный, курсив, код, цитаты.
function renderMarkdown(source) {
  const escape = (text) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const inline = (text) => escape(text)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
    .replace(/(^|[^*])\*([^*]+)\*/g, "$1<i>$2</i>");

  const lines = String(source || "").split("\n");
  const out = [];
  let list = null;
  let table = [];
  const closeList = () => { if (list) { out.push(`</${list}>`); list = null; } };
  const flushTable = () => {
    if (table.length === 0) return;
    const rows = table.filter((row) => !/^\|[\s\-:|]+\|$/.test(row));
    const cells = (row) => row.replace(/^\||\|$/g, "").split("|").map((c) => inline(c.trim()));
    const body = rows.slice(1).map((r) => `<tr>${cells(r).map((c) => `<td>${c}</td>`).join("")}</tr>`);
    out.push(`<table><thead><tr>${cells(rows[0]).map((c) => `<th>${c}</th>`).join("")}</tr></thead>`
             + `<tbody>${body.join("")}</tbody></table>`);
    table = [];
  };

  for (const raw of lines) {
    const line = raw.trimEnd();
    if (/^\s*\|/.test(line)) { closeList(); table.push(line.trim()); continue; }
    flushTable();
    if (!line.trim()) { closeList(); continue; }
    const heading = /^(#{1,4})\s+(.*)$/.exec(line);
    if (heading) {
      closeList();
      const level = heading[1].length;
      out.push(`<h${level}>${inline(heading[2])}</h${level}>`);
      continue;
    }
    if (/^(-{3,}|\*{3,})$/.test(line.trim())) { closeList(); out.push("<hr>"); continue; }
    if (/^>\s?/.test(line)) { closeList(); out.push(`<blockquote>${inline(line.replace(/^>\s?/, ""))}</blockquote>`); continue; }
    const bullet = /^[-*]\s+(.*)$/.exec(line);
    const numbered = /^\d+[.)]\s+(.*)$/.exec(line);
    if (bullet || numbered) {
      const kind = bullet ? "ul" : "ol";
      if (list !== kind) { closeList(); list = kind; out.push(`<${kind}>`); }
      out.push(`<li>${inline((bullet || numbered)[1])}</li>`);
      continue;
    }
    closeList();
    out.push(`<p>${inline(line)}</p>`);
  }
  closeList();
  flushTable();
  return out.join("\n");
}

function modelNote(status, available) {
  if (!status.gateway_configured) return " — гейтвей не настроен";
  if (!status.gateway_reachable) return " — гейтвей недоступен";
  return available ? "" : " — нет такой модели на гейтвее";
}

async function loadStatus(badges) {
  try {
    const status = await api("/api/status");
    badges.replaceChildren(
      el("span", { class: `badge ${status.worker_alive ? "ok" : "err"}` },
         status.worker_alive ? "воркер работает" : "воркер не отвечает"),
      el("span", { class: `badge ${status.gateway_configured && status.stt_available ? "ok" : "warn"}` },
         `STT: ${status.stt_model}${modelNote(status, status.stt_available)}`),
      el("span", { class: `badge ${status.summary_available ? "ok" : "warn"}` },
         `саммари: ${status.summary_model}${modelNote(status, status.summary_available)}`),
    );
    return status;
  } catch (error) {
    badges.replaceChildren(el("span", { class: "badge err" }, `API недоступен: ${error.message}`));
    return null;
  }
}
