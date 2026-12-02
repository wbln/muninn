"use strict";

const JOB_ID = location.pathname.split("/").filter(Boolean).pop();
const badges = document.getElementById("badges");
const whoamiBox = document.getElementById("whoami");
const titleInput = document.getElementById("title");
const descInput = document.getElementById("description");
const metaBox = document.getElementById("meta");
const actionsBox = document.getElementById("actions");
const errorBox = document.getElementById("error");
const stagesBox = document.getElementById("stages");
const stagesHint = document.getElementById("stages-hint");
const speakersPanel = document.getElementById("speakers-panel");
const speakersBox = document.getElementById("speakers");
const transcriptPanel = document.getElementById("transcript-panel");
const transcriptBox = document.getElementById("transcript");
const transcriptCount = document.getElementById("transcript-count");
const transcriptHead = document.getElementById("transcript-head");
const transcriptToggle = document.getElementById("toggle-transcript");
const transcriptBody = document.getElementById("transcript-body");
const transcriptCollapsed = document.getElementById("transcript-collapsed");
const summaryPanel = document.getElementById("summary-panel");
const summaryBox = document.getElementById("summary");

let timer = null;
let current = null;

/* Транскрипт сворачивается по клику на весь заголовок. Состояние — одно на все
   задачи (это привычка владельца, а не свойство записи), при первом визите
   транскрипт развёрнут. */
const COLLAPSE_KEY = "muninn.transcript.collapsed";

function isCollapsed() {
  try { return localStorage.getItem(COLLAPSE_KEY) === "1"; } catch (error) { return false; }
}

function applyCollapse() {
  const collapsed = isCollapsed();
  transcriptBody.hidden = collapsed;
  transcriptCollapsed.hidden = !collapsed;
  transcriptToggle.textContent = collapsed ? "▸" : "▾";
  transcriptToggle.setAttribute("aria-expanded", collapsed ? "false" : "true");
}

transcriptHead.addEventListener("click", () => {
  try { localStorage.setItem(COLLAPSE_KEY, isCollapsed() ? "0" : "1"); } catch (error) { /* приватный режим */ }
  applyCollapse();
});
applyCollapse();

titleInput.addEventListener("change", async () => {
  const title = titleInput.value.trim();
  if (!title || !current || title === current.job.title) return;
  try {
    await api(`/api/jobs/${JOB_ID}`, { method: "PATCH", body: JSON.stringify({ title }) });
    refresh();
  } catch (error) { alert(error.message); }
});

document.getElementById("save-description").addEventListener("click", async () => {
  try {
    await api(`/api/jobs/${JOB_ID}`,
              { method: "PUT", body: JSON.stringify({ description: descInput.value.trim() }) });
    refresh();
  } catch (error) { alert(error.message); }
});

async function saveNames() {
  const inputs = speakersBox.querySelectorAll("input[data-number]");
  const speakers = Array.from(inputs).map((input) => ({
    number: Number(input.dataset.number), name: input.value.trim() || null,
  }));
  try {
    await api(`/api/jobs/${JOB_ID}/speakers`, { method: "PUT", body: JSON.stringify({ speakers }) });
    refresh();
  } catch (error) { alert(error.message); }
}
document.getElementById("save-names").addEventListener("click", saveNames);

function renderMeta(data) {
  const job = data.job;
  metaBox.replaceChildren(
    statusBadge(job.status),
    el("span", { class: "muted meta-file" }, `файл: ${job.filename}`),
    el("span", { class: "muted nowrap" }, `длительность: ${fmtDuration(job.duration_s)}`),
    el("span", { class: "muted nowrap" }, `создана: ${fmtTime(job.created_at)}`),
    job.finished_at ? el("span", { class: "muted nowrap" }, `готова: ${fmtTime(job.finished_at)}`) : null,
  );
  errorBox.textContent = job.error ? `Ошибка: ${job.error}` : "";
  if (document.activeElement !== titleInput) titleInput.value = job.title;
  // описание не затираем, пока пользователь его набирает (polling не должен мешать)
  if (document.activeElement !== descInput) descInput.value = job.description || "";

  actionsBox.replaceChildren();
  if (job.status === "running" || job.status === "queued") {
    actionsBox.append(el("button", {
      class: "danger", onclick: () => act(`/api/jobs/${JOB_ID}/cancel`),
    }, "отменить"));
  }
  if (job.status !== "running") {
    actionsBox.append(el("button", {
      onclick: () => act(`/api/jobs/${JOB_ID}/retry`, {}),
    }, "перезапустить всё"));
    actionsBox.append(el("button", {
      class: "danger",
      onclick: async () => {
        if (!confirm("Удалить задачу и все артефакты?")) return;
        await api(`/api/jobs/${JOB_ID}`, { method: "DELETE" });
        location.href = "/";
      },
    }, "удалить"));
  }
}

async function act(path, body = null) {
  try {
    await api(path, { method: "POST", body: body === null ? undefined : JSON.stringify(body) });
    refresh();
  } catch (error) { alert(error.message); }
}

function renderStages(data) {
  stagesBox.replaceChildren(...data.stages.map((stage) => {
    const cls = ["stage", stage.status].filter(Boolean).join(" ");
    const label = STAGE_RU[stage.name] || stage.name;
    const children = [el("span", {}, label), el("span", { class: "muted" }, stage.status)];
    if (stage.status === "failed" || (stage.status === "done" && data.job.status === "done")) {
      children.push(el("button", {
        title: `перезапустить со стадии «${label}»`,
        onclick: () => act(`/api/jobs/${JOB_ID}/retry`, { stage: stage.name }),
      }, "↻"));
    }
    return el("div", { class: cls }, ...children);
  }));
  stagesHint.textContent = data.job.stage && data.job.status === "running"
    ? `сейчас: ${STAGE_RU[data.job.stage] || data.job.stage} · ${Math.round((data.job.progress || 0) * 100)}%`
    : "";
}

/* Секция спикеров переживает polling: таблица собирается один раз на набор
   спикеров, дальше опрос статуса обновляет только не-редактируемые ячейки и
   контролы. <input> получает серверное имя лишь когда поле не в фокусе и в нём
   нет несохранённого черновика (значение совпадает с последним серверным).
   При смене структуры (пересчёт числа спикеров) черновики, фокус и позиция
   курсора сохраняются и возвращаются — прерванный набор не теряется. */

let speakersStructure = null;   // набор номеров спикеров, для которых собран DOM
let serverNames = new Map();    // number -> имя, как оно выглядит на сервере

function speakerDrafts() {
  const drafts = new Map();
  for (const input of speakersBox.querySelectorAll("input[data-number]")) {
    const number = Number(input.dataset.number);
    if (input.value !== (serverNames.get(number) ?? "")) drafts.set(number, input.value);
  }
  return drafts;
}

function focusSnapshot() {
  const active = document.activeElement;
  if (!active || active.tagName !== "INPUT" || !speakersBox.contains(active)
      || !active.dataset.number) return null;
  return { number: Number(active.dataset.number),
           start: active.selectionStart, end: active.selectionEnd };
}

async function applySpeakerCount(delta) {
  if (!current) return;
  const job = current.job;
  const auto = job.n_speakers === null || job.n_speakers === undefined;
  const shown = auto ? current.speakers.length : job.n_speakers;
  const max = Math.min(current.max_speakers || 16, 16);
  const count = delta === null ? null : shown + delta;
  if (count !== null && (count < 1 || count > max)) {
    alert(`Спикеров может быть от 1 до ${max}`);
    return;
  }
  try {
    await api(`/api/jobs/${JOB_ID}/speakers/count`,
              { method: "PUT", body: JSON.stringify({ n_speakers: count }) });
    refresh();
  } catch (error) { alert(error.message); }
}

function buildSpeakersTable(data) {
  speakersBox.replaceChildren(
    el("div", { class: "speaker-controls" },
      el("span", { class: "nowrap", id: "speaker-count" }),
      el("button", { id: "speaker-minus", onclick: () => applySpeakerCount(-1) }, "−"),
      el("button", { id: "speaker-plus", onclick: () => applySpeakerCount(1) }, "+"),
      el("button", { id: "speaker-auto", onclick: () => applySpeakerCount(null) }, "авто"),
      el("span", { class: "muted nowrap", id: "speaker-hint" })),
    el("div", { class: "table-wrap" },
      el("table", {},
        el("thead", {}, el("tr", {},
          ...[
            ["номер", "col-num"], ["имя", "col-name"], ["минут речи", "col-minutes"],
            ["реплик", "col-turns"], ["медианная F0", "col-f0"], ["пол по F0", "col-gender"],
          ].map(([title, cls]) => el("th", { class: cls }, title)))),
        el("tbody", {}, data.speakers.map((speaker) => el("tr", { "data-number": String(speaker.number) },
          el("td", { class: "col-num" }, `Спикер ${speaker.number}`),
          el("td", { class: "col-name" },
             el("input", { type: "text", "data-number": String(speaker.number),
                           value: "", placeholder: "имя" })),
          el("td", { class: "muted col-minutes" }),
          el("td", { class: "muted col-turns" }),
          el("td", { class: "muted col-f0" }),
          el("td", { class: "muted col-gender" }))))))
  );
}

function updateSpeakerControls(data) {
  const job = data.job;
  const auto = job.n_speakers === null || job.n_speakers === undefined;
  const shown = auto ? data.speakers.length : job.n_speakers;
  const max = Math.min(data.max_speakers || 16, 16);
  const busy = ["queued", "running", "canceling"].includes(job.status);
  document.getElementById("speaker-count").textContent = `Спикеров: ${shown}${auto ? " (авто)" : ""}`;
  document.getElementById("speaker-minus").disabled = busy || shown <= 1;
  document.getElementById("speaker-plus").disabled = busy || shown >= max;
  document.getElementById("speaker-auto").disabled = busy || auto;
  document.getElementById("speaker-hint").textContent =
    busy ? "пересчитываю…" : `максимум ${max} по числу голосовых сегментов`;
}

function updateSpeakerRows(data) {
  for (const speaker of data.speakers) {
    const row = speakersBox.querySelector(`tbody tr[data-number="${speaker.number}"]`);
    if (!row) continue;
    const cells = row.querySelectorAll("td");
    cells[2].textContent = `${speaker.minutes.toFixed(1)} мин`;
    cells[3].textContent = `${speaker.segments} реплик`;
    cells[4].textContent = speaker.f0 ? `${Math.round(speaker.f0)} Гц` : "—";
    cells[5].textContent = { F: "женский", M: "мужский" }[speaker.gender] || "—";
  }
}

function renderSpeakers(data) {
  speakersPanel.hidden = data.speakers.length === 0;
  if (data.speakers.length === 0) {
    speakersBox.replaceChildren();
    speakersStructure = null;
    serverNames = new Map();
    return;
  }

  const structure = data.speakers.map((speaker) => speaker.number).join(",");
  const drafts = speakerDrafts();
  const focus = focusSnapshot();

  if (structure !== speakersStructure) {
    buildSpeakersTable(data);
    speakersStructure = structure;
    for (const [number, value] of drafts) {
      const input = speakersBox.querySelector(`input[data-number="${number}"]`);
      if (input) input.value = value;
    }
    if (focus) {
      const input = speakersBox.querySelector(`input[data-number="${focus.number}"]`);
      if (input) {
        input.focus();
        try { input.setSelectionRange(focus.start, focus.end); } catch (error) { /* без мыши */ }
      }
    }
  }

  serverNames = new Map(data.speakers.map((speaker) => [speaker.number, speaker.name || ""]));
  for (const input of speakersBox.querySelectorAll("input[data-number]")) {
    const number = Number(input.dataset.number);
    if (input === document.activeElement || drafts.has(number)) continue;
    input.value = serverNames.get(number) ?? "";
  }
  updateSpeakerControls(data);
  updateSpeakerRows(data);
}

function renderTranscript(data) {
  transcriptPanel.hidden = data.turns.length === 0;
  if (data.turns.length === 0) return;
  document.getElementById("download-transcript").href = `/api/jobs/${JOB_ID}/file/transcript.md`;
  const turns = data.turns.length;
  const speakers = data.speakers.length;
  transcriptCount.textContent =
    `${turns} ${plural(turns, "реплика", "реплики", "реплик")}`;
  transcriptCollapsed.textContent =
    `${turns} ${plural(turns, "реплика", "реплики", "реплик")}, ` +
    `${speakers} ${plural(speakers, "спикер", "спикера", "спикеров")}, ` +
    fmtDuration(data.job.duration_s);
  transcriptBox.replaceChildren(...data.turns.map((turn) => el("div", { class: "turn" },
    el("span", { class: "who" }, turn.label),
    el("span", { class: "ts" }, `[${turn.ts}]`),
    el("div", {}, turn.text),
  )));
}

function renderSummary(data) {
  summaryPanel.hidden = !data.summary_md;
  if (!data.summary_md) return;
  document.getElementById("download-summary").href = `/api/jobs/${JOB_ID}/file/summary.md`;
  summaryBox.innerHTML = renderMarkdown(data.summary_md);
}

async function refresh() {
  try {
    const data = await api(`/api/jobs/${JOB_ID}`);
    current = data;
    renderMeta(data);
    renderStages(data);
    renderSpeakers(data);
    renderTranscript(data);
    renderSummary(data);
    clearTimeout(timer);
    const busy = ["queued", "running", "canceling"].includes(data.job.status);
    timer = setTimeout(refresh, busy ? 2000 : 15000);
  } catch (error) {
    errorBox.textContent = error.message;
  }
}

loadStatus(badges);
loadWhoami(whoamiBox);
refresh();
