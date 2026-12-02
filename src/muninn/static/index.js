"use strict";

const drop = document.getElementById("drop");
const fileInput = document.getElementById("file");
const jobsBox = document.getElementById("jobs");
const badges = document.getElementById("badges");
const whoamiBox = document.getElementById("whoami");
const uploadHint = document.getElementById("upload-hint");
const sttSelect = document.getElementById("stt-select");
const summarySelect = document.getElementById("summary-select");
const settingsHint = document.getElementById("settings-hint");

let timer = null;
let ME = null; // кто вошёл; нужен для бейджа «чужая» и панели настроек

async function upload(file) {
  const body = new FormData();
  body.append("file", file);
  uploadHint.textContent = `Загружается ${file.name}…`;
  try {
    await api("/api/jobs", { method: "POST", body });
    uploadHint.textContent = `${file.name} — принято в очередь.`;
    refresh();
  } catch (error) {
    uploadHint.textContent = `${file.name}: ${error.message}`;
  }
}

function pickFiles(files) {
  for (const file of Array.from(files)) upload(file);
}

drop.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => pickFiles(fileInput.files));
for (const event of ["dragenter", "dragover"]) {
  drop.addEventListener(event, (e) => { e.preventDefault(); drop.classList.add("over"); });
}
for (const event of ["dragleave", "drop"]) {
  drop.addEventListener(event, (e) => { e.preventDefault(); drop.classList.remove("over"); });
}
drop.addEventListener("drop", (e) => {
  if (e.dataTransfer && e.dataTransfer.files.length) pickFiles(e.dataTransfer.files);
});

function foreignBadge(job) {
  // админ видит все задачи: чужую помечаем бейджем, чтобы не перепутать со своей
  if (!ME || !job.owner || job.owner === ME.username) return null;
  return el("span", { class: "badge muted foreign", title: `владелец: ${job.owner}` }, "чужая");
}

function jobRow(job) {
  const stage = job.stage ? `${STAGE_RU[job.stage] || job.stage}` : "";
  return el("tr", {},
    el("td", { class: "col-title" },
      el("a", { href: `/job/${job.id}`, class: "clamp", title: job.title }, job.title),
      foreignBadge(job)),
    el("td", { class: "muted col-file" },
      el("span", { class: "clamp", title: job.filename }, job.filename)),
    el("td", { class: "nowrap col-status" }, statusBadge(job.status)),
    el("td", { class: "col-progress" }, el("div", { class: "row" }, progressBar(job),
        el("span", { class: "muted nowrap", style: "font-size:12px" }, stage))),
    el("td", { class: "nowrap muted col-duration" }, fmtDuration(job.duration_s)),
    el("td", { class: "nowrap muted col-created" }, fmtTime(job.created_at)),
    el("td", { class: "nowrap col-actions" },
      el("button", {
        class: "danger",
        onclick: async (event) => {
          event.stopPropagation();
          if (!confirm(`Удалить «${job.title}» вместе со всеми артефактами?`)) return;
          await api(`/api/jobs/${job.id}`, { method: "DELETE" });
          refresh();
        },
      }, "удалить")),
  );
}

async function refresh() {
  const data = await api("/api/jobs");
  const jobs = data.jobs || [];
  const busy = jobs.some((job) => job.status === "queued" || job.status === "running");
  if (jobs.length === 0) {
    jobsBox.replaceChildren(el("div", { class: "hint" }, "Задач пока нет — загрузи запись."));
  } else {
    const widths = ["col-title", "col-file", "col-status", "col-progress",
                    "col-duration", "col-created", "col-actions"];
    const header = el("tr", {},
      ...["встреча", "файл", "статус", "прогресс", "длит.", "создана", ""]
        .map((title, index) => el("th", { class: widths[index] }, title)));
    const table = el("table", {},
      el("thead", {}, header),
      el("tbody", {}, jobs.map(jobRow)),
    );
    jobsBox.replaceChildren(el("div", { class: "table-wrap" }, table));
  }
  clearTimeout(timer);
  timer = setTimeout(refresh, busy ? 2000 : 10000);
}

/* Настройки моделей: список — модели гейтвея, текущее значение выбрано.
   Если гейтвей недоступен, список пустой, но сохранённое значение видно. */

function fillSelect(select, models, current) {
  const options = [...new Set([...models, current])].filter(Boolean);
  select.replaceChildren(...options.map((model) => el("option", { value: model }, model)));
  select.value = current;
}

function applySettings(settings) {
  fillSelect(sttSelect, settings.gateway_models, settings.stt_model);
  fillSelect(summarySelect, settings.gateway_models, settings.summary_model);
  settingsHint.textContent = settings.gateway_reachable
    ? "" : "гейтвей недоступен — показаны сохранённые значения";
}

async function loadSettings() {
  try { applySettings(await api("/api/settings")); }
  catch (error) { settingsHint.textContent = error.message; }
}

document.getElementById("save-settings").addEventListener("click", async () => {
  settingsHint.textContent = "сохраняю…";
  try {
    applySettings(await api("/api/settings", { method: "PUT", body: JSON.stringify({
      stt_model: sttSelect.value, summary_model: summarySelect.value,
    }) }));
    settingsHint.textContent = "сохранено, повлияет на следующие задачи и ретраи";
    loadStatus(badges);
  } catch (error) { settingsHint.textContent = error.message; }
});

loadStatus(badges);
refresh();
// настройки моделей — только для админа: обычному юзеру панель не показываем
// (API его всё равно отверг бы 403), остальным достаточно статуса в шапке
loadWhoami(whoamiBox).then((me) => {
  ME = me;
  if (me && !me.is_admin) {
    document.getElementById("settings-panel").hidden = true;
  } else {
    loadSettings();
  }
});
