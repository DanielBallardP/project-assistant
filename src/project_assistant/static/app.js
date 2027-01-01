import { initAuth } from "./auth.js";

const form = document.querySelector("#chat-form");
const input = document.querySelector("#message");
const log = document.querySelector("#log");
const sendBtn = document.querySelector("#send");
const stopBtn = document.querySelector("#stop");
const modeSelect = document.querySelector("#mode");
const roleSelect = document.querySelector("#role");
const demoRoleWrapper = document.querySelector("#demo-role-wrapper");
const authBar = document.querySelector("#auth-bar");
const authBadge = document.querySelector("#auth-badge");
const devPersonaSelect = document.querySelector("#dev-persona");
const loginBtn = document.querySelector("#login-btn");
const logoutBtn = document.querySelector("#logout-btn");

const ENDPOINTS = { agent: "/agent/stream", rag: "/chat/stream" };
const TOOL_LABELS = {
  search_documents: "Suche in Dokumenten …",
  query_database: "Frage die Datenbank …",
};

let controller = null;
let nextSourceChipId = 0;
let auth = null;

function setAuthBadge(text, state = "") {
  authBadge.textContent = text;
  authBadge.className = state ? `auth-badge ${state}` : "auth-badge";
}

function renderProfile(profile, fallbackName = "") {
  if (profile.ok && profile.user) {
    setAuthBadge(`${profile.user.name} · ${profile.user.role}`, "ok");
  } else if (profile.status === 403) {
    const who = fallbackName ? `${fallbackName} · ` : "";
    setAuthBadge(`${who}Keine Rolle (403)`, "warn");
  } else {
    setAuthBadge("Nicht angemeldet", "");
  }
}

async function setupAuth() {
  try {
    auth = await initAuth();
  } catch (err) {
    addMessage("error", err.message || "Auth-Initialisierung fehlgeschlagen.");
    return;
  }

  if (auth.mode === "demo") {
    demoRoleWrapper.hidden = false;
    authBar.hidden = true;
    return;
  }

  // Entra ID (real or local Mock OIDC): hide Demo-Role completely.
  demoRoleWrapper.hidden = true;
  authBar.hidden = false;

  if (auth.mode === "mock_oidc") {
    devPersonaSelect.hidden = false;
    devPersonaSelect.value = "mitarbeiter";
    try {
      const profile = await auth.selectPersona(devPersonaSelect.value);
      renderProfile(profile);
    } catch (err) {
      setAuthBadge("Mock-OIDC nicht erreichbar", "warn");
      addMessage("error", err.message);
    }

    devPersonaSelect.addEventListener("change", async () => {
      try {
        const profile = await auth.selectPersona(devPersonaSelect.value);
        renderProfile(profile);
      } catch (err) {
        setAuthBadge("Mock-OIDC Fehler", "warn");
        addMessage("error", err.message);
      }
    });
    return;
  }

  // Real Microsoft Entra ID (MSAL.js)
  const syncMsalUi = async () => {
    const signedIn = auth.isSignedIn();
    loginBtn.hidden = signedIn;
    logoutBtn.hidden = !signedIn;
    if (!signedIn) {
      setAuthBadge("Nicht angemeldet", "");
      return;
    }
    try {
      const profile = await auth.fetchProfile();
      renderProfile(profile, auth.getAccountName());
    } catch (err) {
      setAuthBadge("Anmeldung prüfen", "warn");
      addMessage("error", err.message || "Token konnte nicht abgerufen werden.");
    }
  };

  loginBtn.addEventListener("click", async () => {
    try {
      const profile = await auth.login();
      loginBtn.hidden = true;
      logoutBtn.hidden = false;
      renderProfile(profile, auth.getAccountName());
    } catch (err) {
      addMessage("error", err.message || "Microsoft-Anmeldung fehlgeschlagen.");
    }
  });

  logoutBtn.addEventListener("click", async () => {
    try {
      await auth.logout();
      await syncMsalUi();
    } catch (err) {
      addMessage("error", err.message || "Abmeldung fehlgeschlagen.");
    }
  });

  await syncMsalUi();
}

setupAuth();


function addMessage(cls, text = "") {
  const el = document.createElement("div");
  el.className = `msg ${cls}`;
  el.textContent = text;
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
  return el;
}

function renderAnswerText(container, text, sourceChips) {
  if (!sourceChips.size) {
    container.textContent = text;
    return;
  }

  container.replaceChildren();
  const citations = /\[([^\]\r\n]+)\]/g;
  let cursor = 0;

  for (const match of text.matchAll(citations)) {
    const chip = sourceChips.get(match[1]);
    if (!chip) continue;

    const start = match.index;
    container.append(document.createTextNode(text.slice(cursor, start)));

    const citation = document.createElement("a");
    citation.className = "citation";
    citation.href = `#${chip.id}`;
    citation.textContent = match[0];
    container.append(citation);
    cursor = start + match[0].length;
  }

  container.append(document.createTextNode(text.slice(cursor)));
}

function applyCitations(answer, sourcesElement, sourceChips, { cited = [], abstained = false }) {
  if (!sourceChips.size) return;

  const citedIds = new Set(cited);
  const citedChips = [];
  const otherChips = [];
  for (const [docId, chip] of sourceChips) {
    if (citedIds.has(docId)) {
      chip.classList.add("cited");
      citedChips.push(chip);
    } else {
      otherChips.push(chip);
    }
  }

  sourcesElement.replaceChildren();

  if (!citedChips.length) {
    const note = document.createElement("div");
    note.className = "sources-note";
    note.textContent = abstained
      ? "Keine passende Quelle gefunden."
      : "Die Antwort nennt keine Quelle.";
    sourcesElement.append(note);
  }
  sourcesElement.append(...citedChips);

  if (otherChips.length) {
    const more = document.createElement("details");
    more.className = "more-sources";
    const summary = document.createElement("summary");
    const label = citedChips.length ? "Weitere durchsuchte" : "Durchsuchte";
    summary.textContent = `${label} Dokumente (${otherChips.length})`;
    more.append(summary, ...otherChips);
    sourcesElement.append(more);
  }

  answer.append(sourcesElement);
}

function renderDbEvidence(answer, queries) {
  if (!Array.isArray(queries) || !queries.length) return;

  const details = document.createElement("details");
  details.className = "db-evidence";

  const summary = document.createElement("summary");
  summary.textContent =
    queries.length === 1
      ? "Datenbankabfrage (Nachweis)"
      : `Datenbankabfragen (${queries.length} Nachweise)`;
  details.append(summary);

  for (const item of queries) {
    const block = document.createElement("div");
    block.className = "db-evidence-item";

    const pre = document.createElement("pre");
    const code = document.createElement("code");
    code.textContent = typeof item.sql === "string" ? item.sql : "";
    pre.append(code);
    block.append(pre);

    if (item.denied || item.error) {
      const badge = document.createElement("div");
      badge.className = item.denied
        ? "db-evidence-status denied"
        : "db-evidence-status error";
      const prefix = item.denied ? "Zugriff verweigert" : "Fehler";
      badge.textContent = item.error ? `${prefix}: ${item.error}` : prefix;
      block.append(badge);
    } else if (Array.isArray(item.columns) && item.columns.length) {
      const meta = document.createElement("div");
      meta.className = "db-evidence-meta";
      const count = typeof item.row_count === "number" ? item.row_count : 0;
      const suffix = item.truncated ? " (Vorschau gekürzt)" : "";
      meta.textContent = `${count} ${count === 1 ? "Zeile" : "Zeilen"}${suffix}`;
      block.append(meta);

      const tableWrap = document.createElement("div");
      tableWrap.className = "db-evidence-table-wrap";
      const table = document.createElement("table");
      table.className = "db-evidence-table";

      const thead = document.createElement("thead");
      const headRow = document.createElement("tr");
      for (const col of item.columns) {
        const th = document.createElement("th");
        th.textContent = String(col);
        headRow.append(th);
      }
      thead.append(headRow);
      table.append(thead);

      const tbody = document.createElement("tbody");
      const rows = Array.isArray(item.rows) ? item.rows : [];
      for (const row of rows) {
        const tr = document.createElement("tr");
        for (const cell of row) {
          const td = document.createElement("td");
          td.textContent = cell === null || cell === undefined ? "NULL" : String(cell);
          tr.append(td);
        }
        tbody.append(tr);
      }
      table.append(tbody);
      tableWrap.append(table);
      block.append(tableWrap);
    }

    details.append(block);
  }

  answer.append(details);
}

function parseFrame(frame) {
  let event = "message";
  const dataLines = [];

  for (const line of frame.split(/\r?\n/)) {
    if (line.startsWith("event:")) {
      event = line.slice("event:".length).trim() || "message";
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice("data:".length).trimStart());
    }
  }

  return {
    event,
    data: dataLines.length ? JSON.parse(dataLines.join("\n")) : {},
  };
}

async function* readSse(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      buffer += decoder.decode();
      break;
    }

    buffer += decoder.decode(value, { stream: true });

    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop();
    for (const frame of frames) {
      if (frame.trim()) yield parseFrame(frame);
    }
  }

}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const message = input.value.trim();
  if (!message || controller) return;

  addMessage("user", message);
  input.value = "";
  const answer = addMessage("assistant");
  const statusElement = document.createElement("div");
  statusElement.className = "status";
  const answerTextElement = document.createElement("div");
  answer.append(statusElement, answerTextElement);
  const runningTools = new Set();
  const renderStatus = () => {
    statusElement.textContent = runningTools.size
      ? [...runningTools].map((name) => TOOL_LABELS[name] ?? `${name} …`).join(" ")
      : "Denkt nach …";
  };
  renderStatus();
  const sourcesElement = document.createElement("div");
  sourcesElement.className = "sources";
  const sourceChips = new Map();
  let answerText = "";
  let reasoningDetails = null;
  let reasoningText = null;
  let sawDone = false;

  const endpoint = ENDPOINTS[modeSelect.value] ?? ENDPOINTS.agent;
  const demoRole = roleSelect.value;
  controller = new AbortController();
  sendBtn.disabled = true;
  stopBtn.hidden = false;
  input.disabled = true;
  modeSelect.disabled = true;
  roleSelect.disabled = true;
  devPersonaSelect.disabled = true;

  try {
    const authHeaders = auth
      ? await auth.getAuthHeaders(demoRole)
      : { "X-Demo-Role": demoRole };
    const response = await fetch(endpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...authHeaders,
      },
      body: JSON.stringify({ message }),
      signal: controller.signal,
    });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      if (response.status === 401) {
        throw new Error(
          "Nicht angemeldet oder Sitzung abgelaufen (401). Bitte anmelden."
        );
      }
      if (response.status === 403) {
        throw new Error(
          "Zugriff verweigert (403): Diesem Konto ist keine gültige Rolle zugewiesen."
        );
      }
      if (response.status === 429) {
        throw new Error(
          "Zu viele Anfragen (429). Bitte kurz warten und erneut versuchen."
        );
      }
      throw new Error(body.detail || `HTTP ${response.status}`);
    }

    for await (const { event, data } of readSse(response)) {
      if (event === "error") {
        sawDone = true;
        addMessage("error", data.detail ?? data.error ?? "Unknown error");
        continue;
      }
      if (event === "done") {
        sawDone = true;
        continue;
      }
      if (event === "tool" && typeof data.name === "string") {
        if (data.status === "start") runningTools.add(data.name);
        else runningTools.delete(data.name);
        renderStatus();
        log.scrollTop = log.scrollHeight;
        continue;
      }
      if (event === "citations") {
        applyCitations(answer, sourcesElement, sourceChips, data);
        log.scrollTop = log.scrollHeight;
        continue;
      }
      if (event === "db_evidence") {
        renderDbEvidence(answer, data.queries);
        log.scrollTop = log.scrollHeight;
        continue;
      }
      if (event === "sources") {
        sourceChips.clear();
        sourcesElement.replaceChildren();

        if (Array.isArray(data.sources)) {
          for (const source of data.sources) {
            if (
              !source ||
              typeof source.doc_id !== "string" ||
              typeof source.revision !== "string" ||
              sourceChips.has(source.doc_id)
            ) {
              continue;
            }

            const chip = document.createElement("span");
            chip.className = "source-chip";
            chip.id = `source-chip-${nextSourceChipId++}`;
            chip.textContent = `${source.doc_id} · Rev. ${source.revision}`;
            sourcesElement.append(chip);
            sourceChips.set(source.doc_id, chip);
          }
        }

        continue;
      }
      if (event === "reasoning" && typeof data.reasoning === "string") {
        if (!reasoningDetails) {
          reasoningDetails = document.createElement("details");
          reasoningDetails.className = "reasoning";
          reasoningDetails.open = true;

          const summary = document.createElement("summary");
          summary.textContent = "Denkprozess";
          reasoningText = document.createElement("div");

          reasoningDetails.append(summary, reasoningText);
          log.insertBefore(reasoningDetails, answer);
        }
        reasoningText.textContent += data.reasoning;
        log.scrollTop = log.scrollHeight;
        continue;
      }
      if (event === "message" && typeof data.token === "string") {
        statusElement.remove();
        if (reasoningDetails) reasoningDetails.open = false;
        answerText += data.token;
        renderAnswerText(answerTextElement, answerText, sourceChips);
        log.scrollTop = log.scrollHeight;
      }
    }
    if (!sawDone) {
      addMessage("error", "Stream ended before completion");
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      addMessage("error", err.message || "Unable to connect");
    }
  } finally {
    controller = null;
    sendBtn.disabled = false;
    stopBtn.hidden = true;
    input.disabled = false;
    modeSelect.disabled = false;
    roleSelect.disabled = false;
    devPersonaSelect.disabled = false;
    statusElement.remove();
    if (!answerText) answer.remove();
    input.focus();
  }
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});

log.addEventListener("click", (event) => {
  const link = event.target.closest("a.citation");
  if (!link) return;

  event.preventDefault();
  const chip = document.getElementById(link.getAttribute("href").slice(1));
  if (!chip) return;

  chip.scrollIntoView({ block: "nearest", behavior: "smooth" });
  chip.classList.add("flash");
  chip.addEventListener("animationend", () => chip.classList.remove("flash"), {
    once: true,
  });
});

stopBtn.addEventListener("click", () => controller?.abort());