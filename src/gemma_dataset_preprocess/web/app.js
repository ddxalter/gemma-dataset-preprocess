const DRAFT_STORAGE_KEY = "gemma_handcraft_studio_draft_v1";

const JAPANESE_CHAR_RE = /[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]/;
const FOREIGN_SCRIPT_RE = /[\u0400-\u04FF\u0590-\u05FF\u0600-\u06FF\u0900-\u0D7F\u0E00-\u0E7F\uAC00-\uD7AF\u1100-\u11FF]/;
const GSM8K_CALC_TAG_RE = /<<[^>\n]+>>/;

const state = {
  config: null,
  datasetInfo: null,
  sampling: {
    mode: "manual",
    seed: null,
    count: 0,
    requested_ids: [],
    resolved_indices: [],
    resolved_record_ids: [],
    candidate_pool_size: 0,
    algorithm: "sparse_fisher_yates_v1",
  },
  items: [], // Array<{ record, handcrafted, note, assisted_by_gemma, assist_model, assist_style, translating, submitted }>
  submissions: [],
  submissionsMeta: null,
  batchNameTouched: false,
  isBusyGlobal: false,
};

const el = {};

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function normalizeNumericAnswer(value) {
  let cleaned = String(value ?? "").trim();
  cleaned = cleaned.replaceAll(",", "").replaceAll(" ", "").replaceAll("　", "");
  cleaned = cleaned.replace(/[.。}]+$/, "");
  if (cleaned.startsWith("$")) {
    cleaned = cleaned.slice(1);
  }
  return cleaned;
}

function extractGsm8kFinalAnswer(answer) {
  const matches = [...String(answer ?? "").matchAll(/####\s*([^\n]+)/g)];
  if (!matches.length) return null;
  return matches[matches.length - 1][1].trim();
}

function formatGsm8kSourceAnswer(text) {
  const escaped = escapeHtml(text);
  const withCalc = escaped.replace(
    /&lt;&lt;([^&\n]+)&gt;&gt;/g,
    '<span class="calc-markup">&lt;&lt;$1&gt;&gt;</span>'
  );
  return withCalc.replace(
    /(####\s*[^\n]+)/g,
    '<span class="final-marker">$1</span>'
  );
}

function isItemFilled(item) {
  return Object.values(item.handcrafted || {}).some((v) => String(v ?? "").trim().length > 0);
}

function validateItemLocally(item) {
  const rec = item.record;
  const hc = item.handcrafted || {};
  const warnings = [];
  const combinedSource = Object.values(rec.fields || {}).join("\n");

  for (const [k, v] of Object.entries(hc)) {
    const val = String(v ?? "");
    if (!FOREIGN_SCRIPT_RE.test(combinedSource) && FOREIGN_SCRIPT_RE.test(val)) {
      warnings.push(`'${k}' に想定外の他言語文字が含まれています`);
    }
  }

  if (rec.dataset === "openai/gsm8k") {
    const q = String(hc.question ?? "").trim();
    const a = String(hc.answer ?? "").trim();
    if (!q) {
      warnings.push("question が未入力です");
    } else if (!JAPANESE_CHAR_RE.test(q)) {
      warnings.push("question に日本語が含まれていません");
    }

    if (!a) {
      warnings.push("answer が未入力です");
    } else {
      if (!JAPANESE_CHAR_RE.test(a)) {
        warnings.push("answer に日本語が含まれていません");
      }
      if (GSM8K_CALC_TAG_RE.test(a)) {
        warnings.push("answer に GSM8K の <<...>> タグが残っています");
      }
      const expected = rec.metadata?.expected_answer;
      if (expected !== null && expected !== undefined && String(expected).trim() !== "") {
        const got = extractGsm8kFinalAnswer(a);
        if (got === null) {
          warnings.push(`answer 末尾に '#### ${expected}' がありません`);
        } else if (normalizeNumericAnswer(got) !== normalizeNumericAnswer(expected)) {
          warnings.push(`最終答えが不一致です（期待: ${expected} / 入力: ${got}）`);
        }
      }
    }
  } else if (rec.dataset === "databricks/databricks-dolly-15k") {
    const inst = String(hc.instruction ?? "").trim();
    const ctx = String(hc.context ?? "").trim();
    const resp = String(hc.response ?? "").trim();
    const hasCtx = Boolean(String(rec.fields?.context ?? "").trim());

    if (!inst) {
      warnings.push("instruction が未入力です");
    } else if (!JAPANESE_CHAR_RE.test(inst)) {
      warnings.push("instruction に日本語が含まれていません");
    }

    if (hasCtx) {
      if (!ctx) {
        warnings.push("context が未入力です（原文に context があります）");
      } else if (!JAPANESE_CHAR_RE.test(ctx)) {
        warnings.push("context に日本語が含まれていません");
      }
    } else if (ctx) {
      warnings.push("原文 context が空ですが context が入力されています");
    }

    if (!resp) {
      warnings.push("response が未入力です");
    } else if (String(rec.fields?.response ?? "").trim().length >= 15 && !JAPANESE_CHAR_RE.test(resp)) {
      warnings.push("response に日本語が含まれていません");
    }
  }

  return warnings;
}

async function apiRequest(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.error || `HTTP ${resp.status}`);
  }
  return data;
}

function showToast(message, type = "info", durationMs = 3600) {
  const node = document.createElement("div");
  node.className = `toast toast-${type}`;
  node.textContent = message;
  el.toastContainer.appendChild(node);
  setTimeout(() => {
    node.style.opacity = "0";
    node.style.transition = "opacity 0.2s";
    setTimeout(() => node.remove(), 220);
  }, durationMs);
}

function showBanner(html, type = "success") {
  el.bannerArea.innerHTML = `
    <div class="banner banner-${type}">
      <div class="banner-content">${html}</div>
      <button class="btn btn-ghost btn-sm" type="button" id="btn-dismiss-banner" aria-label="閉じる">✕</button>
    </div>
  `;
  const dismiss = $("btn-dismiss-banner");
  if (dismiss) {
    dismiss.addEventListener("click", () => {
      el.bannerArea.innerHTML = "";
    });
  }
}

function openModal({ title, bodyHtml, buttons }) {
  return new Promise((resolve) => {
    el.modalTitle.textContent = title;
    el.modalBody.innerHTML = bodyHtml;
    el.modalActions.innerHTML = "";

    const close = (value) => {
      el.modalOverlay.classList.add("hidden");
      resolve(value);
    };

    for (const btnSpec of buttons) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `btn ${btnSpec.className || "btn-secondary"}`;
      btn.textContent = btnSpec.label;
      btn.addEventListener("click", () => close(btnSpec.value));
      el.modalActions.appendChild(btn);
    }

    el.modalOverlay.classList.remove("hidden");
  });
}

function getCurrentDatasetSpec() {
  const dsChoice = el.selectDataset.value;
  const isLocal = dsChoice === "__local_jsonl__";
  const dataset = isLocal ? el.inputLocalPath.value.trim() : dsChoice;
  const dataset_config = el.groupDatasetConfig.classList.contains("hidden")
    ? null
    : el.selectConfig.value || null;
  const split = el.selectSplit.value || "train";
  const category = el.groupCategory.classList.contains("hidden")
    ? null
    : el.selectCategory.value || null;
  return { dataset, dataset_config, split, category };
}

function updateEngineStatusUI(status, busyLabel = null) {
  if (!status) return;
  el.engineStatusPill.classList.remove("status-idle", "status-ready", "status-busy");
  if (busyLabel || status.busy) {
    el.engineStatusPill.classList.add("status-busy");
    el.engineStatusText.textContent = busyLabel || "Gemma 翻訳中…";
    el.btnUnloadModel.classList.add("hidden");
    return;
  }
  if (status.loaded && status.loaded_model) {
    el.engineStatusPill.classList.add("status-ready");
    const shortName = status.loaded_model.split("/").pop();
    const mem = status.peak_memory_gb > 0 ? ` (${status.peak_memory_gb.toFixed(2)} GB)` : "";
    el.engineStatusText.textContent = `Gemma 読込済: ${shortName}${mem}`;
    el.btnUnloadModel.classList.remove("hidden");
  } else {
    el.engineStatusPill.classList.add("status-idle");
    el.engineStatusText.textContent = "Gemma 未読込（必要時に自動読込）";
    el.btnUnloadModel.classList.add("hidden");
  }
}

function syncDatasetDependentControls(preserveSelection = false) {
  const dsChoice = el.selectDataset.value;
  const dsDef = (state.config?.datasets || []).find((d) => d.id === dsChoice);
  const isLocal = dsChoice === "__local_jsonl__";

  el.groupLocalPath.classList.toggle("hidden", !isLocal);

  const configs = dsDef?.configs || [];
  if (configs.length > 0) {
    const prevCfg = el.selectConfig.value;
    el.groupDatasetConfig.classList.remove("hidden");
    el.selectConfig.innerHTML = configs
      .map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`)
      .join("");
    if (preserveSelection && configs.includes(prevCfg)) {
      el.selectConfig.value = prevCfg;
    } else if (dsDef?.default_config) {
      el.selectConfig.value = dsDef.default_config;
    }
  } else {
    el.groupDatasetConfig.classList.add("hidden");
    el.selectConfig.innerHTML = "";
  }

  const splits = dsDef?.splits || ["train"];
  const prevSplit = el.selectSplit.value;
  el.selectSplit.innerHTML = splits
    .map((s) => `<option value="${escapeHtml(s)}">${escapeHtml(s)}</option>`)
    .join("");
  if (preserveSelection && splits.includes(prevSplit)) {
    el.selectSplit.value = prevSplit;
  }

  const showCategory = Boolean(dsDef?.supports_category);
  el.groupCategory.classList.toggle("hidden", !showCategory);
  if (!showCategory) {
    el.selectCategory.value = "";
  }
}

async function refreshDatasetInfo() {
  const spec = getCurrentDatasetSpec();
  if (!spec.dataset) {
    el.datasetInfoBox.textContent = "ローカル .jsonl のパスを入力してください";
    return;
  }
  el.datasetInfoBox.textContent = "データセット情報を読込中…";
  try {
    const info = await apiRequest("/api/dataset/info", {
      method: "POST",
      body: JSON.stringify(spec),
    });
    state.datasetInfo = info;
    renderDatasetInfo(info);
  } catch (err) {
    state.datasetInfo = null;
    el.datasetInfoBox.textContent = `読込エラー: ${err.message}`;
  }
}

function renderDatasetInfo(info) {
  if (!info) return;
  const rangeText =
    info.min_index !== null && info.max_index !== null
      ? `ID: ${info.min_index} 〜 ${info.max_index}`
      : "対象なし";
  const countText =
    info.category && info.filtered_records !== info.total_records
      ? `${info.filtered_records.toLocaleString()} / ${info.total_records.toLocaleString()} 件 (${rangeText})`
      : `全 ${info.total_records.toLocaleString()} 件 (${rangeText})`;
  el.datasetInfoBox.textContent = countText;

  if (info.categories && info.categories.length > 0) {
    const prev = el.selectCategory.value;
    el.groupCategory.classList.remove("hidden");
    el.selectCategory.innerHTML =
      `<option value="">すべて (${info.total_records.toLocaleString()})</option>` +
      info.categories
        .map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`)
        .join("");
    if (prev && info.categories.includes(prev)) {
      el.selectCategory.value = prev;
    }
  }
}

function suggestBatchName() {
  if (state.batchNameTouched) return;
  const spec = getCurrentDatasetSpec();
  let dsShort = "dataset";
  if (spec.dataset === "openai/gsm8k") dsShort = "gsm8k";
  else if (spec.dataset === "databricks/databricks-dolly-15k") dsShort = "dolly15k";
  else if (spec.dataset) dsShort = spec.dataset.split("/").pop().replace(/\.jsonl$/i, "");

  const styleRaw = el.selectStyle.value || "casual_ja";
  const styleShort = styleRaw.split("/").pop().replace(/\.yaml$/i, "");
  const seedPart =
    state.sampling.seed !== null && state.sampling.seed !== undefined
      ? `seed${state.sampling.seed}`
      : "manual";
  el.inputBatchName.value = `${dsShort}_${spec.split}_${styleShort}_${seedPart}`;
}

function autoResizeTextarea(textarea) {
  textarea.style.height = "auto";
  const minH = textarea.classList.contains("textarea-large") ? 152 : 104;
  textarea.style.height = `${Math.max(minH, textarea.scrollHeight + 4)}px`;
}

function saveDraftToLocalStorage() {
  try {
    const payload = {
      spec: getCurrentDatasetSpec(),
      datasetSelect: el.selectDataset.value,
      localPath: el.inputLocalPath.value,
      seedInput: el.inputSeed.value,
      countInput: el.inputCount.value,
      idsInput: el.inputIds.value,
      model: el.selectModel.value,
      style: el.selectStyle.value,
      batchName: el.inputBatchName.value,
      batchDescription: el.inputBatchDescription.value,
      sampling: state.sampling,
      items: state.items.map((it) => ({
        record: it.record,
        handcrafted: it.handcrafted,
        note: it.note,
        assisted_by_gemma: it.assisted_by_gemma,
        assist_model: it.assist_model,
        assist_style: it.assist_style,
        submitted: it.submitted,
      })),
      savedAt: new Date().toISOString(),
    };
    localStorage.setItem(DRAFT_STORAGE_KEY, JSON.stringify(payload));
    const timeStr = new Date().toLocaleTimeString("ja-JP", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    el.draftSavedIndicator.textContent = `下書き自動保存 ${timeStr}`;
  } catch {
    // Ignore storage quota errors
  }
}

function tryRestoreDraft() {
  try {
    const raw = localStorage.getItem(DRAFT_STORAGE_KEY);
    if (!raw) return false;
    const data = JSON.parse(raw);
    if (!Array.isArray(data.items) || data.items.length === 0) return false;

    if (data.datasetSelect) {
      el.selectDataset.value = data.datasetSelect;
      syncDatasetDependentControls(false);
    }
    if (data.localPath) el.inputLocalPath.value = data.localPath;
    if (data.spec?.dataset_config && !el.groupDatasetConfig.classList.contains("hidden")) {
      el.selectConfig.value = data.spec.dataset_config;
    }
    if (data.spec?.split) el.selectSplit.value = data.spec.split;
    if (data.seedInput !== undefined) el.inputSeed.value = data.seedInput;
    if (data.countInput !== undefined) el.inputCount.value = data.countInput;
    if (data.idsInput !== undefined) el.inputIds.value = data.idsInput;
    if (data.model) el.selectModel.value = data.model;
    if (data.style) el.selectStyle.value = data.style;
    if (data.batchName) {
      el.inputBatchName.value = data.batchName;
      state.batchNameTouched = true;
    }
    if (data.batchDescription !== undefined) {
      el.inputBatchDescription.value = data.batchDescription;
      updateBatchDescriptionUi();
    }
    if (data.sampling) state.sampling = data.sampling;

    state.items = data.items.map((it) => ({
      ...it,
      translating: false,
    }));
    renderAll();
    showToast(`前回の作業下書き（${state.items.length}件）を復元しました`, "info");
    return true;
  } catch {
    return false;
  }
}

function buildItemFromRecord(record, existingItem = null) {
  if (existingItem) {
    return { ...existingItem, record, translating: false };
  }
  const handcrafted = {};
  for (const key of Object.keys(record.fields || {})) {
    handcrafted[key] = "";
  }
  return {
    record,
    handcrafted,
    note: "",
    assisted_by_gemma: false,
    assist_model: null,
    assist_style: null,
    translating: false,
    submitted: false,
  };
}

function loadRecordsIntoWorkspace(records, samplingMeta, { preserveExisting = false } = {}) {
  const existingMap = new Map(state.items.map((it) => [it.record.record_id, it]));
  state.items = records.map((rec) =>
    buildItemFromRecord(rec, preserveExisting ? existingMap.get(rec.record_id) : null)
  );
  state.sampling = samplingMeta;
  el.inputIds.value = records.map((r) => r.index).join(", ");
  state.batchNameTouched = false;
  suggestBatchName();
  el.bannerArea.innerHTML = "";
  renderAll();
  saveDraftToLocalStorage();
}

function renderProvenance() {
  if (state.items.length === 0) {
    el.samplingProvenance.classList.add("hidden");
    return;
  }
  el.samplingProvenance.classList.remove("hidden");
  const modeLabel =
    state.sampling.mode === "random"
      ? "モード: ランダム抽出"
      : state.sampling.mode === "random_edited"
      ? "モード: ランダム抽出 (ID調整済)"
      : "モード: 手動ID指定";
  el.provModeBadge.textContent = modeLabel;
  if (state.sampling.seed !== null && state.sampling.seed !== undefined) {
    el.provSeedBadge.classList.remove("hidden");
    el.provSeedBadge.textContent = `Seed: ${state.sampling.seed}`;
  } else {
    el.provSeedBadge.classList.add("hidden");
  }
  el.provCountBadge.textContent = `ピックアップ: ${state.items.length} 件`;
}

function renderCardNav() {
  if (state.items.length === 0) {
    el.cardNav.classList.add("hidden");
    return;
  }
  el.cardNav.classList.remove("hidden");
  el.cardNav.innerHTML = state.items
    .map((item, idx) => {
      const filled = isItemFilled(item);
      const warnings = filled ? validateItemLocally(item) : [];
      const dotClass = !filled
        ? ""
        : warnings.length === 0
        ? "state-ok"
        : "state-warn";
      return `
        <a class="nav-pill" href="#card-${idx}" data-nav-idx="${idx}">
          <span class="nav-dot ${dotClass}"></span>
          <span>#${idx + 1} (ID: ${item.record.index})</span>
        </a>
      `;
    })
    .join("");
}

function renderSubmitBar() {
  const hasItems = state.items.length > 0;
  el.submitBar.classList.toggle("hidden", !hasItems);
  el.btnTranslateEmpty.disabled = !hasItems || state.isBusyGlobal;
  if (!hasItems) return;

  let filledCount = 0;
  let okCount = 0;
  let warnCount = 0;
  for (const item of state.items) {
    if (isItemFilled(item)) {
      filledCount += 1;
      const warnings = validateItemLocally(item);
      if (warnings.length === 0) okCount += 1;
      else warnCount += 1;
    }
  }
  const seedText =
    state.sampling.seed !== null && state.sampling.seed !== undefined
      ? `<span class="pill pill-seed">Seed: ${state.sampling.seed}</span>`
      : `<span class="pill pill-neutral">手動ID</span>`;
  el.submitStats.innerHTML = `
    <span>入力済 <strong>${filledCount} / ${state.items.length}</strong> 件</span>
    <span class="pill pill-success">OK ${okCount}</span>
    ${warnCount > 0 ? `<span class="pill pill-warning">警告 ${warnCount}</span>` : ""}
    ${seedText}
  `;
}

function renderCardValidation(cardNode, item) {
  const valBox = cardNode.querySelector(".validation-box");
  const statusBadge = cardNode.querySelector(".card-status-badge");
  const filled = isItemFilled(item);

  const insertBtn = cardNode.querySelector(".btn-insert-final");
  if (insertBtn && item.record.dataset === "openai/gsm8k") {
    const expected = insertBtn.dataset.expected;
    const got = extractGsm8kFinalAnswer(item.handcrafted?.answer || "");
    const alreadyHasExpected =
      got !== null && normalizeNumericAnswer(got) === normalizeNumericAnswer(expected);
    insertBtn.classList.toggle("hidden", alreadyHasExpected);
  }

  if (!filled) {
    valBox.innerHTML = '<span class="val-chip val-empty">未入力 — 右側のエディタに入力するか「Gemma簡易翻訳」を使用してください</span>';
    statusBadge.className = "pill pill-neutral card-status-badge";
    statusBadge.textContent = "未入力";
    return;
  }

  const warnings = validateItemLocally(item);
  if (warnings.length === 0) {
    valBox.innerHTML = '<span class="val-chip val-ok">✓ 品質チェック OK</span>';
    statusBadge.className = "pill pill-success card-status-badge";
    statusBadge.textContent = item.submitted
      ? "保存済・OK"
      : item.assisted_by_gemma
      ? "Gemma翻訳済・OK"
      : "入力済・OK";
  } else {
    valBox.innerHTML = warnings
      .map((w) => `<span class="val-chip val-warn">⚠ ${escapeHtml(w)}</span>`)
      .join("");
    statusBadge.className = "pill pill-warning card-status-badge";
    statusBadge.textContent = `要確認 (${warnings.length})`;
  }
}

function getFieldsForRecord(record) {
  if (record.dataset === "openai/gsm8k") {
    return [
      { key: "question", label: "question (問題文)", large: false, placeholder: "問題文を自然な日本語に翻訳・調整…" },
      {
        key: "answer",
        label: "answer (解説・最終答え)",
        large: true,
        placeholder: record.metadata?.expected_answer
          ? `解説文を入力し、最終行は #### ${record.metadata.expected_answer} にしてください`
          : "解説文と最終行 #### <答え> を入力…",
      },
    ];
  }
  if (record.dataset === "databricks/databricks-dolly-15k") {
    const hasCtx = Boolean(String(record.fields?.context ?? "").trim());
    const fields = [
      { key: "instruction", label: "instruction (指示・質問)", large: false, placeholder: "指示文を日本語に翻訳・調整…" },
    ];
    if (hasCtx) {
      fields.push({
        key: "context",
        label: "context (前提文)",
        large: true,
        placeholder: "前提テキストを日本語に翻訳…",
      });
    }
    fields.push({
      key: "response",
      label: "response (回答)",
      large: true,
      placeholder: "目標の文体スタイルに合わせて回答を作成…",
    });
    return fields;
  }
  return Object.keys(record.fields || {}).map((k) => ({
    key: k,
    label: k,
    large: true,
    placeholder: `${k} の改変テキストを入力…`,
  }));
}

function updateBatchDescriptionUi() {
  if (!el.inputBatchDescription) return;
  const val = el.inputBatchDescription.value || "";
  el.batchDescriptionCount.textContent = `${val.length} 文字`;
  el.inputBatchDescription.style.height = "auto";
  el.inputBatchDescription.style.height = `${Math.max(62, el.inputBatchDescription.scrollHeight + 4)}px`;
}

function renderAll() {
  const hasItems = state.items.length > 0;
  el.emptyState.classList.toggle("hidden", hasItems);
  el.batchDescriptionCard.classList.toggle("hidden", !hasItems);
  if (hasItems) {
    requestAnimationFrame(updateBatchDescriptionUi);
  }
  renderProvenance();
  renderCardNav();
  renderSubmitBar();

  el.examplesList.innerHTML = "";
  state.items.forEach((item, idx) => {
    const rec = item.record;
    const card = document.createElement("article");
    card.id = `card-${idx}`;
    card.className = `example-card${item.submitted ? " card-submitted" : ""}`;

    const metaChips = [];
    if (rec.metadata?.expected_answer !== undefined && rec.metadata?.expected_answer !== null) {
      metaChips.push(`<span class="pill pill-success">正解: #### ${escapeHtml(rec.metadata.expected_answer)}</span>`);
    }
    if (rec.metadata?.category) {
      metaChips.push(`<span class="pill pill-mode">${escapeHtml(rec.metadata.category)}</span>`);
    }
    if (item.assisted_by_gemma) {
      const mShort = (item.assist_model || "gemma").split("/").pop();
      metaChips.push(`<span class="pill pill-seed">✨ ${escapeHtml(mShort)}</span>`);
    }

    const fields = getFieldsForRecord(rec);
    const fieldRowsHtml = fields
      .map((f) => {
        const srcVal = rec.fields?.[f.key] ?? "";
        const targetVal = item.handcrafted?.[f.key] ?? "";
        const formattedSource =
          rec.dataset === "openai/gsm8k" && f.key === "answer"
            ? formatGsm8kSourceAnswer(srcVal)
            : escapeHtml(srcVal);

        const showInsertFinalBtn =
          rec.dataset === "openai/gsm8k" &&
          f.key === "answer" &&
          rec.metadata?.expected_answer !== undefined &&
          rec.metadata?.expected_answer !== null;

        return `
          <div class="field-pair-row">
            <div class="source-pane">
              <div class="pane-field-header">
                <span class="field-tag">${escapeHtml(f.label)}</span>
                <span class="char-count">${srcVal.length} chars</span>
              </div>
              <pre class="source-text">${formattedSource}</pre>
            </div>
            <div class="target-pane">
              <div class="pane-field-header">
                <span class="field-tag">${escapeHtml(f.label)}</span>
                <span class="char-count" data-char-count="${escapeHtml(f.key)}">${targetVal.length} 文字</span>
              </div>
              <textarea
                class="target-textarea${f.large ? " textarea-large" : ""}"
                data-field-key="${escapeHtml(f.key)}"
                placeholder="${escapeHtml(f.placeholder)}"
              >${escapeHtml(targetVal)}</textarea>
              <div class="field-helper-row">
                ${
                  showInsertFinalBtn
                    ? `<button type="button" class="btn btn-ghost btn-sm btn-insert-final" data-expected="${escapeHtml(
                        rec.metadata.expected_answer
                      )}">+ 末尾に #### ${escapeHtml(rec.metadata.expected_answer)} を挿入</button>`
                    : "<span></span>"
                }
              </div>
            </div>
          </div>
        `;
      })
      .join("");

    card.innerHTML = `
      <div class="card-header">
        <div class="card-meta">
          <span class="card-order">#${idx + 1}</span>
          <span class="record-id-chip">${escapeHtml(rec.record_id)}</span>
          <span class="pill pill-neutral">ID: ${rec.index}</span>
          ${metaChips.join("")}
          <span class="pill pill-neutral card-status-badge">未入力</span>
        </div>
        <div class="card-actions">
          <button type="button" class="btn btn-accent btn-sm btn-translate-one" ${
            item.translating || state.isBusyGlobal ? "disabled" : ""
          }>
            ${item.translating ? '<span class="spinner"></span> 翻訳中…' : "✨ Gemma簡易翻訳"}
          </button>
          <button type="button" class="btn btn-ghost btn-sm btn-copy-source">原文コピー</button>
          <button type="button" class="btn btn-ghost btn-sm btn-clear-one">クリア</button>
          <button type="button" class="btn btn-danger-ghost btn-sm btn-remove-one" title="この例を一覧から除外">除外</button>
        </div>
      </div>
      <div class="columns-header">
        <div>原文 (Source)</div>
        <div>改変・日本語 (Handcrafted)</div>
      </div>
      ${fieldRowsHtml}
      <div class="card-footer">
        <div class="validation-box"></div>
        <div class="note-row">
          <label for="note-${idx}">メモ</label>
          <input
            id="note-${idx}"
            class="note-input"
            type="text"
            placeholder="文体ポイントや判断メモ（任意）"
            value="${escapeHtml(item.note || "")}"
          />
        </div>
      </div>
    `;

    // Bind textarea events
    card.querySelectorAll(".target-textarea").forEach((ta) => {
      const key = ta.dataset.fieldKey;
      requestAnimationFrame(() => autoResizeTextarea(ta));
      ta.addEventListener("input", () => {
        item.handcrafted[key] = ta.value;
        item.submitted = false;
        card.classList.remove("card-submitted");
        const counter = card.querySelector(`[data-char-count="${CSS.escape(key)}"]`);
        if (counter) counter.textContent = `${ta.value.length} 文字`;
        autoResizeTextarea(ta);
        renderCardValidation(card, item);
        renderCardNav();
        renderSubmitBar();
        saveDraftToLocalStorage();
      });
    });

    // Insert GSM8K #### final answer helper
    const insertBtn = card.querySelector(".btn-insert-final");
    if (insertBtn) {
      insertBtn.addEventListener("click", () => {
        const expected = insertBtn.dataset.expected;
        const ta = card.querySelector('textarea[data-field-key="answer"]');
        if (!ta) return;
        const current = ta.value.trimEnd();
        ta.value = current ? `${current}\n#### ${expected}` : `#### ${expected}`;
        ta.dispatchEvent(new Event("input"));
        ta.focus();
      });
    }

    // Note input
    const noteInput = card.querySelector(".note-input");
    noteInput.addEventListener("input", () => {
      item.note = noteInput.value;
      saveDraftToLocalStorage();
    });

    // Translate single card
    card.querySelector(".btn-translate-one").addEventListener("click", () => {
      handleTranslateSingle(idx);
    });

    // Copy source to target
    card.querySelector(".btn-copy-source").addEventListener("click", () => {
      for (const f of fields) {
        item.handcrafted[f.key] = rec.fields?.[f.key] ?? "";
      }
      item.submitted = false;
      renderAll();
      saveDraftToLocalStorage();
      showToast(`#${idx + 1} の原文を右エディタへコピーしました`, "info", 2200);
    });

    // Clear single card
    card.querySelector(".btn-clear-one").addEventListener("click", () => {
      for (const f of fields) {
        item.handcrafted[f.key] = "";
      }
      item.note = "";
      item.assisted_by_gemma = false;
      item.assist_model = null;
      item.assist_style = null;
      item.submitted = false;
      renderAll();
      saveDraftToLocalStorage();
    });

    // Remove card from batch
    card.querySelector(".btn-remove-one").addEventListener("click", () => {
      state.items.splice(idx, 1);
      if (state.sampling.mode === "random") {
        state.sampling.mode = "random_edited";
      }
      state.sampling.resolved_indices = state.items.map((it) => it.record.index);
      state.sampling.resolved_record_ids = state.items.map((it) => it.record.record_id);
      state.sampling.count = state.items.length;
      el.inputIds.value = state.items.map((it) => it.record.index).join(", ");
      renderAll();
      saveDraftToLocalStorage();
    });

    renderCardValidation(card, item);
    el.examplesList.appendChild(card);
  });
}

async function handleSampleRandom() {
  const spec = getCurrentDatasetSpec();
  if (!spec.dataset) {
    showToast("データセットを指定してください", "warning");
    return;
  }
  const seed = Number.parseInt(el.inputSeed.value, 10);
  const count = Number.parseInt(el.inputCount.value, 10);
  if (Number.isNaN(seed)) {
    showToast("Seed値には整数を入力してください", "warning");
    return;
  }
  if (Number.isNaN(count) || count < 1 || count > 100) {
    showToast("件数は 1 〜 100 の整数を指定してください", "warning");
    return;
  }

  el.btnSampleRandom.disabled = true;
  el.btnSampleRandom.innerHTML = '<span class="spinner"></span> 抽出中…';
  try {
    const res = await apiRequest("/api/dataset/sample", {
      method: "POST",
      body: JSON.stringify({ ...spec, seed, count }),
    });
    state.datasetInfo = res.dataset_info;
    renderDatasetInfo(res.dataset_info);
    loadRecordsIntoWorkspace(res.records, res.sampling, { preserveExisting: false });
    showToast(
      `Seed ${seed} で ${res.records.length} 件をランダム抽出しました`,
      "success"
    );
  } catch (err) {
    showToast(`ランダム抽出に失敗: ${err.message}`, "error");
  } finally {
    el.btnSampleRandom.disabled = false;
    el.btnSampleRandom.textContent = "ランダムID発行して読込";
  }
}

async function handleFetchByIds() {
  const spec = getCurrentDatasetSpec();
  if (!spec.dataset) {
    showToast("データセットを指定してください", "warning");
    return;
  }
  const rawIds = el.inputIds.value.trim();
  if (!rawIds) {
    showToast("抽出するIDを入力してください（例: 0, 5, 42 または 0-4）", "warning");
    return;
  }

  el.btnFetchIds.disabled = true;
  el.btnFetchIds.innerHTML = '<span class="spinner"></span> 読込中…';
  try {
    const res = await apiRequest("/api/dataset/fetch", {
      method: "POST",
      body: JSON.stringify({ ...spec, ids: rawIds }),
    });
    state.datasetInfo = res.dataset_info;
    renderDatasetInfo(res.dataset_info);

    if (!res.records.length) {
      showToast("一致するレコードが見つかりませんでした", "warning");
      return;
    }

    const prevSeed = state.sampling.seed;
    const prevIndices = new Set(state.sampling.resolved_indices || []);
    const newIndices = res.records.map((r) => r.index);
    const hasSeedOverlap =
      prevSeed !== null &&
      prevSeed !== undefined &&
      state.sampling.mode !== "manual" &&
      newIndices.some((idx) => prevIndices.has(idx));
    const exactSameRandom =
      hasSeedOverlap &&
      state.sampling.mode === "random" &&
      newIndices.length === prevIndices.size &&
      newIndices.every((idx) => prevIndices.has(idx));

    const samplingMeta = {
      mode: exactSameRandom ? "random" : hasSeedOverlap ? "random_edited" : "manual",
      seed: hasSeedOverlap ? prevSeed : null,
      count: res.records.length,
      requested_ids: res.requested_ids,
      resolved_indices: newIndices,
      resolved_record_ids: res.records.map((r) => r.record_id),
      candidate_pool_size: res.dataset_info?.filtered_records || res.records.length,
      algorithm: state.config?.sampling_algorithm || "sparse_fisher_yates_v1",
    };

    loadRecordsIntoWorkspace(res.records, samplingMeta, { preserveExisting: true });

    if (res.missing_ids && res.missing_ids.length > 0) {
      showBanner(
        `見つからなかったIDがあります: <code>${escapeHtml(res.missing_ids.join(", "))}</code>（取得できた ${res.records.length} 件を表示中）`,
        "warning"
      );
    } else {
      showToast(`指定IDで ${res.records.length} 件を読み込みました`, "success");
    }
  } catch (err) {
    showToast(`ID読込に失敗: ${err.message}`, "error");
  } finally {
    el.btnFetchIds.disabled = false;
    el.btnFetchIds.textContent = "ID指定で読込";
  }
}

async function handleTranslateSingle(idx) {
  const item = state.items[idx];
  if (!item || state.isBusyGlobal) return;

  if (isItemFilled(item)) {
    const confirmed = await openModal({
      title: `#${idx + 1} を Gemma 簡易翻訳で上書きしますか？`,
      bodyHtml:
        "<p>右側のエディタに既にテキストが入力されています。Gemma による簡易翻訳結果で上書きしてよろしいですか？</p>",
      buttons: [
        { label: "キャンセル", value: false, className: "btn-secondary" },
        { label: "上書きして翻訳", value: true, className: "btn-accent" },
      ],
    });
    if (!confirmed) return;
  }

  item.translating = true;
  state.isBusyGlobal = true;
  const model = el.selectModel.value;
  const style = el.selectStyle.value;
  updateEngineStatusUI({ busy: true }, `Gemma (${model}) で #${idx + 1} を翻訳中…`);
  renderAll();

  try {
    const res = await apiRequest("/api/translate", {
      method: "POST",
      body: JSON.stringify({
        records: [item.record],
        model,
        style,
      }),
    });
    const tr = res.results?.[0];
    if (tr) {
      item.handcrafted = { ...item.handcrafted, ...tr.translated };
      item.assisted_by_gemma = true;
      item.assist_model = tr.model;
      item.assist_style = tr.style;
      item.submitted = false;
      if (tr.warnings && tr.warnings.length > 0) {
        showToast(
          `#${idx + 1} を翻訳しました（${tr.elapsed_sec}s / 警告 ${tr.warnings.length} 件あり）`,
          "warning",
          4500
        );
      } else {
        showToast(`#${idx + 1} の Gemma 簡易翻訳が完了しました (${tr.elapsed_sec}s)`, "success");
      }
    }
    updateEngineStatusUI(res.engine_status);
  } catch (err) {
    showToast(`Gemma 翻訳エラー: ${err.message}`, "error", 5000);
    await refreshEngineStatus();
  } finally {
    item.translating = false;
    state.isBusyGlobal = false;
    renderAll();
    saveDraftToLocalStorage();
  }
}

async function handleTranslateEmptyBatch() {
  if (state.isBusyGlobal || state.items.length === 0) return;
  let targetIndices = state.items
    .map((it, i) => (!isItemFilled(it) ? i : -1))
    .filter((i) => i >= 0);

  if (targetIndices.length === 0) {
    const confirmAll = await openModal({
      title: "全件を Gemma で再翻訳しますか？",
      bodyHtml:
        "<p>すべての例に既に入力があります。全件を Gemma の簡易翻訳で上書きしますか？</p>",
      buttons: [
        { label: "キャンセル", value: false, className: "btn-secondary" },
        { label: "全件を上書き翻訳", value: true, className: "btn-accent" },
      ],
    });
    if (!confirmAll) return;
    targetIndices = state.items.map((_, i) => i);
  }

  state.isBusyGlobal = true;
  targetIndices.forEach((i) => {
    state.items[i].translating = true;
  });
  const model = el.selectModel.value;
  const style = el.selectStyle.value;
  updateEngineStatusUI(
    { busy: true },
    `Gemma (${model}) で ${targetIndices.length} 件を一括翻訳中…`
  );
  renderAll();

  try {
    const recordsToTranslate = targetIndices.map((i) => state.items[i].record);
    const res = await apiRequest("/api/translate", {
      method: "POST",
      body: JSON.stringify({
        records: recordsToTranslate,
        model,
        style,
      }),
    });
    const byId = new Map((res.results || []).map((r) => [r.record_id, r]));
    for (const i of targetIndices) {
      const item = state.items[i];
      const tr = byId.get(item.record.record_id);
      if (tr) {
        item.handcrafted = { ...item.handcrafted, ...tr.translated };
        item.assisted_by_gemma = true;
        item.assist_model = tr.model;
        item.assist_style = tr.style;
        item.submitted = false;
      }
    }
    updateEngineStatusUI(res.engine_status);
    showToast(`${targetIndices.length} 件の Gemma 簡易翻訳が完了しました`, "success");
  } catch (err) {
    showToast(`一括翻訳エラー: ${err.message}`, "error", 5000);
    await refreshEngineStatus();
  } finally {
    targetIndices.forEach((i) => {
      if (state.items[i]) state.items[i].translating = false;
    });
    state.isBusyGlobal = false;
    renderAll();
    saveDraftToLocalStorage();
  }
}

async function refreshEngineStatus() {
  try {
    const status = await apiRequest("/api/model/status");
    updateEngineStatusUI(status);
  } catch {
    // ignore
  }
}

async function handleUnloadModel() {
  try {
    const res = await apiRequest("/api/model/unload", { method: "POST", body: "{}" });
    updateEngineStatusUI(res.engine_status);
    showToast("Gemma モデルをメモリから解放しました", "info");
  } catch (err) {
    showToast(`メモリ解放エラー: ${err.message}`, "error");
  }
}

async function handleSubmit() {
  if (state.items.length === 0) return;

  const filledItems = state.items.filter(isItemFilled);
  const emptyCount = state.items.length - filledItems.length;

  if (filledItems.length === 0) {
    showToast("入力済みのサンプルがありません。右側エディタに入力してから Submit してください。", "warning");
    return;
  }

  const warningList = [];
  for (const item of filledItems) {
    const w = validateItemLocally(item);
    if (w.length > 0) {
      warningList.push(`ID ${item.record.index}: ${w.join(" / ")}`);
    }
  }

  if (emptyCount > 0 || warningList.length > 0) {
    const parts = [];
    if (emptyCount > 0) {
      parts.push(`<p>未入力の例が <strong>${emptyCount} 件</strong> あります（入力済みの <strong>${filledItems.length} 件</strong> のみを保存します）。</p>`);
    }
    if (warningList.length > 0) {
      parts.push(
        `<p>品質チェックの警告が <strong>${warningList.length} 件</strong> あります:</p><ul>${warningList
          .slice(0, 6)
          .map((w) => `<li>${escapeHtml(w)}</li>`)
          .join("")}${warningList.length > 6 ? `<li>…ほか ${warningList.length - 6} 件</li>` : ""}</ul>`
      );
    }
    const proceed = await openModal({
      title: "Submit の確認",
      bodyHtml: parts.join(""),
      buttons: [
        { label: "戻って修正", value: false, className: "btn-secondary" },
        {
          label: `このまま ${filledItems.length} 件を Submit`,
          value: true,
          className: "btn-submit",
        },
      ],
    });
    if (!proceed) return;
  }

  const spec = getCurrentDatasetSpec();
  const payload = {
    batch_name: el.inputBatchName.value.trim(),
    description: el.inputBatchDescription.value.trim(),
    dataset: spec.dataset || filledItems[0].record.dataset,
    dataset_config: spec.dataset_config,
    split: spec.split,
    category: spec.category,
    style: el.selectStyle.value || "casual_ja",
    sampling: {
      ...state.sampling,
      count: filledItems.length,
      resolved_indices: filledItems.map((it) => it.record.index),
      resolved_record_ids: filledItems.map((it) => it.record.record_id),
    },
    examples: filledItems.map((it) => ({
      record_id: it.record.record_id,
      dataset: it.record.dataset,
      split: it.record.split,
      index: it.record.index,
      source: it.record.fields,
      handcrafted: it.handcrafted,
      note: it.note || "",
      assisted_by_gemma: it.assisted_by_gemma,
      assist_model: it.assist_model,
      assist_style: it.assist_style,
      validation_warnings: validateItemLocally(it),
      metadata: it.record.metadata || {},
    })),
  };

  el.btnSubmit.disabled = true;
  el.btnSubmit.innerHTML = '<span class="spinner"></span> 保存中…';
  try {
    const res = await apiRequest("/api/submissions", {
      method: "POST",
      body: JSON.stringify(payload),
    });

    filledItems.forEach((it) => {
      it.submitted = true;
    });
    renderAll();
    saveDraftToLocalStorage();
    await refreshSubmissionsHistory();

    const seedLabel =
      res.summary.seed !== null && res.summary.seed !== undefined
        ? `Seed: <code>${res.summary.seed}</code> (${escapeHtml(res.summary.sampling_mode)})`
        : `モード: <code>${escapeHtml(res.summary.sampling_mode)}</code>`;

    showBanner(
      `<strong>${res.summary.count} 件の Handcrafted Example を保存しました！</strong><br/>` +
        `Submission ID: <code>${escapeHtml(res.summary.submission_id)}</code> / ${seedLabel}<br/>` +
        `バッチJSON: <code>${escapeHtml(res.files.batch_json)}</code><br/>` +
        `JSONL追記: <code>${escapeHtml(res.files.handcrafted_jsonl)}</code>`,
      "success"
    );
    showToast(`${res.summary.count} 件を保存しました`, "success");
    window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (err) {
    showToast(`Submit に失敗しました: ${err.message}`, "error", 5000);
  } finally {
    el.btnSubmit.disabled = false;
    el.btnSubmit.textContent = "Submit（保存）";
  }
}

function buildMarkdownExport() {
  const spec = getCurrentDatasetSpec();
  const desc = el.inputBatchDescription.value.trim();
  const header = [
    `# Handcrafted Examples (${el.inputBatchName.value.trim() || "draft"})`,
    "",
    `- Dataset: \`${spec.dataset}\` (split=\`${spec.split}\`${spec.dataset_config ? `, config=\`${spec.dataset_config}\`` : ""}${spec.category ? `, category=\`${spec.category}\`` : ""})`,
    `- Style: \`${el.selectStyle.value}\``,
    `- Sampling: \`${state.sampling.mode}\`${state.sampling.seed !== null && state.sampling.seed !== undefined ? ` / seed=\`${state.sampling.seed}\`` : ""}`,
    `- IDs: \`${state.items.map((it) => it.record.index).join(", ")}\``,
    ...(desc ? ["", "### Description", "", desc] : []),
    "",
  ];

  const blocks = state.items.map((it, idx) => {
    const lines = [`## Example #${idx + 1} (\`${it.record.record_id}\`)`, ""];
    lines.push("### Source");
    for (const [k, v] of Object.entries(it.record.fields || {})) {
      if (v || k !== "context") {
        lines.push(`- **${k}**:`, "", "```text", v, "```", "");
      }
    }
    lines.push("### Handcrafted");
    for (const [k, v] of Object.entries(it.handcrafted || {})) {
      if (v || k !== "context") {
        lines.push(`- **${k}**:`, "", "```text", v, "```", "");
      }
    }
    if (it.note) {
      lines.push(`> Note: ${it.note}`, "");
    }
    return lines.join("\n");
  });

  return [...header, ...blocks].join("\n");
}

async function handleCopyMarkdown() {
  if (state.items.length === 0) return;
  const md = buildMarkdownExport();
  try {
    await navigator.clipboard.writeText(md);
    showToast("Markdown形式でクリップボードにコピーしました", "success");
  } catch {
    showToast("クリップボードへのコピーに失敗しました", "error");
  }
}

function handleDownloadJson() {
  if (state.items.length === 0) return;
  const spec = getCurrentDatasetSpec();
  const data = {
    batch_name: el.inputBatchName.value.trim(),
    description: el.inputBatchDescription.value.trim(),
    dataset: spec.dataset,
    dataset_config: spec.dataset_config,
    split: spec.split,
    category: spec.category,
    style: el.selectStyle.value,
    sampling: state.sampling,
    examples: state.items.map((it) => ({
      record_id: it.record.record_id,
      index: it.record.index,
      source: it.record.fields,
      handcrafted: it.handcrafted,
      note: it.note,
      assisted_by_gemma: it.assisted_by_gemma,
      assist_model: it.assist_model,
      assist_style: it.assist_style,
      metadata: it.record.metadata,
    })),
  };
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${(el.inputBatchName.value.trim() || "handcrafted_examples").replace(/[^a-zA-Z0-9_-]/g, "_")}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

async function refreshSubmissionsHistory() {
  try {
    const res = await apiRequest("/api/submissions");
    state.submissions = res.submissions || [];
    state.submissionsMeta = res;
    el.historyCountBadge.textContent = String(state.submissions.length);
    el.historyOutputDir.textContent = res.output_dir || "";
    renderHistoryList();
  } catch {
    // ignore
  }
}

function renderHistoryList() {
  if (!state.submissions.length) {
    el.historyList.innerHTML =
      '<div class="info-chip">まだ保存されたバッチはありません。作成後に Submit を押すとここに履歴が記録されます。</div>';
    return;
  }

  el.historyList.innerHTML = state.submissions
    .map((s) => {
      const dt = new Date(s.created_at).toLocaleString("ja-JP");
      const seedBadge =
        s.seed !== null && s.seed !== undefined
          ? `<span class="pill pill-seed">Seed: ${s.seed}</span>`
          : `<span class="pill pill-neutral">手動ID</span>`;
      return `
        <div class="history-item">
          <div class="history-item-head">
            <span class="history-item-title">${escapeHtml(s.batch_name)}</span>
            <span class="pill pill-success">${s.count} 件</span>
          </div>
          <div class="history-item-meta">
            <span>${escapeHtml(s.dataset)} (${escapeHtml(s.split)})</span>
            <span>/ ${escapeHtml(s.style)}</span>
            ${seedBadge}
            <span>${escapeHtml(dt)}</span>
          </div>
          ${s.description ? `<div class="history-item-desc">${escapeHtml(s.description)}</div>` : ""}
          <div class="history-item-ids">IDs: ${escapeHtml((s.indices || []).join(", "))}</div>
          <div class="history-item-actions">
            <button type="button" class="btn btn-secondary btn-sm btn-load-submission" data-sub-id="${escapeHtml(s.submission_id)}">
              編集画面へ再読込
            </button>
            ${
              s.seed !== null && s.seed !== undefined
                ? `<button type="button" class="btn btn-ghost btn-sm btn-reproduce-seed" data-sub-id="${escapeHtml(s.submission_id)}">
                     同じSeedで再抽出
                   </button>`
                : ""
            }
          </div>
        </div>
      `;
    })
    .join("");

  el.historyList.querySelectorAll(".btn-load-submission").forEach((btn) => {
    btn.addEventListener("click", () => loadSubmissionIntoEditor(btn.dataset.subId));
  });
  el.historyList.querySelectorAll(".btn-reproduce-seed").forEach((btn) => {
    btn.addEventListener("click", () => reproduceSubmissionSeed(btn.dataset.subId));
  });
}

function applyDatasetSelectionToControls({ dataset, dataset_config, split, category }) {
  const knownIds = (state.config?.datasets || []).map((d) => d.id);
  if (knownIds.includes(dataset)) {
    el.selectDataset.value = dataset;
  } else {
    el.selectDataset.value = "__local_jsonl__";
    el.inputLocalPath.value = dataset;
  }
  syncDatasetDependentControls(false);
  if (dataset_config && !el.groupDatasetConfig.classList.contains("hidden")) {
    el.selectConfig.value = dataset_config;
  }
  if (split) {
    el.selectSplit.value = split;
  }
  if (category && !el.groupCategory.classList.contains("hidden")) {
    const exists = [...el.selectCategory.options].some((o) => o.value === category);
    if (!exists) {
      const opt = document.createElement("option");
      opt.value = category;
      opt.textContent = category;
      el.selectCategory.appendChild(opt);
    }
    el.selectCategory.value = category;
  }
}

async function loadSubmissionIntoEditor(submissionId) {
  try {
    const sub = await apiRequest(`/api/submissions/${encodeURIComponent(submissionId)}`);
    applyDatasetSelectionToControls(sub);
    if (sub.style) {
      const hasStyle = [...el.selectStyle.options].some((o) => o.value === sub.style);
      if (hasStyle) el.selectStyle.value = sub.style;
    }
    if (sub.sampling?.seed !== null && sub.sampling?.seed !== undefined) {
      el.inputSeed.value = String(sub.sampling.seed);
    }
    el.inputCount.value = String(sub.examples.length);
    el.inputBatchName.value = sub.batch_name;
    el.inputBatchDescription.value = sub.description || "";
    updateBatchDescriptionUi();
    state.batchNameTouched = true;
    state.sampling = sub.sampling;
    state.items = sub.examples.map((ex) => ({
      record: {
        record_id: ex.record_id,
        dataset: ex.dataset,
        split: ex.split,
        index: ex.index,
        fields: ex.source,
        metadata: ex.metadata || {},
      },
      handcrafted: ex.handcrafted || {},
      note: ex.note || "",
      assisted_by_gemma: Boolean(ex.assisted_by_gemma),
      assist_model: ex.assist_model || null,
      assist_style: ex.assist_style || null,
      translating: false,
      submitted: true,
    }));
    el.inputIds.value = sub.examples.map((ex) => ex.index).join(", ");
    el.historyOverlay.classList.add("hidden");
    renderAll();
    saveDraftToLocalStorage();
    await refreshDatasetInfo();
    showToast(`履歴「${sub.batch_name}」を編集画面へ読み込みました`, "success");
  } catch (err) {
    showToast(`履歴の読込に失敗: ${err.message}`, "error");
  }
}

async function reproduceSubmissionSeed(submissionId) {
  const summary = state.submissions.find((s) => s.submission_id === submissionId);
  if (!summary || summary.seed === null || summary.seed === undefined) return;
  applyDatasetSelectionToControls(summary);
  el.inputSeed.value = String(summary.seed);
  el.inputCount.value = String(summary.count || 5);
  el.historyOverlay.classList.add("hidden");
  await handleSampleRandom();
}

function cacheDomElements() {
  el.engineStatusPill = $("engine-status-pill");
  el.engineStatusText = $("engine-status-text");
  el.btnUnloadModel = $("btn-unload-model");
  el.btnToggleHistory = $("btn-toggle-history");
  el.historyCountBadge = $("history-count-badge");

  el.selectDataset = $("select-dataset");
  el.groupLocalPath = $("group-local-path");
  el.inputLocalPath = $("input-local-path");
  el.groupDatasetConfig = $("group-dataset-config");
  el.selectConfig = $("select-config");
  el.selectSplit = $("select-split");
  el.groupCategory = $("group-category");
  el.selectCategory = $("select-category");
  el.datasetInfoBox = $("dataset-info-box");

  el.inputSeed = $("input-seed");
  el.btnRollSeed = $("btn-roll-seed");
  el.inputCount = $("input-count");
  el.btnSampleRandom = $("btn-sample-random");
  el.inputIds = $("input-ids");
  el.btnFetchIds = $("btn-fetch-ids");

  el.selectModel = $("select-model");
  el.selectStyle = $("select-style");
  el.btnTranslateEmpty = $("btn-translate-empty");
  el.samplingProvenance = $("sampling-provenance");
  el.provModeBadge = $("prov-mode-badge");
  el.provSeedBadge = $("prov-seed-badge");
  el.provCountBadge = $("prov-count-badge");

  el.cardNav = $("card-nav");
  el.bannerArea = $("banner-area");
  el.emptyState = $("empty-state");
  el.btnQuickRandom = $("btn-quick-random");
  el.btnQuickFirst3 = $("btn-quick-first3");
  el.batchDescriptionCard = $("batch-description-card");
  el.inputBatchDescription = $("input-batch-description");
  el.batchDescriptionCount = $("batch-description-count");
  el.examplesList = $("examples-list");

  el.submitBar = $("submit-bar");
  el.inputBatchName = $("input-batch-name");
  el.submitStats = $("submit-stats");
  el.draftSavedIndicator = $("draft-saved-indicator");
  el.btnCopyMarkdown = $("btn-copy-markdown");
  el.btnDownloadJson = $("btn-download-json");
  el.btnSubmit = $("btn-submit");

  el.historyOverlay = $("history-overlay");
  el.historyOutputDir = $("history-output-dir");
  el.historyList = $("history-list");
  el.btnCloseHistory = $("btn-close-history");

  el.modalOverlay = $("modal-overlay");
  el.modalTitle = $("modal-title");
  el.modalBody = $("modal-body");
  el.modalActions = $("modal-actions");

  el.toastContainer = $("toast-container");
}

function bindEvents() {
  el.selectDataset.addEventListener("change", () => {
    syncDatasetDependentControls(false);
    suggestBatchName();
    refreshDatasetInfo();
  });
  el.inputLocalPath.addEventListener("change", () => {
    suggestBatchName();
    refreshDatasetInfo();
  });
  el.selectConfig.addEventListener("change", () => {
    suggestBatchName();
    refreshDatasetInfo();
  });
  el.selectSplit.addEventListener("change", () => {
    suggestBatchName();
    refreshDatasetInfo();
  });
  el.selectCategory.addEventListener("change", () => {
    suggestBatchName();
    refreshDatasetInfo();
  });
  el.selectStyle.addEventListener("change", () => {
    suggestBatchName();
    saveDraftToLocalStorage();
  });
  el.inputBatchName.addEventListener("input", () => {
    state.batchNameTouched = true;
    saveDraftToLocalStorage();
  });
  el.inputBatchDescription.addEventListener("input", () => {
    updateBatchDescriptionUi();
    saveDraftToLocalStorage();
  });

  el.btnRollSeed.addEventListener("click", () => {
    const newSeed = Math.floor(Math.random() * 900000) + 100000;
    el.inputSeed.value = String(newSeed);
    showToast(`新しい Seed 値 (${newSeed}) を発行しました`, "info", 2000);
  });

  el.btnSampleRandom.addEventListener("click", handleSampleRandom);
  el.btnFetchIds.addEventListener("click", handleFetchByIds);
  el.inputIds.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      handleFetchByIds();
    }
  });

  el.btnQuickRandom.addEventListener("click", handleSampleRandom);
  el.btnQuickFirst3.addEventListener("click", () => {
    el.inputIds.value = "0-2";
    handleFetchByIds();
  });

  el.btnTranslateEmpty.addEventListener("click", handleTranslateEmptyBatch);
  el.btnUnloadModel.addEventListener("click", handleUnloadModel);

  el.btnSubmit.addEventListener("click", handleSubmit);
  el.btnCopyMarkdown.addEventListener("click", handleCopyMarkdown);
  el.btnDownloadJson.addEventListener("click", handleDownloadJson);

  el.btnToggleHistory.addEventListener("click", () => {
    refreshSubmissionsHistory();
    el.historyOverlay.classList.remove("hidden");
  });
  el.btnCloseHistory.addEventListener("click", () => {
    el.historyOverlay.classList.add("hidden");
  });
  el.historyOverlay.addEventListener("click", (e) => {
    if (e.target === el.historyOverlay) {
      el.historyOverlay.classList.add("hidden");
    }
  });
}

async function init() {
  cacheDomElements();
  bindEvents();

  try {
    const cfg = await apiRequest("/api/config");
    state.config = cfg;

    el.selectDataset.innerHTML = cfg.datasets
      .map((d) => `<option value="${escapeHtml(d.id)}">${escapeHtml(d.label)}</option>`)
      .join("");

    el.selectModel.innerHTML = cfg.models
      .map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.label)}</option>`)
      .join("");

    el.selectStyle.innerHTML = cfg.styles
      .map(
        (s) =>
          `<option value="${escapeHtml(s.id)}" title="${escapeHtml(s.description)}">${escapeHtml(
            s.name
          )}</option>`
      )
      .join("");

    // Apply server defaults
    const defs = cfg.defaults || {};
    applyDatasetSelectionToControls({
      dataset: defs.dataset || "openai/gsm8k",
      dataset_config: defs.dataset_config,
      split: defs.split || "train",
      category: null,
    });
    if (defs.model) el.selectModel.value = defs.model;
    if (defs.style) el.selectStyle.value = defs.style;
    updateEngineStatusUI(cfg.engine_status);

    await refreshSubmissionsHistory();

    const restored = tryRestoreDraft();
    await refreshDatasetInfo();
    if (!restored) {
      suggestBatchName();
      renderAll();
    }
  } catch (err) {
    showBanner(`初期化に失敗しました: ${escapeHtml(err.message)}`, "error");
  }
}

document.addEventListener("DOMContentLoaded", init);
