const formulaEl = document.querySelector("#formula");
const baseEl = document.querySelector("#base");
const outputEl = document.querySelector("#output");
const baseSummaryEl = document.querySelector("#baseSummary");
const stageSummaryEl = document.querySelector("#stageSummary");
const crossSummaryEl = document.querySelector("#crossSummary");
const f2lSummaryEl = document.querySelector("#f2lSummary");
const candidateSummaryEl = document.querySelector("#candidateSummary");
const solveStatusEl = document.querySelector("#solveStatus");
const analyzeBtn = document.querySelector("#analyze");

const STAGES = [
  ["C", "Cross"],
  ["F", "F2L"],
  ["O", "OLL"],
  ["P", "PLL"],
];
const CROSS_ORDER = ["DF", "DR", "DB", "DL"];
const F2L_ORDER = ["DFR", "DRB", "DBL", "DLF"];

function esc(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function pointText(point) {
  if (!point) return "暂未完成";
  return `第 ${point.token_index} 步 · ${esc(point.token)}`;
}

function compactPoint(point) {
  if (!point) return "未完成";
  return `#${point.token_index} ${esc(point.token)}`;
}

function vectorText(vec) {
  if (!Array.isArray(vec)) return "-";
  return `[${vec.join(", ")}]`;
}

function renderBase(data) {
  const selected = data.selected || {};
  const auto = selected.auto_detection || {};
  const viewAxes = data.visual_frames?.[0]?.view_axes || {};
  const detectedText = auto.detected ? "自动判断" : "手动指定";
  const basis = selected.basis || {};

  solveStatusEl.textContent = data.final_solved ? "最终复原" : "未完全复原";
  solveStatusEl.className = `pill ${data.final_solved ? "ok" : "warn"}`;

  baseSummaryEl.innerHTML = `
    <div class="base-card">
      <div class="big-color">${esc(selected.base_color_zh || "?")}</div>
      <div>
        <strong>${detectedText}：${esc(selected.base_color || "unknown")} 底</strong>
        <div class="meta">底面来源：${esc(auto.bottom_face || selected.basis_faces?.D || "-")}</div>
        <div class="meta">步数：${data.token_count || 0} · 逆推后再复原：${data.final_solved ? "成功" : "失败"}</div>
      </div>
    </div>
    <div class="kv-grid">
      <div><span>D 面</span><strong>${esc(basis.D || "-")}</strong></div>
      <div><span>U 面</span><strong>${esc(basis.U || "-")}</strong></div>
      <div><span>F 面</span><strong>${esc(basis.F || "-")}</strong></div>
      <div><span>view y</span><strong>${esc(vectorText(viewAxes.y))}</strong></div>
    </div>
  `;
}

function renderStages(data) {
  const milestones = data.selected?.milestones || {};
  stageSummaryEl.innerHTML = STAGES
    .map(
      ([stage, name]) => `
        <div class="stage-card ${milestones[stage] ? "done" : "pending"}">
          <div class="stage-badge">${stage}</div>
          <div>
            <strong>${name}</strong>
            <div class="meta">${pointText(milestones[stage])}</div>
          </div>
        </div>
      `,
    )
    .join("");
}

function renderGoalList(target, goals, order, type) {
  target.innerHTML = order
    .map((slot) => {
      const goal = goals?.[slot] || {};
      const done = Boolean(goal.completed_at);
      const edge = goal.edge_slot ? `<div class="meta">棱槽：${esc(goal.edge_slot)}</div>` : "";
      return `
        <div class="goal-card ${done ? "done" : "pending"}">
          <div class="goal-top">
            <span class="slot">${esc(goal.slot || slot)}</span>
            <span class="goal-state">${done ? "已完成" : "未完成"}</span>
          </div>
          <strong>${esc(goal.label || type)}</strong>
          ${edge}
          <div class="meta">${pointText(goal.completed_at)}</div>
        </div>
      `;
    })
    .join("");
}

function renderCandidates(data) {
  const candidates = data.base_candidates || [];
  if (!candidates.length) {
    candidateSummaryEl.innerHTML = `<div class="empty">当前是手动底色模式，没有候选比较。</div>`;
    return;
  }
  candidateSummaryEl.innerHTML = candidates
    .map(
      (item, index) => `
        <div class="candidate-card ${index === 0 ? "selected" : ""}">
          <div class="candidate-head">
            <strong>${esc(item.base_color_zh)}底</strong>
            <span>${index === 0 ? "当前采用" : "候选"}</span>
          </div>
          <div class="candidate-row"><span>C</span><b>${compactPoint(item.cross_completed_at)}</b></div>
          <div class="candidate-row"><span>F</span><b>${compactPoint(item.f2l_completed_at)}</b></div>
          <div class="candidate-row"><span>O</span><b>${compactPoint(item.oll_completed_at)}</b></div>
          <div class="candidate-row"><span>P</span><b>${compactPoint(item.pll_completed_at)}</b></div>
        </div>
      `,
    )
    .join("");
}

function renderAll(data) {
  renderBase(data);
  renderStages(data);
  renderGoalList(crossSummaryEl, data.selected?.cross_goals, CROSS_ORDER, "Cross 棱块");
  renderGoalList(f2lSummaryEl, data.selected?.f2l_goals, F2L_ORDER, "F2L 槽");
  renderCandidates(data);
}

function renderError(message) {
  const html = `<div class="empty error">${esc(message)}</div>`;
  baseSummaryEl.innerHTML = html;
  stageSummaryEl.innerHTML = html;
  crossSummaryEl.innerHTML = html;
  f2lSummaryEl.innerHTML = html;
  candidateSummaryEl.innerHTML = html;
  solveStatusEl.textContent = "分析失败";
  solveStatusEl.className = "pill warn";
}

async function analyze() {
  analyzeBtn.disabled = true;
  analyzeBtn.textContent = "分析中";
  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        formula: formulaEl.value,
        base: baseEl.value,
      }),
    });
    const data = await response.json();
    outputEl.textContent = JSON.stringify(data, null, 2);
    if (!response.ok) {
      renderError(data.error || "未知错误");
      return;
    }
    renderAll(data);
  } catch (error) {
    renderError(error.message || error);
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = "分析";
  }
}

analyzeBtn.addEventListener("click", analyze);
analyze();
