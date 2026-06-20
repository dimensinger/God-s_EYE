import { initCubeViewer } from "./cube_viewer.js?v=interactive3";

const formulaInput = document.querySelector("#formulaInput");
const baseSelect = document.querySelector("#baseSelect");
const analyzeBtn = document.querySelector("#analyzeBtn");
const solveStatus = document.querySelector("#solveStatus");
const routeMode = document.querySelector("#routeMode");
const routeName = document.querySelector("#routeName");
const routeMeta = document.querySelector("#routeMeta");
const turnCount = document.querySelector("#turnCount");
const basisTurnCount = document.querySelector("#basisTurnCount");
const tokenCount = document.querySelector("#tokenCount");
const baseInfo = document.querySelector("#baseInfo");
const scrambleLine = document.querySelector("#scrambleLine");
const segmentList = document.querySelector("#segmentList");
const timelineList = document.querySelector("#timelineList");
const routeStats = document.querySelector("#routeStats");
const branchMap = document.querySelector("#branchMap");
const branchCompare = document.querySelector("#branchCompare");
const discardedSummary = document.querySelector("#discardedSummary");
const branchList = document.querySelector("#branchList");
const coachIssueList = document.querySelector("#coachIssueList");
const coachHighlightList = document.querySelector("#coachHighlightList");
const benefitReviewList = document.querySelector("#benefitReviewList");
const crossList = document.querySelector("#crossList");
const f2lList = document.querySelector("#f2lList");
const jsonOutput = document.querySelector("#jsonOutput");
const stepNodeCount = document.querySelector("#stepNodeCount");
const actionPanel = document.querySelector("#actionPanel");
const actionKicker = document.querySelector("#actionKicker");
const actionTitle = document.querySelector("#actionTitle");
const actionBody = document.querySelector("#actionBody");
const actionCloseBtn = document.querySelector("#actionCloseBtn");
const toast = document.querySelector("#toast");
const cubeLoading = document.querySelector("#cubeLoading");
const visiblePlayButton = document.querySelector("#bigPlayBtn");
const stepRange = document.querySelector("#stepRange");
const prevStepBtn = document.querySelector("#prevStepBtn");
const nextStepBtn = document.querySelector("#nextStepBtn");
const jumpEndBtn = document.querySelector("#jumpEndBtn");
const restartBtn = document.querySelector("#restartBtn");
const viewResetBtn = document.querySelector("#viewResetBtn");
const cubeViewer = initCubeViewer({
  container: document.querySelector("#cubeViewer"),
  stepLabel: document.querySelector("#viewerStep"),
  playButton: document.querySelector("#playBtn"),
  range: stepRange,
  highlightToggle: document.querySelector("#highlightModeToggle"),
  shadowToggle: document.querySelector("#shadowModeToggle"),
});

const stages = {
  C: document.querySelector("#stageC"),
  F: document.querySelector("#stageF"),
  O: document.querySelector("#stageO"),
  P: document.querySelector("#stageP"),
};
let currentResult = null;
let activeBranchId = null;
let toastTimer = null;
let isAnalyzing = false;

const samples = [
  { name: "基础触发", formula: "R U R' U'" },
  { name: "含整体转体", formula: "x y z R" },
  {
    name: "长复盘样例",
    formula:
      "L' F' R' B U' B D L D L' D' L' D2 L D L' D' L D' B' R' D' R B",
  },
];

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function formatPoint(point) {
  if (!point) return "未完成";
  return `第 ${point.turn_index} 步 · ${point.token}`;
}

function branchKindText(branch) {
  if (branch.kind === "exact_replacement") return "废步修正";
  if (branch.kind === "exploration") return "推荐分支";
  return "可播放分支";
}

function savedText(branch) {
  if (branch.saved_turns > 0) return `节省 ${branch.saved_turns} 步`;
  if (branch.saved_turns < 0) return `增加 ${Math.abs(branch.saved_turns)} 步`;
  return "步数持平";
}

function showToast(message) {
  window.clearTimeout(toastTimer);
  toast.textContent = message;
  toast.classList.add("show");
  toastTimer = window.setTimeout(() => toast.classList.remove("show"), 2400);
}

function setLoading(message = "") {
  cubeLoading.textContent = message;
  cubeLoading.classList.toggle("show", Boolean(message));
}

function openPanel(kind) {
  const renderers = {
    home: renderHomePanel,
    scan: renderScanPanel,
    replay: renderReplayPanel,
    training: renderReplayPanel,
    analysis: renderAnalysisPanel,
    dictionary: renderDictionaryPanel,
    profile: renderProfilePanel,
    help: renderHelpPanel,
    settings: renderSettingsPanel,
  };
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.panel === kind || (kind === "replay" && tab.dataset.panel === "training"));
  });
  document.querySelectorAll(".feature-card").forEach((card) => {
    card.classList.toggle("active-feature", card.dataset.panel === kind);
  });
  (renderers[kind] || renderHomePanel)();
  if (kind === "home") {
    actionPanel.classList.remove("open");
  } else {
    actionPanel.classList.add("open");
  }
}

function setPanel(kicker, title, html) {
  actionKicker.textContent = kicker;
  actionTitle.textContent = title;
  actionBody.innerHTML = html;
}

function renderHomePanel() {
  setPanel("HOME", "首页", "");
}

function renderFormulaControls() {
  const sampleButtons = samples
    .map(
      (sample) =>
        `<button class="action-chip formula-sample" type="button" data-formula="${escapeHtml(sample.formula)}">${escapeHtml(sample.name)}</button>`,
    )
    .join("");
  return `
    <div class="action-grid">
      <div class="action-field">
        <label for="visibleFormulaInput">复原公式</label>
        <textarea id="visibleFormulaInput" spellcheck="false">${escapeHtml(formulaInput.value)}</textarea>
      </div>
      <div class="action-card">
        <span>底色</span>
        <select id="visibleBaseSelect">
          ${[...baseSelect.options]
            .map((option) => `<option value="${option.value}" ${option.value === baseSelect.value ? "selected" : ""}>${option.textContent}</option>`)
            .join("")}
        </select>
        <div style="height: 12px"></div>
        <span>临时视频识别</span>
        <input id="videoUploadInput" type="file" accept="video/*" />
      </div>
    </div>
    <div class="action-row">
      <button id="visibleAnalyzeBtn" class="action-primary" type="button">解析复盘</button>
      <button id="loadCurrentBtn" class="action-secondary" type="button">读取当前公式</button>
      ${sampleButtons}
    </div>
    <div id="visibleAnalyzeStatus" class="action-card">${escapeHtml(solveStatus.textContent || "等待解析")}</div>
  `;
}

function attachFormulaControls() {
  const visibleFormula = document.querySelector("#visibleFormulaInput");
  const visibleBase = document.querySelector("#visibleBaseSelect");
  const visibleStatus = document.querySelector("#visibleAnalyzeStatus");

  document.querySelector("#visibleAnalyzeBtn")?.addEventListener("click", async () => {
    formulaInput.value = visibleFormula.value.trim();
    baseSelect.value = visibleBase.value;
    visibleStatus.textContent = "正在解析复盘...";
    await analyze();
    visibleStatus.textContent = currentResult
      ? `解析完成：${currentResult.token_count} 个 token，${currentResult.state_turn_count} 个层转`
      : "解析失败，请检查公式。";
    renderAnalysisSummary();
  });

  document.querySelector("#loadCurrentBtn")?.addEventListener("click", () => {
    visibleFormula.value = formulaInput.value;
    visibleBase.value = baseSelect.value;
    showToast("已读取当前公式");
  });

  document.querySelector("#videoUploadInput")?.addEventListener("change", () => {
    showToast("视频识别后端还未接入，当前请先用公式字符串复盘。");
  });

  document.querySelectorAll(".formula-sample").forEach((button) => {
    button.addEventListener("click", () => {
      visibleFormula.value = button.dataset.formula;
      showToast("样例公式已填入");
    });
  });
}

function renderReplayPanel() {
  setPanel("VIDEO REPLAY", "视频复盘", renderFormulaControls() + `<div id="analysisSummary"></div>`);
  attachFormulaControls();
  renderAnalysisSummary();
}

function renderScanPanel() {
  setPanel(
    "SCAN SOLVE",
    "识别求解",
    `
      <div class="action-card">
        <span>扫描求解</span>
        <p>摄像头扫描和视频识别后端还没有接入。第一版先用“上传视频占位 + 手动公式”打通复盘流程。</p>
      </div>
      ${renderFormulaControls()}
      <div id="analysisSummary"></div>
    `,
  );
  attachFormulaControls();
  renderAnalysisSummary();
}

function renderAnalysisSummary() {
  const container = document.querySelector("#analysisSummary");
  if (!container) return;
  if (!currentResult) {
    container.innerHTML = `<div class="action-card">还没有解析结果。</div>`;
    return;
  }
  const selected = currentResult.selected;
  const branchCount = selected.playback_branches?.length || 0;
  container.innerHTML = `
    <div class="summary-list">
      <div class="summary-pill"><span>Token</span><strong>${currentResult.token_count}</strong></div>
      <div class="summary-pill"><span>层转</span><strong>${currentResult.state_turn_count}</strong></div>
      <div class="summary-pill"><span>整体转体</span><strong>${currentResult.basis_turn_count || 0}</strong></div>
      <div class="summary-pill"><span>分支</span><strong>${branchCount}</strong></div>
    </div>
    <div class="records-list">
      ${["C", "F", "O", "P"]
        .map((stage) => `<div class="record-item"><code>${stage}</code><span>${formatPoint(selected.milestones[stage])}</span></div>`)
        .join("")}
    </div>
  `;
}

function renderAnalysisPanel() {
  setPanel(
    "NODE ANALYSIS",
    "节点分析",
    `<div id="analysisSummary"></div>
     <div class="action-row">
       <button id="goCrossBtn" class="action-secondary" type="button">跳到 C</button>
       <button id="goF2lBtn" class="action-secondary" type="button">跳到 F</button>
       <button id="goOllBtn" class="action-secondary" type="button">跳到 O</button>
       <button id="goPllBtn" class="action-secondary" type="button">跳到 P</button>
     </div>`,
  );
  renderAnalysisSummary();
  ["C", "F", "O", "P"].forEach((stage) => {
    const id = { C: "goCrossBtn", F: "goF2lBtn", O: "goOllBtn", P: "goPllBtn" }[stage];
    document.querySelector(`#${id}`)?.addEventListener("click", () => {
      const point = currentResult?.selected?.milestones?.[stage];
      if (!point) return showToast(`${stage} 阶段还未完成`);
      cubeViewer.goTo(point.token_index);
      showToast(`已跳到 ${stage} 阶段完成点`);
    });
  });
}

function renderDictionaryPanel() {
  setPanel(
    "FORMULA LIBRARY",
    "公式库",
    `<div class="dictionary-list">
      ${samples
        .map((sample) => `
          <button class="dictionary-item dict-use" type="button" data-formula="${escapeHtml(sample.formula)}">
            <code>${escapeHtml(sample.formula)}</code>
            <span>${escapeHtml(sample.name)}</span>
          </button>
        `)
        .join("")}
    </div>`,
  );
  document.querySelectorAll(".dict-use").forEach((button) => {
    button.addEventListener("click", () => {
      formulaInput.value = button.dataset.formula;
      openPanel("replay");
      showToast("公式已载入视频复盘");
    });
  });
}

function renderProfilePanel() {
  setPanel(
    "PROFILE",
    "我的",
    `<div class="summary-list">
      <div class="summary-pill"><span>等级</span><strong>Lv.23</strong></div>
      <div class="summary-pill"><span>复盘</span><strong>0</strong></div>
      <div class="summary-pill"><span>收藏</span><strong>3</strong></div>
      <div class="summary-pill"><span>模式</span><strong>CFOP</strong></div>
    </div>
    <div class="action-card">复盘记录后续会接本地历史库；当前版本先保存本次解析状态。</div>`,
  );
}

function renderHelpPanel() {
  setPanel(
    "HELP",
    "帮助",
    `<div class="action-card">
      <span>当前可用操作</span>
      <p>视频复盘可以输入标准公式并播放 3D 复原；节点分析可以跳转 C/F/O/P 完成点；高光/阴影控制当前 CFOP 目标块显示。</p>
    </div>`,
  );
}

function renderSettingsPanel() {
  setPanel(
    "SETTINGS",
    "设置",
    `<div class="action-card">
      <span>显示策略</span>
      <p>魔方窗口右下角可以打开或关闭高光模式、阴影模式。后续会加入配色自定义和播放速度真实绑定。</p>
    </div>`,
  );
}

function setRouteBanner(mode, name, meta, isBranch = false) {
  routeMode.textContent = mode;
  routeName.textContent = name;
  routeMeta.textContent = meta;
  routeMode.closest(".route-now")?.classList.toggle("branching", isBranch);
}

function selectMainline(step = 0) {
  if (!currentResult) return;
  activeBranchId = null;
  cubeViewer.setAnalysis(currentResult);
  if (step) cubeViewer.goTo(step);
  setRouteBanner(
    "主线播放",
    "用户原始公式",
    `${currentResult.state_turn_count} 个层转 · ${currentResult.basis_turn_count || 0} 个整体转体 · ${currentResult.token_count} 个 token`,
  );
  renderBranchMap(currentResult);
  renderBranchCompare(currentResult);
  renderBranches(currentResult);
}

function selectBranch(branch) {
  if (!branch) return;
  activeBranchId = branch.id;
  cubeViewer.setAnalysis(branch, currentResult);
  setRouteBanner(
    branchKindText(branch),
    branch.title,
    `#${branch.start_token_index + 1}-#${branch.end_token_index} · ${savedText(branch)}`,
    true,
  );
  renderBranchMap(currentResult);
  renderBranchCompare(currentResult, branch);
  renderBranches(currentResult);
}

function renderGoal(goal) {
  const done = Boolean(goal.completed_at);
  return `
    <div class="goal ${done ? "done" : ""}">
      <div>
        <div class="goal-name">${goal.label}</div>
        <div class="goal-slot">${goal.slot}${goal.edge_slot ? ` + ${goal.edge_slot}` : ""}</div>
      </div>
      <div class="goal-time">${formatPoint(goal.completed_at)}</div>
    </div>
  `;
}

function setStage(stage, point) {
  const holder = stages[stage];
  const phaseCard = holder.closest(".phase");
  const cfopRow = holder.closest(".cfop-row");
  if (cfopRow) {
    holder.textContent = point ? point.turn_index : "0";
    cfopRow.classList.toggle("done", Boolean(point));
    return;
  }
  holder.textContent = formatPoint(point);
  phaseCard?.classList.toggle("done", Boolean(point));
}

function eventsByToken(events) {
  return events.reduce((groups, event) => {
    const index = event.at?.token_index ?? 0;
    groups[index] ||= [];
    groups[index].push(event);
    return groups;
  }, {});
}

function stageName(stage) {
  return stage === "Solved" ? "完成" : stage;
}

function shortEventLabel(event) {
  if (event.event === "stage_completed") {
    return `${event.stage}${event.skip ? " skip" : " 完成"}`;
  }
  const count = event.goals?.length ?? 0;
  return count > 1 ? `同步 ${count}` : "子目标";
}

function renderSegments(selected) {
  const snapshots = selected.snapshots || [];
  const groups = [];

  for (let index = 1; index < snapshots.length; index += 1) {
    const token = snapshots[index];
    const previous = snapshots[index - 1];
    const phase = previous.phase;
    if (phase === "Solved") continue;

    const last = groups[groups.length - 1];
    if (last && last.stage === phase) {
      last.tokens.push(token);
    } else {
      groups.push({ stage: phase, tokens: [token] });
    }
  }

  const rows = ["C", "F", "O", "P"].map((stage) => {
    const matched = groups.find((group) => group.stage === stage);
    const milestone = selected.milestones[stage];
    const stepText = milestone ? formatPoint(milestone) : "未完成";
    const turnText =
      selected.stage_turns[stage] === 0
        ? "skip / 同步完成"
        : selected.stage_turns[stage] == null
          ? "未完成"
          : `${selected.stage_turns[stage]} 个层转`;
    const formula =
      matched && matched.tokens.length
        ? matched.tokens.map((token) => token.token).join(" ")
        : "无独立公式段";

    return `
      <div class="segment stage-${stage}">
        <div class="segment-head">
          <strong>${stage}</strong>
          <span>${turnText}</span>
        </div>
        <div class="segment-formula">${formula}</div>
        <div class="segment-foot">${stepText}</div>
      </div>
    `;
  });

  segmentList.innerHTML = rows.join("");
}

function renderTimeline(selected) {
  const groupedEvents = eventsByToken(selected.events || []);
  const coachTags = selected.coach?.timeline_tags || {};
  const snapshots = selected.snapshots || [];
  const items = snapshots.slice(1).map((token, offset) => {
    const previous = snapshots[offset];
    const phase = previous?.phase || "C";
    const issueBadges = (coachTags[token.token_index] || [])
      .map((tag) => `<span class="timeline-tag ${tag.kind}">${tag.label}</span>`)
      .join("");
    const stageBadges = (groupedEvents[token.token_index] || [])
      .filter((event) => event.event === "stage_completed")
      .map((event) => `<span class="timeline-tag neutral">${shortEventLabel(event)}</span>`)
      .join("");
    const viewOnly = token.changes_state ? "" : token.changes_basis ? " basis-turn" : " view-only";
    const tokenKindText = token.changes_state
      ? `第 ${token.turn_index} 步`
      : token.changes_basis
        ? "整体转体 · 基准面改变"
        : "无状态变化";

    return `
      <button class="timeline-item stage-${phase}${viewOnly}" type="button" data-step="${token.token_index}">
        <div class="timeline-top">
          <span>${stageName(phase)}</span>
          <small>#${token.token_index}</small>
        </div>
        <strong>${token.token}</strong>
        <div class="timeline-bottom">${tokenKindText}</div>
        <div class="timeline-events">${issueBadges}${stageBadges}</div>
      </button>
    `;
  });

  timelineList.innerHTML = items.length
    ? items.join("")
    : '<div class="empty-state">没有公式 token，当前状态视为已复原。</div>';
  timelineList.querySelectorAll(".timeline-item").forEach((item) => {
    item.addEventListener("click", () => cubeViewer.goTo(Number(item.dataset.step)));
  });
}

function renderRouteOverview(result) {
  const selected = result.selected || {};
  const branches = selected.playback_branches || [];
  const summary = selected.branch_summary || {};
  const completedStages = ["C", "F", "O", "P"].filter((stage) => selected.milestones?.[stage]).length;

  routeStats.innerHTML = `
    <div class="route-stat">
      <span>主线层转</span>
      <strong>${result.state_turn_count}</strong>
    </div>
    <div class="route-stat">
      <span>整体转体</span>
      <strong>${result.basis_turn_count || 0}</strong>
    </div>
    <div class="route-stat">
      <span>推荐分支</span>
      <strong>${branches.length}</strong>
    </div>
    <div class="route-stat">
      <span>阶段完成</span>
      <strong>${completedStages}/4</strong>
    </div>
  `;

  renderBranchMap(result);
  renderBranchCompare(result);
  renderDiscardedSummary(result);
}

function renderBranchMap(result) {
  const selected = result?.selected || {};
  const branches = selected.playback_branches || [];
  const milestones = selected.milestones || {};

  const stageNodes = ["C", "F", "O", "P"]
    .map((stage) => {
      const point = milestones[stage];
      const disabled = point ? "" : " disabled";
      const label = point ? `第 ${point.turn_index} 步` : "未完成";
      return `
        <button class="map-node stage-${stage}${disabled}" type="button" data-stage="${stage}" ${point ? "" : "disabled"}>
          <span>${stage}</span>
          <strong>${label}</strong>
        </button>
      `;
    })
    .join("");

  const branchNodes = branches.length
    ? branches.map((branch, index) => `
        <button class="map-branch ${branch.id === activeBranchId ? "active" : ""}" type="button" data-branch="${branch.id}">
          <span>${index + 1}</span>
          <strong>${escapeHtml(branchKindText(branch))}</strong>
          <small>#${branch.start_token_index + 1}-#${branch.end_token_index} · ${escapeHtml(savedText(branch))}</small>
        </button>
      `).join("")
    : '<div class="empty-state">当前没有可播放的问题分支。</div>';

  branchMap.innerHTML = `
    <div class="map-mainline">
      <button class="map-main ${activeBranchId ? "" : "active"}" type="button" id="mapMainline">
        <span>主线</span>
        <strong>用户原始公式</strong>
      </button>
      <div class="map-stage-row">${stageNodes}</div>
    </div>
    <div class="map-branch-row">${branchNodes}</div>
  `;

  branchMap.querySelector("#mapMainline")?.addEventListener("click", () => selectMainline());
  branchMap.querySelectorAll(".map-node").forEach((button) => {
    button.addEventListener("click", () => {
      const point = milestones[button.dataset.stage];
      selectMainline(point?.token_index || 0);
    });
  });
  branchMap.querySelectorAll(".map-branch").forEach((button) => {
    button.addEventListener("click", () => {
      const branch = branches.find((item) => item.id === button.dataset.branch);
      selectBranch(branch);
    });
  });
}

function renderBranchCompare(result, branch = null) {
  const branches = result?.selected?.playback_branches || [];
  const selectedBranch = branch || branches.find((item) => item.id === activeBranchId) || branches[0];

  if (!selectedBranch) {
    branchCompare.innerHTML = `
      <div class="compare-empty">
        <strong>暂无推荐分支</strong>
        <p>当前路线暂时没有可播放的替代方案。继续播放主线，检查阶段完成点是否符合预期。</p>
      </div>
    `;
    return;
  }

  const deltas = (selectedBranch.deltas || [])
    .map((delta) => `<span>${escapeHtml(delta)}</span>`)
    .join("");
  const repair = selectedBranch.repair
    ? `<div class="compare-repair">${selectedBranch.repair.found ? "已自动补全到复原" : "未找到自动补全"} · ${selectedBranch.repair.explored_nodes} 节点</div>`
    : "";

  branchCompare.innerHTML = `
    <div class="compare-head">
      <div>
        <span>当前对比分支</span>
        <strong>${escapeHtml(selectedBranch.title)}</strong>
      </div>
      <em>${escapeHtml(branchKindText(selectedBranch))}</em>
    </div>
    <div class="compare-window">
      <div>
        <span>原路线窗口</span>
        <code>${escapeHtml(selectedBranch.original_formula)}</code>
      </div>
      <div>
        <span>推荐路线</span>
        <code>${escapeHtml(selectedBranch.replacement_formula)}</code>
      </div>
    </div>
    <div class="compare-impact">
      <strong>${escapeHtml(savedText(selectedBranch))}</strong>
      <span>${selectedBranch.final_solved ? "可播放到复原状态" : "未完成复原，默认不应推荐"}</span>
    </div>
    ${deltas ? `<div class="branch-deltas">${deltas}</div>` : ""}
    ${repair}
    <p>${escapeHtml(selectedBranch.reason)}</p>
    <div class="compare-actions">
      <button id="compareOriginal" type="button">跳到原窗口</button>
      <button id="compareBranch" type="button">播放推荐路线</button>
    </div>
  `;

  branchCompare.querySelector("#compareOriginal").addEventListener("click", () => {
    selectMainline(selectedBranch.start_token_index);
  });
  branchCompare.querySelector("#compareBranch").addEventListener("click", () => {
    selectBranch(selectedBranch);
  });
}

function renderDiscardedSummary(result) {
  const summary = result.selected?.branch_summary || {};
  const reasonText = {
    candidate_not_solved: "替换后未能完成复原",
    no_better_candidate: "局部搜索没有更高收益候选",
    no_candidate_search: "该节点没有启动替代路线搜索",
  };
  const reasons = Object.entries(summary.discarded_reasons || {})
    .map(([reason, count]) => `
      <div class="discard-row">
        <span>${escapeHtml(reasonText[reason] || reason)}</span>
        <strong>${count}</strong>
      </div>
    `)
    .join("");
  const rejected = (summary.rejected_candidates || [])
    .map((candidate) => `
      <div class="rejected-candidate">
        <div class="rejected-head">
          <strong>${escapeHtml(candidate.title)}</strong>
          <span>#${candidate.start_token_index + 1}-#${candidate.end_token_index}</span>
        </div>
        <div class="rejected-formulas">
          <code>${escapeHtml(candidate.original_formula)}</code>
          <span>候选</span>
          <code>${escapeHtml(candidate.candidate_formula)}</code>
        </div>
        ${(candidate.deltas || []).length ? `<div class="branch-deltas">${candidate.deltas.map((delta) => `<span>${escapeHtml(delta)}</span>`).join("")}</div>` : ""}
        <p>${escapeHtml(candidate.reason)}</p>
      </div>
    `)
    .join("");

  discardedSummary.innerHTML = `
    <div class="discard-head">
      <span>候选筛选</span>
      <strong>${summary.discarded_count || 0}</strong>
    </div>
    <p>${escapeHtml(summary.message || "等待分析结果。")}</p>
    <div class="search-counters">
      <span>搜索窗口 ${summary.candidate_search_count || 0}</span>
      <span>候选路线 ${summary.candidate_total || 0}</span>
    </div>
    <div class="discard-list">${reasons || '<div class="empty-state">暂无被淘汰候选。</div>'}</div>
    ${rejected ? `
      <div class="rejected-list">
        <h3>未推荐候选</h3>
        ${rejected}
      </div>
    ` : ""}
  `;
}

function renderBranches(result) {
  const branches = result.selected?.playback_branches || [];
  const summary = result.selected?.branch_summary || {};
  if (!branches.length) {
    branchList.innerHTML = `<div class="empty-state">当前路线暂时没有可播放的替代分支。</div>`;
    return;
  }

  function repairText(branch) {
    if (!branch.repair) return "";
    const repair = branch.repair;
    const formula = repair.formula ? ` · 修正 ${repair.formula}` : "";
    return `
      <div class="branch-repair ${repair.found ? "found" : "missing"}">
        <strong>${repair.found ? "已补全到复原" : "自动补全未找到"}</strong>
        <span>${repair.explored_nodes} 节点 · 深度 ${repair.searched_depth}${formula}</span>
      </div>
    `;
  }

  const rows = branches.map((branch) => `
    <div class="branch-card branch-${branch.kind} ${branch.id === activeBranchId ? "active" : ""}">
      <div class="branch-head">
        <div>
          <strong>${escapeHtml(branch.title)}</strong>
          <span>#${branch.start_token_index + 1}-#${branch.end_token_index} · ${savedText(branch)}</span>
        </div>
        <em>${escapeHtml(branchKindText(branch))}</em>
        <div class="branch-buttons">
          <button class="branch-window" type="button" data-branch="${branch.id}">原窗口</button>
          <button class="branch-play" type="button" data-branch="${branch.id}">播放分支</button>
        </div>
      </div>
      <div class="branch-swap">
        <code>${escapeHtml(branch.original_formula)}</code>
        <span>替换为</span>
        <code>${escapeHtml(branch.replacement_formula)}</code>
      </div>
      ${(branch.deltas || []).length ? `<div class="branch-deltas">${branch.deltas.map((delta) => `<span>${escapeHtml(delta)}</span>`).join("")}</div>` : ""}
      ${repairText(branch)}
      <p>${escapeHtml(branch.reason)}</p>
    </div>
  `);

  const summaryText = summary.message || "已筛选出可播放推荐分支。";
  branchList.innerHTML = `
    <div class="branch-actions">
      <span>已找到 ${branches.length} 条可播放替代路线。</span>
      <button id="mainlineBtn" type="button">返回主线</button>
    </div>
    ${rows.join("")}
  `;

  branchList.querySelector("#mainlineBtn").addEventListener("click", () => {
    selectMainline();
  });

  branchList.querySelectorAll(".branch-window").forEach((button) => {
    button.addEventListener("click", () => {
      const branch = branches.find((item) => item.id === button.dataset.branch);
      if (!branch) return;
      selectMainline(branch.start_token_index);
    });
  });

  branchList.querySelectorAll(".branch-play").forEach((button) => {
    button.addEventListener("click", () => {
      const branch = branches.find((item) => item.id === button.dataset.branch);
      selectBranch(branch);
    });
  });
}

function severityText(severity) {
  if (severity === "high") return "高";
  if (severity === "low") return "低";
  return "中";
}

function renderCoachItem(item, kind) {
  const stepText = item.turn_index === 0 ? "Start" : `第 ${item.turn_index} 步 · ${item.token}`;
  const severity = kind === "issue"
    ? `<span class="severity severity-${item.severity || "medium"}">${severityText(item.severity)}</span>`
    : "";
  const search = renderLocalSearch(item.local_search);

  return `
    <button class="coach-item ${kind} stage-${item.stage || "C"}" type="button" data-step="${item.token_index}">
      <div class="coach-item-head">
        <strong>${item.title}</strong>
        ${severity}
      </div>
      <span>${stepText}</span>
      <p>${item.body}</p>
      ${search}
    </button>
  `;
}

function attachCoachJumps(container) {
  container.querySelectorAll(".coach-item").forEach((item) => {
    item.addEventListener("click", () => cubeViewer.goTo(Number(item.dataset.step)));
  });
}

function renderCoach(selected) {
  const coach = selected.coach || {};
  const issues = coach.issues || [];
  const highlights = coach.highlights || [];

  coachIssueList.innerHTML = issues.length
    ? issues.map((item) => renderCoachItem(item, "issue")).join("")
    : `<div class="empty-state">暂无明确需要调整的节点。</div>`;

  coachHighlightList.innerHTML = highlights.length
    ? highlights.map((item) => renderCoachItem(item, "highlight")).join("")
    : '<div class="empty-state">暂无单独亮点陈述。这里不会影响主要问题时间轴。</div>';

  attachCoachJumps(coachIssueList);
  attachCoachJumps(coachHighlightList);
}

function renderBenefitReview(review) {
  const percent = Math.max(0, Math.min(100, Math.round((review.score / review.max_score) * 100)));
  const search = renderLocalSearch(review.local_search);
  const facts = (review.facts || [])
    .map((fact) => `
      <div class="benefit-fact">
        <span>${fact.label}</span>
        <strong>${fact.value}</strong>
      </div>
    `)
    .join("");

  return `
    <button class="benefit-review rating-${review.rating}" type="button" data-step="${review.token_index}">
      <div class="benefit-review-head">
        <div>
          <span class="benefit-group">${review.group}</span>
          <strong>${review.title}</strong>
        </div>
        <div class="benefit-score">
          <span>${review.rating_zh}</span>
          <strong>${review.score}/${review.max_score}</strong>
        </div>
      </div>
      <div class="score-track" aria-hidden="true">
        <div style="width: ${percent}%"></div>
      </div>
      <div class="benefit-facts">${facts}</div>
      <p>${review.body}</p>
      <p class="recommendation">${review.recommendation}</p>
      ${search}
    </button>
  `;
}

function renderLocalSearch(search) {
  if (!search) return "";

  const candidates = (search.candidates || [])
    .map((candidate) => `
      <div class="candidate-row">
        <div>
          <strong>${candidate.formula}</strong>
          <span>${candidate.deltas.join("；")}</span>
        </div>
        <em>${candidate.score_delta > 0 ? "+" : ""}${candidate.score_delta}</em>
      </div>
    `)
    .join("");

  const result = candidates || '<div class="candidate-row empty-candidate">当前搜索深度内没有找到更高指标候选</div>';

  return `
    <div class="local-search">
      <div class="local-search-head">
        <strong>局部搜索</strong>
        <span>${search.explored_nodes} 节点 · 深度 ${search.searched_depth}</span>
      </div>
      <div class="original-window">
        <span>原窗口 #${search.start_token_index + 1}-#${search.end_token_index}</span>
        <code>${search.original_formula || "Start"}</code>
      </div>
      <div class="candidate-list">${result}</div>
      <p>${search.conclusion}</p>
    </div>
  `;
}

function renderBenefitReviews(selected) {
  const reviews = selected.coach?.benefit_reviews || [];
  benefitReviewList.innerHTML = reviews.length
    ? reviews.map(renderBenefitReview).join("")
    : '<div class="empty-state">暂无收益指标。请确认公式能够触发 C/F/O/P 阶段。</div>';

  benefitReviewList.querySelectorAll(".benefit-review").forEach((item) => {
    item.addEventListener("click", () => cubeViewer.goTo(Number(item.dataset.step)));
  });
}

function renderResult(result) {
  currentResult = result;
  activeBranchId = null;
  const selected = result.selected;
  solveStatus.textContent = result.final_solved ? "复原通过" : "未复原";
  solveStatus.classList.toggle("error", !result.final_solved);
  turnCount.textContent = result.state_turn_count;
  basisTurnCount.textContent = result.basis_turn_count || 0;
  tokenCount.textContent = result.token_count;
  if (stepNodeCount) stepNodeCount.textContent = `${result.token_count} 步`;
  baseInfo.textContent = `D=${selected.basis.D}`;
  scrambleLine.textContent = `逆推打乱: ${result.inverse_scramble || "无"}`;

  for (const stage of ["C", "F", "O", "P"]) {
    setStage(stage, selected.milestones[stage]);
  }

  setRouteBanner(
    "主线播放",
    "用户原始公式",
    `${result.state_turn_count} 个层转 · ${result.basis_turn_count || 0} 个整体转体 · ${result.token_count} 个 token`,
  );
  cubeViewer.setAnalysis(result);
  renderRouteOverview(result);
  renderSegments(selected);
  renderTimeline(selected);
  renderBranches(result);
  renderCoach(selected);
  renderBenefitReviews(selected);
  crossList.innerHTML = Object.values(selected.cross_goals).map(renderGoal).join("");
  f2lList.innerHTML = Object.values(selected.f2l_goals).map(renderGoal).join("");
  jsonOutput.textContent = JSON.stringify(result, null, 2);
  renderAnalysisSummary();
}

async function analyze() {
  isAnalyzing = true;
  solveStatus.textContent = "分析中";
  solveStatus.classList.remove("error");
  setLoading("正在分析公式...");

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        formula: formulaInput.value,
        base: baseSelect.value,
      }),
    });

    const payload = await response.json();
    if (!response.ok) {
      solveStatus.textContent = "公式错误";
      solveStatus.classList.add("error");
      jsonOutput.textContent = JSON.stringify(payload, null, 2);
      showToast("公式解析失败，请检查输入。");
      return;
    }

    renderResult(payload);
    showToast("复盘解析完成");
  } catch (error) {
    solveStatus.textContent = "连接失败";
    solveStatus.classList.add("error");
    jsonOutput.textContent = JSON.stringify({ error: String(error) }, null, 2);
    showToast("后端连接失败，请确认服务仍在运行。");
  } finally {
    isAnalyzing = false;
    setLoading("");
  }
}

analyzeBtn.addEventListener("click", analyze);
formulaInput.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    analyze();
  }
});

document.querySelectorAll(".sample").forEach((button) => {
  button.addEventListener("click", () => {
    formulaInput.value = button.dataset.formula;
    analyze();
  });
});

document.querySelectorAll("[data-panel]").forEach((button) => {
  button.addEventListener("click", () => openPanel(button.dataset.panel));
});

actionCloseBtn.addEventListener("click", () => {
  actionPanel.classList.remove("open");
  document.querySelectorAll(".feature-card").forEach((card) => card.classList.remove("active-feature"));
});

visiblePlayButton.addEventListener("click", () => {
  if (!currentResult) {
    showToast(isAnalyzing ? "正在分析公式，完成后可以播放。" : "请先在视频复盘里解析公式。");
    return;
  }
  document.querySelector("#playBtn").click();
  visiblePlayButton.textContent = visiblePlayButton.textContent === "▶" ? "Ⅱ" : "▶";
});

prevStepBtn.addEventListener("click", () => {
  if (!currentResult) return showToast("请先解析公式。");
  const nextValue = Math.max(0, Number(stepRange.value) - 1);
  stepRange.value = String(nextValue);
  stepRange.dispatchEvent(new Event("input", { bubbles: true }));
  visiblePlayButton.textContent = "▶";
});

nextStepBtn.addEventListener("click", () => {
  if (!currentResult) return showToast("请先解析公式。");
  const nextValue = Math.min(Number(stepRange.max || 0), Number(stepRange.value) + 1);
  stepRange.value = String(nextValue);
  stepRange.dispatchEvent(new Event("input", { bubbles: true }));
  visiblePlayButton.textContent = "▶";
});

jumpEndBtn.addEventListener("click", () => {
  if (!currentResult) return showToast("请先解析公式。");
  stepRange.value = stepRange.max || "0";
  stepRange.dispatchEvent(new Event("input", { bubbles: true }));
  visiblePlayButton.textContent = "▶";
});

restartBtn.addEventListener("click", () => {
  if (!currentResult) return showToast("请先解析公式。");
  stepRange.value = "0";
  stepRange.dispatchEvent(new Event("input", { bubbles: true }));
  visiblePlayButton.textContent = "▶";
  showToast("已回到起点");
});

viewResetBtn.addEventListener("click", () => {
  showToast("拖拽魔方后会自动回到固定观察视角");
});

document.querySelector(".cfop-card").addEventListener("click", () => openPanel("analysis"));
document.querySelector(".speed-card").addEventListener("click", () => showToast("播放速度真实调节会在下一版接入"));

formulaInput.value = "R U R' U'";
analyze();
