import {
  applyMove,
  getCFOPPhaseForState,
  isCubeSolved,
  optimizeFormula,
  unrollDoubleMoves
} from './cubeLogic.js';
import {
  cubeNetFormulaSolves,
  cubeNetToNativeCfopStateString,
  cubiesToCubeNetState,
  exportCubeNetFacelet54
} from './cubeNetState.js';
import { solveStateStringCFOP, solveStateStringKociemba } from './cubeSolver.js';

const SEARCH_MOVES = ['U', "U'", 'U2', 'R', "R'", 'R2', 'F', "F'", 'F2', 'D', "D'", 'D2', 'L', "L'", 'L2', 'B', "B'", 'B2'];
const OPPOSITE_FACE = { U: 'D', D: 'U', R: 'L', L: 'R', F: 'B', B: 'F' };
const DEFAULT_MAX_SEARCH_NODES = 80000;
const CFOP_FACELETS = ['f', 'r', 'u', 'd', 'l', 'b'];
const CFOP_SOLVER_SOURCES = new Set(['native-cfop', 'backend-cfop', 'third-party-cfop']);
const CFOP_PHASES = new Set(['C', 'F', 'O', 'P']);

export const formulaToMoves = (formula) => {
  if (!formula) return [];
  return formula.trim().split(/\s+/).filter(Boolean);
};

export const expandedMoveCount = (formula) => {
  return formulaToMoves(unrollDoubleMoves(formula)).length;
};

const normalizeFormula = (formula) => {
  return optimizeFormula(formula || '').trim();
};

export const validateCFOPStateString = (stateString) => {
  const counts = Object.fromEntries(CFOP_FACELETS.map(face => [face, 0]));
  const invalidChars = [];

  for (const ch of stateString || '') {
    if (counts[ch] === undefined) {
      invalidChars.push(ch);
    } else {
      counts[ch] += 1;
    }
  }

  const countErrors = CFOP_FACELETS
    .filter(face => counts[face] !== 9)
    .map(face => `${face}:${counts[face]}`);

  return {
    valid: stateString?.length === 54 && invalidChars.length === 0 && countErrors.length === 0,
    length: stateString?.length || 0,
    counts,
    invalidChars,
    errors: [
      ...(stateString?.length === 54 ? [] : [`length:${stateString?.length || 0}`]),
      ...(invalidChars.length ? [`invalid:${invalidChars.join('')}`] : []),
      ...countErrors
    ]
  };
};

export const applyFormulaToState = (state, formula, context = {}) => {
  let current = state;
  for (const move of formulaToMoves(formula)) {
    current = applyMove(current, move, context.step0CenterPos, context.baseColor);
  }
  return current;
};

export const candidateSolves = (state, formula, context = {}) => {
  if (context.cubeNetFacelet54) {
    if (!formula && context.cubeNetFacelet54 === context.solvedCubeNetFacelet54) return true;
    if (!formula) return false;
    return cubeNetFormulaSolves(context.cubeNetFacelet54, formula);
  }
  if (!formula && isCubeSolved(state)) return true;
  if (!formula) return false;
  return isCubeSolved(applyFormulaToState(state, formula, context));
};

export const buildPhaseSegments = (state, formula, context = {}, startPhase = 'O') => {
  const moves = formulaToMoves(unrollDoubleMoves(formula));
  const segments = [];
  let currentState = state;
  let branchPhaseFloor = startPhase === 'P' ? 'P' : 'O';

  moves.forEach((move, index) => {
    currentState = applyMove(currentState, move, context.step0CenterPos, context.baseColor);
    const phase = getCFOPPhaseForState(currentState, context.baseColor, branchPhaseFloor);
    if (phase === 'P' || phase === 'Solved') branchPhaseFloor = 'P';
    const segmentPhase = phase === 'Solved' ? 'P' : phase;
    const last = segments[segments.length - 1];

    if (last && last.phase === segmentPhase) {
      last.end = index;
      last.moveCount += 1;
      last.moves.push(move);
      last.formula = last.moves.join(' ');
    } else {
      segments.push({
        phase: segmentPhase,
        start: index,
        end: index,
        moveCount: 1,
        moves: [move],
        formula: move
      });
    }
  });

  return segments;
};

const shouldSkipMove = (move, lastFace, previousFace) => {
  const face = move[0].toUpperCase();
  if (face === lastFace) return true;
  if (previousFace && OPPOSITE_FACE[face] === lastFace && face < lastFace) return true;
  return false;
};

export const findShortSolution = (state, context = {}, options = {}) => {
  if (isCubeSolved(state)) return '';

  const maxDepth = Math.max(0, options.maxDepth ?? 4);
  const maxNodes = options.maxNodes ?? DEFAULT_MAX_SEARCH_NODES;
  let nodes = 0;

  const dfs = (currentState, depthRemaining, path, lastFace, previousFace) => {
    if (isCubeSolved(currentState)) return path;
    if (depthRemaining === 0 || nodes >= maxNodes) return null;

    for (const move of SEARCH_MOVES) {
      if (shouldSkipMove(move, lastFace, previousFace)) continue;
      nodes += 1;

      const nextState = applyMove(currentState, move, context.step0CenterPos, context.baseColor);
      const face = move[0].toUpperCase();
      const result = dfs(nextState, depthRemaining - 1, [...path, move], face, lastFace);
      if (result) return result;
      if (nodes >= maxNodes) return null;
    }

    return null;
  };

  for (let depth = 1; depth <= maxDepth; depth += 1) {
    const result = dfs(state, depth, [], null, null);
    if (result) return normalizeFormula(result.join(' '));
    if (nodes >= maxNodes) break;
  }

  return '';
};

const addCandidate = (candidates, state, formula, source, context, metadata = {}) => {
  const normalized = source === 'timeline-remainder' ? (formula || '').trim() : normalizeFormula(formula);
  const candidateContext = {
    baseColor: metadata.baseColor || context.baseColor,
    step0CenterPos: metadata.step0CenterPos || context.step0CenterPos,
    cubeNetFacelet54: context.cubeNetFacelet54
  };
  const solves = candidateSolves(state, normalized, candidateContext);
  candidates.push({
    source,
    formula: normalized,
    solves,
    moveCount: expandedMoveCount(normalized),
    baseColor: candidateContext.baseColor,
    step0CenterPos: candidateContext.step0CenterPos,
    formulaMode: metadata.formulaMode,
    phaseSegments: Array.isArray(metadata.phaseSegments) ? metadata.phaseSegments : undefined
  });
};

const isCfopSolverCandidate = (candidate) => {
  if (!candidate?.solves || !CFOP_SOLVER_SOURCES.has(candidate.source)) return false;
  if (!candidate.formula) return true;
  if (!Array.isArray(candidate.phaseSegments) || candidate.phaseSegments.length === 0) return true;
  return candidate.phaseSegments.every(segment => CFOP_PHASES.has(segment?.phase));
};

export const solveNodeFuture = ({
  currentState,
  timelineSnapshots,
  currentIndex,
  baseColor = 'white',
  step0CenterPos = null,
  maxSearchDepth = null,
  maxSearchNodes = 3000,
  enableLocalSolverFallback = false,
  backendDiagnostics = null,
  backendCandidates = []
}) => {
  const context = { baseColor, step0CenterPos };
  const candidates = [];
  const currentPhase = getCFOPPhaseForState(currentState, baseColor);
  const cubeNetState = cubiesToCubeNetState(currentState);
  const cubeNetFacelet54 = exportCubeNetFacelet54(cubeNetState);
  context.cubeNetFacelet54 = cubeNetFacelet54;
  const stateString = cubeNetToNativeCfopStateString(cubeNetFacelet54);
  const stateValidation = validateCFOPStateString(stateString);
  const diagnostics = {
    currentPhase,
    stateString,
    cubeNetFacelet54,
    stateValidation,
    contract: {
      input: 'frontend-cubie-state',
      bridgeState: 'cube-net-v1:U/R/F/D/L/B',
      solverState: 'native-cfop-facelet-string:F/R/U/D/L/B',
      formulaMode: 'absolute-face-turns',
      verification: 'cube-net-v1 move engine'
    },
    backend: backendDiagnostics
  };

  if (isCubeSolved(currentState)) {
    return {
      formula: '',
      source: 'already-solved',
      moveCount: 0,
      savedMoves: 0,
      shouldCreateBranch: false,
      message: '当前节点已经复原',
      phaseSegments: [],
      diagnostics,
      baseColor,
      candidates: [{ source: 'already-solved', formula: '', solves: true, moveCount: 0, baseColor }]
    };
  }

  const remainingFormula = (timelineSnapshots || [])
    .slice(currentIndex + 1)
    .map(s => s.move)
    .filter(move => move && move !== 'Start')
    .join(' ');

  if (remainingFormula) {
    addCandidate(candidates, currentState, remainingFormula, 'timeline-remainder', context);
  }

  for (const candidate of backendCandidates || []) {
    if (candidate?.formula) {
      addCandidate(candidates, currentState, candidate.formula, candidate.source || 'backend-cfop', context, candidate);
    }
  }

  const hasBackendCandidate = (backendCandidates || []).some(candidate => candidate?.formula);
  const bestKnownCount = candidates.filter(c => c.solves).reduce((best, c) => Math.min(best, c.moveCount), Infinity);
  const boundedDepth = maxSearchDepth ?? (Number.isFinite(bestKnownCount) ? Math.min(3, Math.max(0, bestKnownCount - 1)) : 0);
  if (boundedDepth > 0) {
    const shortFormula = findShortSolution(currentState, context, {
      maxDepth: boundedDepth,
      maxNodes: maxSearchNodes
    });
    if (shortFormula) {
      addCandidate(candidates, currentState, shortFormula, 'bounded-search', context);
    }
  }

  const bestCountAfterShortSearch = candidates.filter(c => c.solves).reduce((best, c) => Math.min(best, c.moveCount), Infinity);
  if (enableLocalSolverFallback && !hasBackendCandidate && (!Number.isFinite(bestCountAfterShortSearch) || bestCountAfterShortSearch > 6)) {
    addCandidate(candidates, currentState, solveStateStringCFOP(stateString), 'third-party-cfop', context);
    addCandidate(candidates, currentState, solveStateStringKociemba(stateString), 'third-party-kociemba', context);
  }

  const validCandidates = candidates.filter(c => c.solves);
  const baseline = validCandidates.find(c => c.source === 'timeline-remainder') || null;
  const baselineMoveCount = baseline ? baseline.moveCount : Infinity;
  const alternatives = validCandidates
    .filter(isCfopSolverCandidate)
    .sort((a, b) => a.moveCount - b.moveCount || sourcePriority(a.source) - sourcePriority(b.source));

  const bestAlternative = alternatives[0] || null;
  const baselineFormula = baseline ? baseline.formula.trim() : '';
  const best = bestAlternative;
  if (!best) {
    const cfopCandidate = candidates.find(c => c.source === 'third-party-cfop');
    const backendCandidate = candidates.find(c => c.source === 'backend-cfop' || c.source === 'native-cfop');
    const kociembaCandidate = candidates.find(c => c.source === 'third-party-kociemba' || c.source === 'backend-kociemba');
    const nonCfopSolvingCandidate = validCandidates.find(c => !isCfopSolverCandidate(c));
    const message = !stateValidation.valid
      ? `当前节点状态转求解器格式失败：${stateValidation.errors.join(', ')}`
      : (backendCandidate?.formula && !backendCandidate.solves)
        ? '后端 CFOP 候选未通过绝对公式验证'
      : (backendCandidate?.formula && backendCandidate.solves && !isCfopSolverCandidate(backendCandidate))
        ? '后端 CFOP 解法可复原，但阶段数据格式异常'
      : (baseline && baselineMoveCount <= 6 && !cfopCandidate)
        ? `主干剩余 ${baselineMoveCount} 步可复原，但还没有拿到 CFOP 求解器候选`
      : (cfopCandidate?.formula && !cfopCandidate.solves)
        ? 'CFOP 求解器已生成公式，但未通过绝对公式验证'
      : nonCfopSolvingCandidate
        ? '找到普通复原公式，但还没有拿到 CFOP 求解器候选'
      : (kociembaCandidate?.solves
          ? '当前状态可求解，但缺少可验证的 CFOP 后续解法'
          : '没有找到可验证的 CFOP 后续解法');

    return {
      formula: '',
      source: 'no-valid-solution',
      moveCount: 0,
      savedMoves: 0,
      baselineFormula,
      baselineMoveCount,
      shouldCreateBranch: false,
      message,
      phaseSegments: [],
      baseColor,
      diagnostics,
      candidates
    };
  }

  const savedMoves = Number.isFinite(baselineMoveCount) ? Math.max(0, baselineMoveCount - best.moveCount) : 0;
  const bestContext = {
    baseColor: best.baseColor || baseColor,
    step0CenterPos: best.step0CenterPos || step0CenterPos
  };
  const phaseSegments = Array.isArray(best.phaseSegments) && best.phaseSegments.length
    ? best.phaseSegments
    : buildPhaseSegments(currentState, best.formula, bestContext, getCFOPPhaseForState(currentState, bestContext.baseColor));
  return {
    formula: best.formula,
    source: best.source,
    moveCount: best.moveCount,
    savedMoves,
    baselineFormula,
    baselineMoveCount,
    shouldCreateBranch: true,
    phaseSegments,
    baseColor: bestContext.baseColor,
    step0CenterPos: bestContext.step0CenterPos,
    formulaMode: best.formulaMode,
    diagnostics,
    message: best.source === 'timeline-remainder'
      ? '使用主干剩余步骤复原'
      : (Number.isFinite(baselineMoveCount)
        ? (savedMoves > 0 ? `CFOP 机器解：省 ${savedMoves} 步` : '已生成 CFOP 机器解')
        : '已生成 CFOP 后续解法'),
    candidates
  };
};

const sourcePriority = (source) => {
  switch (source) {
    case 'native-cfop':
    case 'backend-cfop':
      return 0;
    case 'bounded-search':
      return 1;
    case 'third-party-cfop':
      return 2;
    case 'third-party-kociemba':
    case 'backend-kociemba':
      return 3;
    case 'timeline-remainder':
      return 4;
    default:
      return 4;
  }
};
