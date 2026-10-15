import { create } from 'zustand';
import * as THREE from 'three';
import { 
  createInitialState, 
  applyMove, 
  parseFormulaToSnapshots, 
  invertSequence,
  optimizeFormula,
  getActivePieceIds,
  computePieceLevels,
  getCFOPPhaseForState,
  detectCrossFace,
  CENTER_INITIAL_POSITIONS,
  unrollDoubleMoves,
  isCubeSolved,
  getTeachingFocus
} from '../lib/cubeLogic';

import { solveHexahedronState, solveHexahedronStateCFOP, invertFormula } from '../lib/cubeSolver';
import { solveNodeFuture } from '../lib/aiNodeSolver';
import { getSolverApiBase } from '../lib/apiConfig';
import {
  cubeNetToNativeCfopStateString,
  cubiesToCubeNetState,
  exportCubeNetFacelet54,
} from '../lib/cubeNetState';

const PREFERRED_FRONT_COLOR = {
  white: 'green',
  yellow: 'green',
  green: 'white',
  blue: 'white',
  red: 'white',
  orange: 'white'
};

const getDynamicGroupRotation = (initialState, finalBaseColor) => {
  if (!initialState) return [Math.PI, 0, 0];
  const targetBaseInitPos = CENTER_INITIAL_POSITIONS[finalBaseColor] || [0, 1, 0];
  const baseCubie = initialState.find(c => 
    c.initialPos[0] === targetBaseInitPos[0] &&
    c.initialPos[1] === targetBaseInitPos[1] &&
    c.initialPos[2] === targetBaseInitPos[2]
  );
  const baseCenterPos = baseCubie ? baseCubie.position : targetBaseInitPos;

  const preferredFrontColor = PREFERRED_FRONT_COLOR[finalBaseColor] || 'green';
  const targetFrontInitPos = CENTER_INITIAL_POSITIONS[preferredFrontColor] || [0, 0, 1];
  const frontCubie = initialState.find(c => 
    c.initialPos[0] === targetFrontInitPos[0] &&
    c.initialPos[1] === targetFrontInitPos[1] &&
    c.initialPos[2] === targetFrontInitPos[2]
  );
  const frontCenterPos = frontCubie ? frontCubie.position : targetFrontInitPos;

  const vBase = new THREE.Vector3(...baseCenterPos);
  const vFront = new THREE.Vector3(...frontCenterPos);
  const vRight = new THREE.Vector3().crossVectors(vFront, vBase);
  
  const R = new THREE.Matrix4().set(
    vRight.x,  vRight.y,  vRight.z,  0,
    -vBase.x,  -vBase.y,  -vBase.z,  0,
    vFront.x,  vFront.y,  vFront.z,  0,
    0,         0,         0,         1
  );
  
  const euler = new THREE.Euler().setFromRotationMatrix(R, 'XYZ');
  return [euler.x, euler.y, euler.z];
};

const CFOP_STAGES = ['C', 'F', 'O', 'P'];
const SOLVE_BASE_COLORS = ['white', 'yellow', 'green', 'blue', 'red', 'orange'];

const normalizeRecommendationPhase = (phase) => {
  if (phase === 'Solved') return 'P';
  if (phase === 'O/P') return 'O';
  return CFOP_STAGES.includes(phase) ? phase : null;
};

const getAnalysisPhaseAt = (analysisData, tokenIndex) => {
  if (!analysisData) return null;
  const timelinePoint = Array.isArray(analysisData.timeline)
    ? analysisData.timeline.find(point => Number(point.token_index) === tokenIndex)
    : null;
  const snapshotPoint = Array.isArray(analysisData.snapshots) ? analysisData.snapshots[tokenIndex] : null;
  return normalizeRecommendationPhase(timelinePoint?.stage || snapshotPoint?.phase);
};

const getStep0CenterPosForInitialState = (initialState, targetBaseColor) => {
  const baseInitPos = CENTER_INITIAL_POSITIONS[targetBaseColor] || [0, 1, 0];
  const step0CenterCubie = initialState.find(c =>
    c.initialPos[0] === baseInitPos[0] &&
    c.initialPos[1] === baseInitPos[1] &&
    c.initialPos[2] === baseInitPos[2]
  );
  return step0CenterCubie ? step0CenterCubie.position : baseInitPos;
};

const applyFormulaSolvesWithBase = (state, formula, initialState, targetBaseColor) => {
  let testState = state;
  const testStep0CenterPos = getStep0CenterPosForInitialState(initialState, targetBaseColor);
  const moves = (formula || '').trim().split(/\s+/).filter(Boolean);
  for (const move of moves) {
    testState = applyMove(testState, move, testStep0CenterPos, targetBaseColor);
  }
  return isCubeSolved(testState);
};

const requestBackendNodeSolve = async ({
  stateString,
  cubeNetFacelet54,
  currentPhase,
  contextBaseColor,
  currentIndex,
  remainingFormula,
  timeoutMs = 12000
}) => {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${getSolverApiBase()}/api/solve-node`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        stateString,
        cubeNetFacelet54,
        stateProtocol: 'cube-net-v1',
        currentPhase,
        baseColor: contextBaseColor,
        currentIndex,
        remainingFormula
      }),
      signal: controller.signal
    });
    const data = await res.json().catch(async () => ({
      ok: false,
      source: 'backend-http-error',
      diagnostics: { status: res.status, body: await res.text() }
    }));
    if (res.ok) return data;
    console.warn("[useCubeStore] Backend node solve failed:", res.status, data);
    return data;
  } catch (err) {
    console.warn("[useCubeStore] Backend node solve unavailable:", err);
    return null;
  } finally {
    clearTimeout(timeout);
  }
};

const requestFormulaAnalysis = async ({ formula, baseColor, timeoutMs = 8000 }) => {
  if (!formula) return null;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${getSolverApiBase()}/api/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ formula, base: baseColor || 'auto' }),
      signal: controller.signal
    });
    if (!res.ok) {
      console.warn("[useCubeStore] Formula analysis failed:", res.status, await res.text());
      return null;
    }
    const data = await res.json();
    return data.selected || null;
  } catch (err) {
    console.warn("[useCubeStore] Formula analysis unavailable:", err);
    return null;
  } finally {
    clearTimeout(timeout);
  }
};

const analyzeNodeFuture = async ({
  targetSnapshots,
  currentIndex,
  contextBaseColor,
  timeoutMs = 12000,
  maxSearchDepth = null
}) => {
  const currentSnapshot = targetSnapshots[currentIndex];
  if (!currentSnapshot) return null;

  const currentState = currentSnapshot.state;
  const currentPhase = getCFOPPhaseForState(currentState, contextBaseColor);
  const cubeNetFacelet54 = exportCubeNetFacelet54(cubiesToCubeNetState(currentState));
  const stateString = cubeNetToNativeCfopStateString(cubeNetFacelet54);
  const initialState = targetSnapshots[0].state;
  const getStep0CenterPos = (targetBaseColor) => getStep0CenterPosForInitialState(initialState, targetBaseColor);

  const remainingFormula = targetSnapshots
    .slice(currentIndex + 1)
    .map(s => s.move)
    .filter(Boolean)
    .join(' ');

  const backendNodeSolve = await requestBackendNodeSolve({
    stateString,
    cubeNetFacelet54,
    currentPhase,
    contextBaseColor,
    currentIndex,
    remainingFormula,
    timeoutMs
  });

  const backendBaseColor = backendNodeSolve?.baseColor
    || backendNodeSolve?.candidates?.find(candidate => candidate?.baseColor)?.baseColor
    || null;
  const solverBaseColor = contextBaseColor || backendBaseColor || 'white';
  const solverStep0CenterPos = getStep0CenterPos(solverBaseColor);
  const solveBaseCandidates = [...new Set([
    solverBaseColor,
    contextBaseColor,
    ...SOLVE_BASE_COLORS
  ].filter(Boolean))];
  const inferCandidateBaseColor = (candidate) => {
    if (contextBaseColor && (candidate?.source === 'native-cfop' || candidate?.source === 'backend-cfop')) {
      return contextBaseColor;
    }
    if (candidate?.baseColor) return candidate.baseColor;
    return solveBaseCandidates.find(candidateBaseColor =>
      applyFormulaSolvesWithBase(currentState, candidate?.formula, initialState, candidateBaseColor)
    ) || solverBaseColor;
  };
  const backendCandidates = (backendNodeSolve?.candidates || []).map(candidate => {
    const candidateBaseColor = inferCandidateBaseColor(candidate);
    return {
      ...candidate,
      baseColor: candidateBaseColor,
      step0CenterPos: getStep0CenterPos(candidateBaseColor),
      phaseSegments: candidate?.phaseSegments || backendNodeSolve?.phaseSegments,
      formulaMode: candidate?.formulaMode || backendNodeSolve?.formulaMode
    };
  });

  const aiSolution = solveNodeFuture({
    currentState,
    timelineSnapshots: targetSnapshots,
    currentIndex,
    baseColor: solverBaseColor,
    step0CenterPos: solverStep0CenterPos,
    maxSearchDepth,
    backendDiagnostics: backendNodeSolve && !backendNodeSolve.ok ? backendNodeSolve : null,
    backendCandidates
  });

  return {
    currentSnapshot,
    currentState,
    currentPhase,
    aiSolution,
    solverBaseColor,
    solverStep0CenterPos,
    getStep0CenterPos
  };
};

export const useCubeStore = create((set, get) => ({
  // Core Data
  snapshots: [{ state: createInitialState(), move: 'Start', phase: 'Init' }],
  currentIndex: 0,
  activeBranch: null,
  
  // Settings
  animationSpeed: 1, // 0.5 = slow, 1 = normal, 2 = fast
  isHighlightMode: true, // 目标高光黑框
  isGrayscaleMode: true, // 背景灰度模式
  isAutoResetView: true, // 复原视角
  isComputing: false,
  currentFormula: '',
  originalFormula: '',
  scrambledInitialState: null, // Holds the physically scrambled starting state
  baseColor: 'white',
  groupRotation: [0, 0, 0],
  cfopAnalysis: null,
  
  savedTimelines: [],
  activeTimelineIndex: 0,
  aiPreviewFormula: null,
  aiSolveStatus: null,
  aiNodeMark: null,
  aiRecommendations: [],
  
  // Actions
  resetStore: () => set({
    snapshots: [{ state: createInitialState(), move: 'Start', phase: 'Init' }],
    currentIndex: 0,
    activeBranch: null,
    currentFormula: '',
    originalFormula: '',
    scrambledInitialState: null,
    baseColor: 'white',
    groupRotation: [0, 0, 0],
    cfopAnalysis: null,
    isComputing: false,
    aiPreviewFormula: null,
    aiSolveStatus: null,
    aiNodeMark: null,
    aiRecommendations: []
  }),
  setHighlightMode: (val) => set({ isHighlightMode: val }),
  setGrayscaleMode: (val) => set({ isGrayscaleMode: val }),
  setAutoResetView: (val) => set({ isAutoResetView: val }),
  setFormula: async (formula, isBranch = false, options = {}) => {
    // Normalize smart quotes to standard apostrophes
    let normalizedFormula = formula.replace(/[’‘´`]/g, "'");
    normalizedFormula = unrollDoubleMoves(normalizedFormula);

    set((state) => ({ 
      isComputing: true, 
      currentFormula: normalizedFormula,
      originalFormula: isBranch ? state.originalFormula : normalizedFormula 
    }));
    const requestedBaseColor = options.baseColor || options.analysisBaseColor || null;
    let backendBaseColor = null;
    let backendAnalysis = null;
    let viewAxes = null;
    try {
      if (!options.initialScramble) try {
        // 1. Analyze the original formula to get the base color
        const res = await fetch(`${getSolverApiBase()}/api/analyze`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ formula: normalizedFormula, base: requestedBaseColor || 'auto' })
        });
        if (res.ok) {
          const data = await res.json();
          backendAnalysis = data.selected || null;
          if (data.selected?.base_color) {
            backendBaseColor = data.selected.base_color;
          }
          if (!backendBaseColor && data.selected?.auto_detection?.bottom_color) {
            backendBaseColor = data.selected.auto_detection.bottom_color;
          }
          if (data.visual_frames?.[0]?.view_axes) {
            viewAxes = data.visual_frames[0].view_axes;
          }
        }
      } catch (err) {
        console.warn("Backend analysis not available:", err);
      }

      const shouldUseStoredInitialState = options.useStoredInitialState !== false;
      const storedInitialState = shouldUseStoredInitialState ? get().scrambledInitialState : null;
      const baseState = storedInitialState || createInitialState();
      const scrambleFormula = options.initialScramble || invertSequence(normalizedFormula);
      
      // Apply scramble formula to get the starting state (if starting from solved)
      let initialState = baseState;
      if (!storedInitialState) {
        const scrambleMoves = scrambleFormula.trim().split(/\s+/).filter(m => m.length > 0);
        scrambleMoves.forEach(move => {
          initialState = applyMove(initialState, move);
        });
      }

      const snapshots = await parseFormulaToSnapshots(initialState, normalizedFormula, backendAnalysis, {
        skipBackendAnalysis: Boolean(options.initialScramble),
      });
      const detectedColor = detectCrossFace(snapshots);
      const finalBaseColor = requestedBaseColor || backendBaseColor || detectedColor || 'white';
      
      // Compute rotation dynamically from scrambled center positions to keep target base color at the bottom
      const groupRotation = getDynamicGroupRotation(initialState, finalBaseColor);

      console.log("=== Rubik's Cube Solve Base Color Debug ===");
      console.log("Formula:", normalizedFormula);
      console.log("Backend base_color:", backendBaseColor);
      console.log("Backend viewAxes:", viewAxes);
      console.log("Frontend detectedColor:", detectedColor);
      console.log("Final base_color selected:", finalBaseColor);
      console.log("Applying groupRotation:", groupRotation);

      set({ 
        snapshots, 
        currentIndex: 0, 
        activeBranch: null,
        currentFormula: formula,
        baseColor: finalBaseColor,
        groupRotation: groupRotation,
        cfopAnalysis: backendAnalysis,
        scrambledInitialState: options.persistDerivedInitialState
          ? initialState
          : get().scrambledInitialState,
        savedTimelines: [{ name: '原始路径', formula: normalizedFormula, snapshots, cfopAnalysis: backendAnalysis }],
        activeTimelineIndex: 0,
        aiPreviewFormula: null,
        aiSolveStatus: null,
        aiNodeMark: null,
        aiRecommendations: []
      });
    } catch (e) {
      console.error(e);
      if (options.throwOnError) throw e;
    } finally {
      set({ isComputing: false });
    }
  },

  setAbsoluteFormula: async (absoluteFormula, options = {}) => {
    set({ isComputing: true });
    try {
      const nextOptions = typeof options === 'string' ? { baseColor: options } : options;
      // We no longer convert absolute to relative, as absolute formulas map cleanly
      // to observer-relative rotations in the 3D engine, avoiding S/E/M bugs.
      await get().setFormula(absoluteFormula, false, {
        useStoredInitialState: false,
        persistDerivedInitialState: true,
        ...nextOptions,
      });
    } catch (e) {
      console.error("Failed to load absolute formula:", e);
      if (options?.throwOnError) throw e;
    } finally {
      set({ isComputing: false });
    }
  },

  setInitialStateFromColors: async (hexahedron_state) => {
    set({ isComputing: true });
    try {
      // 1. Solve the initial state to get the solve formula
      const solveFormula = solveHexahedronState(hexahedron_state);
      
      // 2. Invert the solve formula to get the scramble formula
      const scrambleFormula = invertFormula(solveFormula);
      
      // 3. Apply the scramble formula to a completely solved cube to get the physical initial state
      const solvedState = createInitialState();
      
      // Simulate applying the scramble moves
      let currentState = solvedState;
      const moves = scrambleFormula.split(/\s+/).filter(m => m);
      moves.forEach(m => {
        currentState = applyMove(currentState, m);
      });
      
      // Get the CFOP human-like solve formula for the animation
      const cfopFormula = solveHexahedronStateCFOP(hexahedron_state);

      // 4. Set this as the base state and update snapshots so the UI displays the scrambled cube
      set({ 
        scrambledInitialState: currentState,
        snapshots: [{ state: currentState, move: 'Start', phase: 'Init' }],
        currentIndex: 0,
        activeBranch: null,
        currentFormula: cfopFormula, // Auto fill the CFOP formula
        originalFormula: cfopFormula,
        savedTimelines: [],
        activeTimelineIndex: 0,
        cfopAnalysis: null,
        aiPreviewFormula: null,
        aiSolveStatus: null,
        aiNodeMark: null,
        aiRecommendations: [],
      });
      
      // Automatically load the formula string into snapshots
      get().setFormula(cfopFormula);
    } catch (err) {
      console.error("Failed to map initial state from colors:", err);
    } finally {
      set({ isComputing: false });
    }
  },
  
  generateAIFuture: async () => {
    const { snapshots, currentIndex, baseColor, activeBranch } = get();
    set({ isComputing: true, aiNodeMark: null });
    try {
      const contextBaseColor = activeBranch && currentIndex >= activeBranch.startIndex
        ? (activeBranch.baseColor || baseColor)
        : baseColor;
      const isBranchContext = Boolean(activeBranch && currentIndex > activeBranch.startIndex);
      const branchAnchorIndex = isBranchContext ? activeBranch.startIndex : currentIndex;
      const targetSnapshots = activeBranch && currentIndex >= activeBranch.startIndex
        ? activeBranch.fullSnapshots
        : snapshots;
      const analysis = await analyzeNodeFuture({
        targetSnapshots,
        currentIndex,
        contextBaseColor
      });
      if (!analysis) return;
      const { currentSnapshot, currentState, aiSolution, solverBaseColor, getStep0CenterPos } = analysis;

      const futureFormula = aiSolution.formula;
      console.log("[useCubeStore] AI future solution:", aiSolution);
      
      const unrolledFutureFormula = unrollDoubleMoves(futureFormula);
      set({
        aiPreviewFormula: unrolledFutureFormula,
        aiSolveStatus: {
          source: aiSolution.source,
          message: aiSolution.message,
          savedMoves: aiSolution.savedMoves,
          moveCount: aiSolution.moveCount,
          baseColor: aiSolution.baseColor || solverBaseColor,
          diagnostics: aiSolution.diagnostics,
          candidates: aiSolution.candidates
        }
      });
      
      if (!aiSolution.shouldCreateBranch || !futureFormula) {
        if (isBranchContext) return;

        const newSnapshots = snapshots.map((s, idx) => {
          if (idx !== currentIndex || !s.branch) return s;
          const rest = { ...s };
          delete rest.branch;
          return rest;
        });
        set({ snapshots: newSnapshots });
        get().switchBranch(null);
        return;
      }

      if (futureFormula) {
        const pastMoves = targetSnapshots.slice(1, currentIndex + 1).map(s => s.move).join(' ');
        const newFullFormulaRaw = (pastMoves + ' ' + futureFormula).trim();
        const newFullFormula = unrollDoubleMoves(optimizeFormula(newFullFormulaRaw));
        
        const optimizedFutureMovesRaw = unrollDoubleMoves(optimizeFormula(futureFormula));
        const futureMovesArr = optimizedFutureMovesRaw.split(/\s+/).filter(m => m);
        const inheritedBranchMoves = isBranchContext
          ? targetSnapshots.slice(branchAnchorIndex + 1, currentIndex + 1).map(s => s.move)
          : [];
        const branchMoves = [...inheritedBranchMoves, ...futureMovesArr];
        const branchBaseColor = aiSolution.baseColor || solverBaseColor;
        const branchStep0CenterPos = getStep0CenterPos(branchBaseColor);
        const branchAnalysisData = await requestFormulaAnalysis({
          formula: optimizedFutureMovesRaw,
          baseColor: branchBaseColor
        });
        
        const branchSnapshots = targetSnapshots.slice(0, currentIndex + 1).map(s => ({ ...s }));
        const branchCurrentPhase = getAnalysisPhaseAt(branchAnalysisData, 0)
          || getCFOPPhaseForState(currentState, branchBaseColor);
        const branchCurrentActiveIds = getActivePieceIds(currentState, branchBaseColor);
        branchSnapshots[currentIndex] = {
          ...branchSnapshots[currentIndex],
          phase: branchCurrentPhase,
          activePieceIds: branchCurrentActiveIds,
          pieceLevels: computePieceLevels(branchAnalysisData, 0, futureMovesArr.length, branchCurrentActiveIds, currentState, branchBaseColor),
          viewFocus: getTeachingFocus(branchAnalysisData, 0)
        };
        let tempState = currentState;
        let branchPhaseFloor = branchCurrentPhase === 'P' || branchCurrentPhase === 'Solved' ? 'P' : 'O';

        for (let i = 0; i < futureMovesArr.length; i++) {
          const move = futureMovesArr[i];
          tempState = applyMove(tempState, move, branchStep0CenterPos, branchBaseColor);
          const phase = getAnalysisPhaseAt(branchAnalysisData, i + 1)
            || getCFOPPhaseForState(tempState, branchBaseColor, branchPhaseFloor);
          if (phase === 'P' || phase === 'Solved') branchPhaseFloor = 'P';
          
          const activeIds = getActivePieceIds(tempState, branchBaseColor);
          const pieceLevels = computePieceLevels(branchAnalysisData, i + 1, futureMovesArr.length, activeIds, tempState, branchBaseColor);

          branchSnapshots.push({ 
            state: tempState, 
            move, 
            phase,
            activePieceIds: activeIds,
            pieceLevels: pieceLevels,
            viewFocus: getTeachingFocus(branchAnalysisData, i + 1)
          }); 
        }
        
        const newSnapshots = snapshots.map(s => {
          const rest = { ...s };
          delete rest.branch;
          return rest;
        });
        newSnapshots[branchAnchorIndex] = {
          ...newSnapshots[branchAnchorIndex],
          branch: {
            moves: branchMoves,
            formula: newFullFormula,
            fullSnapshots: branchSnapshots,
            savedMoves: aiSolution.savedMoves,
            source: aiSolution.source,
            baseColor: branchBaseColor,
            step0CenterPos: branchStep0CenterPos,
            cfopAnalysis: branchAnalysisData,
            phaseSegments: aiSolution.phaseSegments || []
          }
        };
        set({
          snapshots: newSnapshots,
          aiNodeMark: {
            type: isBranchContext ? 'branch' : 'main',
            index: currentIndex,
            branchStartIndex: branchAnchorIndex,
            savedMoves: Math.max(0, aiSolution.savedMoves || 0),
            moveCount: aiSolution.moveCount,
            source: aiSolution.source,
            baseColor: branchBaseColor,
            message: aiSolution.message
          }
        });
        
        get().switchBranch(newSnapshots[branchAnchorIndex].branch, branchAnchorIndex);
        get().setCurrentIndex(currentIndex + 1, { preserveAiStatus: true });
      }
    } catch (e) {
      console.error("AI Future search failed in frontend solver:", e);
    } finally {
      set({ isComputing: false });
    }
  },

  switchBranch: (branch, startIndex = get().currentIndex) => {
    // Instead of replacing snapshots, set activeBranch
    set({
      activeBranch: branch ? { ...branch, startIndex } : null,
      isComputing: false,
    });
  },

  switchTimeline: (index) => {
    const timelines = get().savedTimelines;
    if (index >= 0 && index < timelines.length) {
      const tl = timelines[index];
      set({
        activeTimelineIndex: index,
        snapshots: tl.snapshots,
        activeBranch: null,
        currentFormula: tl.formula,
        cfopAnalysis: tl.cfopAnalysis || null,
        aiPreviewFormula: null,
        aiSolveStatus: null,
        aiNodeMark: null,
        aiRecommendations: [], // Clear old recommendations
      });
    }
  },

  calculateAIRecommendations: async () => {
    const { snapshots, baseColor } = get();
    const targetSnapshots = snapshots;
    const eligibleIndexes = targetSnapshots
      .map((snap, idx) => ({ snap, idx }))
      .filter(({ snap, idx }) => {
        if (idx <= 0 || idx >= targetSnapshots.length - 1) return false;
        if (!snap?.state || snap.move === 'Start') return false;
        const phase = normalizeRecommendationPhase(snap.phase);
        if (!phase) return false;
        const remainingMoves = targetSnapshots
          .slice(idx + 1)
          .filter(s => s.move && s.move !== 'Start')
          .length;
        return remainingMoves >= 3;
      })
      .map(({ idx }) => idx);

    if (!eligibleIndexes.length) {
      set({ aiRecommendations: [] });
      return [];
    }

    const runSnapshots = targetSnapshots;
    const bestByPhase = {};
    let cursor = 0;
    let completedCount = 0;
    const workerCount = Math.min(4, eligibleIndexes.length);
    set({
      isComputing: true,
      aiRecommendations: [],
      aiNodeMark: null,
      aiSolveStatus: {
        source: 'node-analysis',
        message: `节点分析中：0/${eligibleIndexes.length}`,
        savedMoves: 0,
        moveCount: 0
      }
    });

    const scanOne = async (idx) => {
      const snap = runSnapshots[idx];
      const phase = normalizeRecommendationPhase(snap.phase);
      if (!phase) return;

      const analysis = await analyzeNodeFuture({
        targetSnapshots: runSnapshots,
        currentIndex: idx,
        contextBaseColor: baseColor,
        timeoutMs: 8000
      });
      const aiSolution = analysis?.aiSolution;
      const savedMoves = Math.max(0, aiSolution?.savedMoves || 0);
      if (!aiSolution?.shouldCreateBranch || !aiSolution.formula || savedMoves < 1) return;

      const recommendation = {
        index: idx,
        savedMoves,
        phase,
        source: aiSolution.source,
        moveCount: aiSolution.moveCount,
        baselineMoveCount: aiSolution.baselineMoveCount,
        formula: aiSolution.formula,
        baseColor: aiSolution.baseColor,
        message: aiSolution.message
      };

      const currentBest = bestByPhase[phase];
      if (
        !currentBest ||
        recommendation.savedMoves > currentBest.savedMoves ||
        (recommendation.savedMoves === currentBest.savedMoves && recommendation.moveCount < currentBest.moveCount) ||
        (recommendation.savedMoves === currentBest.savedMoves && recommendation.moveCount === currentBest.moveCount && recommendation.index < currentBest.index)
      ) {
        bestByPhase[phase] = recommendation;
      }
    };

    const runWorker = async () => {
      while (cursor < eligibleIndexes.length) {
        const idx = eligibleIndexes[cursor];
        cursor += 1;
        await scanOne(idx);
        completedCount += 1;
        if (get().snapshots === runSnapshots) {
          set(state => ({
            aiSolveStatus: state.aiSolveStatus?.source === 'node-analysis'
              ? { ...state.aiSolveStatus, message: `节点分析中：${completedCount}/${eligibleIndexes.length}` }
              : state.aiSolveStatus
          }));
        }
      }
    };

    try {
      await Promise.all(Array.from({ length: workerCount }, runWorker));
      if (get().snapshots !== runSnapshots) return [];
      const recommendations = CFOP_STAGES
        .map(phase => bestByPhase[phase])
        .filter(Boolean);
      set({
        aiRecommendations: recommendations,
        aiSolveStatus: {
          source: 'node-analysis',
          message: recommendations.length
            ? `节点分析完成：发现 ${recommendations.length} 个优化点`
            : '节点分析完成：没有发现更优节点',
          savedMoves: 0,
          moveCount: 0
        }
      });
      return recommendations;
    } catch (err) {
      console.error("AI recommendation scan failed:", err);
      set({
        aiRecommendations: [],
        aiSolveStatus: {
          source: 'node-analysis',
          message: '节点分析失败，请确认后端求解服务已启动',
          savedMoves: 0,
          moveCount: 0
        }
      });
      return [];
    } finally {
      if (get().snapshots === runSnapshots) {
        set({ isComputing: false });
      }
    }
  },

  setCurrentIndex: (index, options = {}) => set((state) => ({
    currentIndex: index,
    aiPreviewFormula: null,
    aiSolveStatus: options.preserveAiStatus ? state.aiSolveStatus : null
  })),
  
  nextStep: () => set((state) => {
    const targetSnapshots = state.activeBranch ? state.activeBranch.fullSnapshots : state.snapshots;
    return { currentIndex: Math.min(state.currentIndex + 1, targetSnapshots.length - 1) };
  }),
  
  prevStep: () => set((state) => {
    let nextIdx = Math.max(state.currentIndex - 1, 0);
    let newActiveBranch = state.activeBranch;
    // If going back BEFORE the branch point, we can optionally deactivate the branch, 
    // but the user might just be rewinding. Let's deactivate if we go before startIndex
    if (newActiveBranch && nextIdx < newActiveBranch.startIndex) {
      newActiveBranch = null;
    }
    return { 
      currentIndex: nextIdx,
      activeBranch: newActiveBranch
    };
  }),

  setAnimationSpeed: (speed) => set({ animationSpeed: speed }),
}));
