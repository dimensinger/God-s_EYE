import { create } from 'zustand';
import * as THREE from 'three';
import { 
  createInitialState, 
  applyMove, 
  parseFormulaToSnapshots, 
  invertSequence,
  extractCFOPStateString,
  optimizeFormula,
  getActivePieceIds,
  computePieceLevels,
  translateFormulaToWhiteBottom,
  convertAbsoluteToRelativeFormula,
  detectCrossFace,
  CENTER_INITIAL_POSITIONS,
  unrollDoubleMoves
} from '../lib/cubeLogic';

import { solveHexahedronState, solveHexahedronStateCFOP, solveStateStringCFOP, solveStateStringKociemba, invertFormula } from '../lib/cubeSolver';

const getGroupRotationForColor = (color) => {
  switch (color) {
    case 'white':
      return [Math.PI, 0, 0]; // White on top originally, rotate 180 deg to bring to bottom
    case 'yellow':
      return [0, 0, 0];       // Yellow is already at bottom
    case 'green':
      return [-Math.PI / 2, 0, 0]; // Front green to bottom
    case 'blue':
      return [Math.PI / 2, 0, 0];  // Back blue to bottom
    case 'red':
      return [0, 0, -Math.PI / 2]; // Right red to bottom
    case 'orange':
      return [0, 0, Math.PI / 2];  // Left orange to bottom
    default:
      return [Math.PI, 0, 0];
  }
};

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

function rotationFromViewAxes(viewAxes) {
  const matrix = new THREE.Matrix4().makeBasis(
    new THREE.Vector3(...viewAxes.x),
    new THREE.Vector3(...viewAxes.y),
    new THREE.Vector3(...viewAxes.z)
  );

  const euler = new THREE.Euler().setFromRotationMatrix(matrix, "XYZ");
  return [euler.x, euler.y, euler.z];
}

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
  
  savedTimelines: [],
  activeTimelineIndex: 0,
  aiPreviewFormula: null,
  aiRecommendations: [],
  
  // Actions
  resetStore: () => set({
    snapshots: [{ state: createInitialState(), move: 'Start', phase: 'Init' }],
    currentIndex: 0,
    currentFormula: '',
    originalFormula: '',
    scrambledInitialState: null,
    baseColor: 'white',
    groupRotation: [0, 0, 0],
    isComputing: false,
    aiPreviewFormula: null
  }),
  setHighlightMode: (val) => set({ isHighlightMode: val }),
  setGrayscaleMode: (val) => set({ isGrayscaleMode: val }),
  setAutoResetView: (val) => set({ isAutoResetView: val }),
  setFormula: async (formula, isBranch = false) => {
    // Normalize smart quotes to standard apostrophes
    let normalizedFormula = formula.replace(/[’‘´`]/g, "'");
    normalizedFormula = unrollDoubleMoves(normalizedFormula);

    set((state) => ({ 
      isComputing: true, 
      currentFormula: normalizedFormula,
      originalFormula: isBranch ? state.originalFormula : normalizedFormula 
    }));
    let backendBaseColor = null;
    let viewAxes = null;
    try {
      try {
        // 1. Analyze the original formula to get the base color
        const res = await fetch('http://127.0.0.1:5058/api/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ formula: normalizedFormula, base: 'auto' })
        });
        if (res.ok) {
          const data = await res.json();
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

      const baseState = get().scrambledInitialState || createInitialState();
      const scrambleFormula = invertSequence(normalizedFormula);
      
      // Apply scramble formula to get the starting state (if starting from solved)
      let initialState = baseState;
      if (!get().scrambledInitialState) {
        const scrambleMoves = scrambleFormula.trim().split(/\s+/).filter(m => m.length > 0);
        scrambleMoves.forEach(move => {
          initialState = applyMove(initialState, move);
        });
      }

      const snapshots = await parseFormulaToSnapshots(initialState, normalizedFormula);
      const detectedColor = detectCrossFace(snapshots);
      const finalBaseColor = backendBaseColor || detectedColor || 'white';
      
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
        currentFormula: formula,
        baseColor: finalBaseColor,
        groupRotation: groupRotation,
        savedTimelines: [{ name: '原始路径', formula: normalizedFormula, snapshots }],
        activeTimelineIndex: 0,
        aiPreviewFormula: null
      });
    } catch (e) {
      console.error(e);
    } finally {
      set({ isComputing: false });
    }
  },

  setAbsoluteFormula: async (absoluteFormula) => {
    set({ isComputing: true });
    try {
      // We no longer convert absolute to relative, as absolute formulas map cleanly
      // to observer-relative rotations in the 3D engine, avoiding S/E/M bugs.
      await get().setFormula(absoluteFormula);
    } catch (e) {
      console.error("Failed to load absolute formula:", e);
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
        currentFormula: cfopFormula, // Auto fill the CFOP formula
        originalFormula: cfopFormula,
        savedTimelines: [],
        activeTimelineIndex: 0,
        aiPreviewFormula: null,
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
    const { snapshots, currentIndex, baseColor } = get();
    set({ isComputing: true });
    try {
      const currentState = snapshots[currentIndex].state;
      const stateString = extractCFOPStateString(currentState);
      
      console.log("[useCubeStore] Current state CFOP string:", stateString);
      
      let futureFormula = solveStateStringCFOP(stateString);
      if (!futureFormula) {
        console.warn("CFOP solver failed, falling back to Kociemba solver...");
        futureFormula = solveStateStringKociemba(stateString);
      }
      
      console.log("[useCubeStore] Solved futureFormula:", futureFormula);
      
      const unrolledFutureFormula = unrollDoubleMoves(futureFormula);
      set({ aiPreviewFormula: unrolledFutureFormula });
      
      if (futureFormula) {
        const pastMoves = snapshots.slice(1, currentIndex + 1).map(s => s.move).join(' ');
        const newFullFormulaRaw = (pastMoves + ' ' + futureFormula).trim();
        const newFullFormula = unrollDoubleMoves(optimizeFormula(newFullFormulaRaw));
        
        const optimizedFutureMovesRaw = unrollDoubleMoves(optimizeFormula(futureFormula));
        const futureMovesArr = optimizedFutureMovesRaw.split(/\s+/).filter(m => m);
        
        const getBranchPhase = (totalPast, bIdx) => {
          const absIdx = totalPast + bIdx;
          if (absIdx < 8) return 'C';
          if (absIdx < 32) return 'F';
          if (absIdx < 45) return 'O';
          return 'P';
        };

        const branchSnapshots = [...snapshots.slice(0, currentIndex + 1)];
        let tempState = snapshots[currentIndex].state;
        const totalPastMoves = branchSnapshots.length - 1;

        // Find the step0CenterPos from the first snapshot (Step 0)
        const initialState = snapshots[0].state;
        const baseInitPos = CENTER_INITIAL_POSITIONS[baseColor] || [0, 1, 0];
        const step0CenterCubie = initialState.find(c =>
          c.initialPos[0] === baseInitPos[0] &&
          c.initialPos[1] === baseInitPos[1] &&
          c.initialPos[2] === baseInitPos[2]
        );
        const step0CenterPos = step0CenterCubie ? step0CenterCubie.position : baseInitPos;

        for (let i = 0; i < futureMovesArr.length; i++) {
          const move = futureMovesArr[i];
          tempState = applyMove(tempState, move, step0CenterPos, baseColor);
          const phase = getBranchPhase(totalPastMoves, i);
          
          const activeIds = getActivePieceIds(tempState, baseColor);
          const pieceLevels = computePieceLevels(null, i, futureMovesArr.length, activeIds, tempState, baseColor);

          branchSnapshots.push({ 
            state: tempState, 
            move, 
            phase,
            activePieceIds: activeIds,
            pieceLevels: pieceLevels
          }); 
        }
        
        const newSnapshots = snapshots.map(s => {
          const { branch, ...rest } = s;
          return rest;
        });
        newSnapshots[currentIndex] = {
          ...newSnapshots[currentIndex],
          branch: {
            moves: futureMovesArr,
            formula: newFullFormula,
            fullSnapshots: branchSnapshots
          }
        };
        set({ snapshots: newSnapshots });
        
        get().switchBranch(newSnapshots[currentIndex].branch);
        get().setCurrentIndex(currentIndex + 1);
      }
    } catch (e) {
      console.error("AI Future search failed in frontend solver:", e);
    } finally {
      set({ isComputing: false });
    }
  },

  switchBranch: (branch) => {
    // Instead of replacing snapshots, set activeBranch
    set({
      activeBranch: branch ? { ...branch, startIndex: get().currentIndex } : null,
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
        currentFormula: tl.formula,
        aiPreviewFormula: null,
        aiRecommendations: [], // Clear old recommendations
      });
    }
  },

  calculateAIRecommendations: async () => {
    const { snapshots } = get();
    const recommendations = [];
    
    snapshots.forEach((snap, idx) => {
      if (snap.branch && snap.branch.savedMoves > 0) {
        recommendations.push({
          index: idx,
          savedMoves: snap.branch.savedMoves,
          phase: snap.phase
        });
      }
    });
    
    set({ aiRecommendations: recommendations });
  },

  setCurrentIndex: (index) => set({ currentIndex: index, aiPreviewFormula: null }),
  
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
