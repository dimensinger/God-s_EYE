import { create } from 'zustand';
import {
  createInitialState,
  parseFormulaToSnapshots,
  invertSequence,
  applyMove,
  splitFormula,
  buildReviewBranches
} from '../lib/cubeLogic';

export const useCubeStore = create((set, get) => ({
  // Core Data
  snapshots: [{ state: createInitialState(), move: 'Start', phase: 'Init' }],
  mainSnapshots: [{ state: createInitialState(), move: 'Start', phase: 'Init' }],
  formula: '',
  moves: [],
  reviewBranches: [],
  activeBranchId: null,
  currentIndex: 0,
  
  // Settings
  animationSpeed: 1, // 0.5 = slow, 1 = normal, 2 = fast
  
  // Actions
  setFormula: async (formula) => {
    // Normalize smart quotes to standard apostrophes
    const normalizedFormula = formula.replace(/[’‘´`]/g, "'");
    const moves = splitFormula(normalizedFormula);

    const solvedState = createInitialState();
    const scrambleFormula = invertSequence(normalizedFormula);
    
    // Apply scramble formula to get the starting state
    let initialState = solvedState;
    const scrambleMoves = scrambleFormula.trim().split(/\s+/).filter(m => m.length > 0);
    scrambleMoves.forEach(move => {
      initialState = applyMove(initialState, move);
    });

    const snapshots = await parseFormulaToSnapshots(initialState, normalizedFormula);
    const reviewBranches = buildReviewBranches(moves);
    set({
      formula: normalizedFormula,
      moves,
      snapshots,
      mainSnapshots: snapshots,
      reviewBranches,
      activeBranchId: null,
      currentIndex: 0
    });
  },

  playBranch: async (branchId) => {
    const { moves, reviewBranches } = get();
    const branch = reviewBranches.find(item => item.id === branchId);
    if (!branch) return;

    const solvedState = createInitialState();
    const scrambleFormula = invertSequence(moves.join(' '));
    let routeState = solvedState;
    splitFormula(scrambleFormula).forEach(move => {
      routeState = applyMove(routeState, move);
    });

    moves.slice(0, branch.startIndex).forEach(move => {
      routeState = applyMove(routeState, move);
    });

    const branchMoves = [
      ...branch.replacementMoves,
      ...moves.slice(branch.endIndex, Math.min(moves.length, branch.endIndex + 12))
    ];

    const branchSnapshots = await parseFormulaToSnapshots(routeState, branchMoves.join(' '), { skipBackend: true });
    set({
      snapshots: branchSnapshots,
      activeBranchId: branch.id,
      currentIndex: 0
    });
  },

  returnToMain: () => set(state => ({
    snapshots: state.mainSnapshots,
    activeBranchId: null,
    currentIndex: Math.min(state.currentIndex, state.mainSnapshots.length - 1)
  })),
  
  setCurrentIndex: (index) => set({ currentIndex: index }),
  
  nextStep: () => set((state) => ({ 
    currentIndex: Math.min(state.currentIndex + 1, state.snapshots.length - 1) 
  })),
  
  prevStep: () => set((state) => ({ 
    currentIndex: Math.max(state.currentIndex - 1, 0) 
  })),

  setAnimationSpeed: (speed) => set({ animationSpeed: speed }),
}));
