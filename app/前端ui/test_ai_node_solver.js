import assert from 'node:assert/strict';
import {
  applyMove,
  computePieceLevels,
  createInitialState,
  invertSequence,
  isCubeSolved,
  parseFormulaToSnapshots,
  unrollDoubleMoves,
  getTeachingFocus
} from './src/lib/cubeLogic.js';
import { solveNodeFuture } from './src/lib/aiNodeSolver.js';

const buildTimeline = async (formula) => {
  let initialState = createInitialState();
  for (const move of invertSequence(formula).split(/\s+/).filter(Boolean)) {
    initialState = applyMove(initialState, move);
  }
  return parseFormulaToSnapshots(initialState, unrollDoubleMoves(formula));
};

const formula = "R U R' U'";
const snapshots = await buildTimeline(formula);
const currentIndex = snapshots.length - 2;
const result = solveNodeFuture({
  currentState: snapshots[currentIndex].state,
  timelineSnapshots: snapshots,
  currentIndex,
  baseColor: 'yellow',
  step0CenterPos: [0, -1, 0]
});

assert.equal(result.formula, '');
assert.equal(result.source, 'no-valid-solution');
assert.equal(result.shouldCreateBranch, false);
assert.equal(result.baselineFormula, "U'");
assert.match(result.message, /还没有拿到 CFOP 求解器候选/);
assert.equal(result.candidates.find(c => c.source === 'timeline-remainder')?.solves, true);
assert.equal(result.diagnostics.stateValidation.valid, true);
assert.equal(typeof result.diagnostics.currentPhase, 'string');
assert.ok(Array.isArray(result.candidates));

const repeatedUTimeline = await buildTimeline('U U U');
const betterResult = solveNodeFuture({
  currentState: repeatedUTimeline[0].state,
  timelineSnapshots: repeatedUTimeline,
  currentIndex: 0,
  baseColor: 'white',
  step0CenterPos: [0, 1, 0]
});

assert.equal(betterResult.formula, '');
assert.equal(betterResult.source, 'no-valid-solution');
assert.equal(betterResult.shouldCreateBranch, false);
assert.equal(betterResult.savedMoves, 0);
assert.equal(betterResult.candidates.find(c => c.source === 'bounded-search')?.formula, "U'");
assert.equal(betterResult.candidates.find(c => c.source === 'bounded-search')?.solves, true);

const candidateBaseResult = solveNodeFuture({
  currentState: repeatedUTimeline[0].state,
  timelineSnapshots: repeatedUTimeline,
  currentIndex: 0,
  baseColor: 'yellow',
  step0CenterPos: [0, -1, 0],
  backendCandidates: [{
    source: 'native-cfop',
    formula: "U'",
    baseColor: 'green',
    step0CenterPos: [0, 0, 1],
    phaseSegments: [{ phase: 'C', start: 0, end: 0, formula: "U'", moves: ["U'"], moveCount: 1 }]
  }]
});

assert.equal(candidateBaseResult.source, 'native-cfop');
assert.equal(candidateBaseResult.baseColor, 'green');
assert.equal(candidateBaseResult.step0CenterPos.join(','), '0,0,1');
assert.deepEqual(candidateBaseResult.phaseSegments.map(s => s.phase), ['C']);

const oStageAnalysis = {
  base_color: 'white',
  basis: {
    D: '白(U)',
    U: '黄(D)',
    F: '绿(F)',
    B: '蓝(B)',
    R: '橙(L)',
    L: '红(R)'
  },
  timeline: [{ token_index: 0, stage: 'O' }],
  cross_goals: {
    DF: { slot: 'DF', completed_at: { token_index: 0 } },
    DR: { slot: 'DR', completed_at: { token_index: 0 } },
    DB: { slot: 'DB', completed_at: { token_index: 0 } },
    DL: { slot: 'DL', completed_at: { token_index: 0 } }
  },
  f2l_goals: {
    DFR: { slot: 'DFR', edge_slot: 'FR', completed_at: { token_index: 0 } },
    DRB: { slot: 'DRB', edge_slot: 'RB', completed_at: { token_index: 0 } },
    DBL: { slot: 'DBL', edge_slot: 'BL', completed_at: { token_index: 0 } },
    DLF: { slot: 'DLF', edge_slot: 'LF', completed_at: { token_index: 0 } }
  }
};
const oStageLevels = computePieceLevels(oStageAnalysis, 0, 10, [], createInitialState(), 'white');
assert.equal(oStageLevels['0,-1,1'], 1);
assert.notEqual(oStageLevels['0,1,1'], 1);

const f2lPreviewAnalysis = {
  base_color: 'white',
  cross_goals: oStageAnalysis.cross_goals,
  f2l_goals: {
    DFR: { slot: 'DFR', edge_slot: 'FR', completed_at: { token_index: 10 } },
    DRB: { slot: 'DRB', edge_slot: 'RB', completed_at: { token_index: 20 } },
    DBL: { slot: 'DBL', edge_slot: 'BL', completed_at: { token_index: 30 } },
    DLF: { slot: 'DLF', edge_slot: 'LF', completed_at: { token_index: 40 } }
  },
  timeline: [{ token_index: 7, stage: 'F' }]
};
const f2lPreviewLevels = computePieceLevels(f2lPreviewAnalysis, 7, 50, [], createInitialState(), 'white');
const f2lFocus = getTeachingFocus(f2lPreviewAnalysis, 7);
assert.equal(f2lPreviewLevels['1,-1,1'], 1);
assert.equal(f2lPreviewLevels['1,0,1'], 1);
assert.equal(f2lPreviewLevels['1,-1,-1'], 4);
assert.equal(f2lPreviewLevels['1,0,-1'], 4);
assert.equal(f2lFocus.type, 'f2l-slot');
assert.equal(f2lFocus.slot, 'DFR');
assert.deepEqual(f2lFocus.targetPosition, [1, -1, 1]);

const longFormula = "U' F U F' U U R U R' U' F R U R' U' F' L U L' U' B U B' U' R U R' U' F R U R' U' F'";
const longTimeline = await buildTimeline(longFormula);
const independentResult = solveNodeFuture({
  currentState: longTimeline[1].state,
  timelineSnapshots: longTimeline,
  currentIndex: 1,
  baseColor: 'white',
  step0CenterPos: [0, 1, 0]
});

assert.equal(independentResult.shouldCreateBranch, false);
assert.equal(independentResult.formula, '');
assert.equal(independentResult.source, 'no-valid-solution');
assert.equal(independentResult.baselineFormula, longTimeline.slice(2).map(s => s.move).filter(Boolean).join(' '));
assert.match(independentResult.message, /普通复原公式/);
assert.equal(independentResult.phaseSegments.length, 0);
assert.equal(independentResult.diagnostics.stateValidation.valid, true);

const longerVerifiedCandidateResult = solveNodeFuture({
  currentState: repeatedUTimeline[0].state,
  timelineSnapshots: repeatedUTimeline,
  currentIndex: 0,
  baseColor: 'white',
  step0CenterPos: [0, 1, 0],
  maxSearchDepth: 0,
  backendCandidates: [{
    source: 'native-cfop',
    formula: "U U U R U R' U' R U R' U' R U R' U' R U R' U' R U R' U' R U R' U'",
    baseColor: 'white',
    step0CenterPos: [0, 1, 0]
  }]
});

assert.equal(longerVerifiedCandidateResult.source, 'native-cfop');
assert.equal(longerVerifiedCandidateResult.shouldCreateBranch, true);
assert.equal(longerVerifiedCandidateResult.savedMoves, 0);
assert.match(longerVerifiedCandidateResult.message, /已生成 CFOP 机器解/);

const userFormulaWithSliceMove = "L2 F' D' F' U2 B' U' B U2 F U' U2 F' U2 B' R B R' B' U' B U B U2 B' U R' U' R U F' U F U' F' U F U' B F2 L' F L' F' L2 F L' S' U2 F2 U F U F' U' F' U' F' U F' U2";
const userTimeline = await buildTimeline(userFormulaWithSliceMove);
const userNodeIndex = 2;
const verifiedBackendFormula = "S' R D' B2 R' D2 B2 F' R' F' R F' D F D' R F' R' L F L' F L F L' R F' R' F2 D' F' D U2 R2 U' L' U R2 U' L U'";
const verifiedBackendSegments = [
  { phase: 'C', start: 0, end: 0, formula: "S'", moves: ["S'"], moveCount: 1 }
];
const userNodeResult = solveNodeFuture({
  currentState: userTimeline[userNodeIndex].state,
  timelineSnapshots: userTimeline,
  currentIndex: userNodeIndex,
  baseColor: 'yellow',
  step0CenterPos: [0, -1, 0],
  backendCandidates: [{
    source: 'native-cfop',
    formula: verifiedBackendFormula,
    baseColor: 'blue',
    step0CenterPos: [0, 0, -1],
    phaseSegments: verifiedBackendSegments,
    formulaMode: 'absolute-color-bound'
  }]
});

assert.equal(userNodeResult.source, 'native-cfop');
assert.equal(userNodeResult.shouldCreateBranch, true);
assert.equal(userNodeResult.formula, verifiedBackendFormula);
assert.equal(userNodeResult.savedMoves > 0, true);
assert.equal(userNodeResult.phaseSegments[0].formula, "S'");

let userBranchFinalState = userTimeline[userNodeIndex].state;
for (const move of unrollDoubleMoves(userNodeResult.formula).split(/\s+/).filter(Boolean)) {
  userBranchFinalState = applyMove(
    userBranchFinalState,
    move,
    userNodeResult.step0CenterPos,
    userNodeResult.baseColor
  );
}
assert.equal(isCubeSolved(userBranchFinalState), true);

console.log('AI node solver regression passed');
