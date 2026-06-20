import assert from 'node:assert/strict';
import {
  applyMove,
  computePieceLevels,
  createInitialState,
  invertSequence,
  parseFormulaToSnapshots,
  unrollDoubleMoves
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

assert.equal(betterResult.formula, "U'");
assert.equal(betterResult.source, 'bounded-search');
assert.equal(betterResult.shouldCreateBranch, true);
assert.equal(betterResult.savedMoves, 2);
assert.deepEqual(betterResult.phaseSegments.map(s => s.phase), ['P']);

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
assert.equal(independentResult.source, 'not-better-than-mainline');
assert.match(independentResult.message, /未创建更长分支/);
assert.equal(independentResult.phaseSegments.length, 0);
assert.equal(independentResult.diagnostics.stateValidation.valid, true);

console.log('AI node solver regression passed');
