import { createInitialState, applyMove, parseFormulaToSnapshots, detectCrossFace, invertSequence } from './src/lib/cubeLogic.js';

const formula = "F F R R B L U' L U' D R' D D R D' B' D B D' B D B' D B D' B' F' D D F D F' D' F U' U D' R' D R D' R' D R S' D L D' L' D' B D F' D E' U R D R' D' R' B R R D' R' D' R D R' B' D'";

async function run() {
  const normalizedFormula = formula.replace(/[’‘´`]/g, "'");
  const baseState = createInitialState();
  const scrambleFormula = invertSequence(normalizedFormula);
  
  let initialState = baseState;
  const scrambleMoves = scrambleFormula.trim().split(/\s+/).filter(m => m.length > 0);
  scrambleMoves.forEach(move => {
    initialState = applyMove(initialState, move);
  });

  const snapshots = await parseFormulaToSnapshots(initialState, normalizedFormula);
  const detectedColor = detectCrossFace(snapshots);
  console.log("Detected Cross Color in JS:", detectedColor);
}

run().catch(console.error);
