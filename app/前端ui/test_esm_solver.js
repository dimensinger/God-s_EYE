import { createInitialState, applyMove, extractCFOPStateString } from './src/lib/cubeLogic.js';
import { solveStateStringCFOP } from './src/lib/cubeSolver.js';

try {
  let state = createInitialState();
  
  // Apply a scramble formula
  const scramble = "R U R' U'";
  console.log('Applying scramble:', scramble);
  scramble.split(' ').forEach(move => {
    state = applyMove(state, move);
  });
  
  const stateStr = extractCFOPStateString(state);
  console.log('Extracted state string:', stateStr);
  console.log('State string length:', stateStr.length);
  
  const solution = solveStateStringCFOP(stateStr);
  console.log('CFOP Solver solution:', solution);
} catch (e) {
  console.error('Error occurred:', e.stack || e);
}
