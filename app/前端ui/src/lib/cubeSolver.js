import Cube from './cubejs-bundle.js';
import cfopSolverPkg from 'rubiks-cube-solver';
const cfopSolver = typeof cfopSolverPkg === 'function' ? cfopSolverPkg : (cfopSolverPkg.default || cfopSolverPkg);

// Define the face order expected by Kociemba/cubejs: U R F D L B
const FACE_NAMES = ['U', 'R', 'F', 'D', 'L', 'B'];

export const solveHexahedronState = (hexahedron_state) => {
  // 1. Identify which hex color represents which face (based on the center piece of each face)
  const centerColors = {};
  FACE_NAMES.forEach(face => {
    const color = hexahedron_state[face][1][1];
    centerColors[color] = face;
  });

  // 2. Map the 54 colors to a 54-character string of 'U', 'R', 'F', 'D', 'L', 'B'
  let stateString = '';
  
  FACE_NAMES.forEach(face => {
    const matrix = hexahedron_state[face];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const hex = matrix[r][c];
        const faceName = centerColors[hex];
        if (!faceName) {
          throw new Error(`Unknown color ${hex} found at ${face} [${r}][${c}]`);
        }
        stateString += faceName;
      }
    }
  });

  // Check if already solved
  if (stateString === 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB') {
    return '';
  }

  console.log('[cubeSolver] Kociemba state string:', stateString);

  // 3. Initialize cubejs
  try {
    Cube.initSolver();
  } catch (e) {
    console.warn("Cube solver already initialized or init error:", e);
  }

  // 4. Solve the cube 
  const cube = Cube.fromString(stateString);
  const solution = cube.solve();
  
  console.log('[cubeSolver] Frontend solution:', solution);

  return solution;
};

export const solveHexahedronStateCFOP = (hexahedron_state) => {
  const centerColors = {};
  FACE_NAMES.forEach(face => {
    const color = hexahedron_state[face][1][1];
    centerColors[color] = face.toLowerCase();
  });

  // rubiks-cube-solver expects order: F, R, U, D, L, B
  const cfopOrder = ['F', 'R', 'U', 'D', 'L', 'B'];
  let stateString = '';
  
  cfopOrder.forEach(face => {
    const matrix = hexahedron_state[face];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const hex = matrix[r][c];
        const faceName = centerColors[hex];
        if (!faceName) {
          throw new Error(`Unknown color ${hex} found at ${face} [${r}][${c}]`);
        }
        stateString += faceName;
      }
    }
  });

  if (stateString === 'fffffffffuuuuuuuuurrrrrrrrrdddddddddlllllllllbbbbbbbbb' ||
      stateString === 'fffffffffuuuuuuuuudddddddddlllllllllrrrrrrrrrbbbbbbbbb' || 
      stateString === 'fffffffffuuuuuuuuudddddddddrrrrrrrrrlllllllllbbbbbbbbb' ||
      stateString === 'fffffffffuuuuuuuuulllllllllrrrrrrrrrdddddddddbbbbbbbbb') {
      // It's solved. We can just check standard CFOP solved string:
      // wait, standard solved string for F R U D L B:
      // fffffffff rrrrrrrrr uuuuuuuuu ddddddddd lllllllll bbbbbbbbb
  }
  
  const solvedStateStr = 'fffffffffuuuuuuuuudddddddddlllllllllrrrrrrrrrbbbbbbbbb'; // Let's just rely on the solver throwing or returning empty
  
  try {
    const solution = cfopSolver(stateString);
    if (!solution) return '';
    const formattedSolution = solution.replace(/prime/g, "'");
    console.log('[cubeSolver] CFOP solution:', formattedSolution);
    return formattedSolution;
  } catch(e) {
    console.warn("CFOP solver unavailable for this pattern, fallback to Kociemba:", e);
    return solveHexahedronState(hexahedron_state);
  }
};
export const solveStateStringCFOP = (stateString) => {
  if (!stateString || stateString.length !== 54) return '';

  if (stateString === 'fffffffffuuuuuuuuudddddddddlllllllllrrrrrrrrrbbbbbbbbb' ||
      stateString === 'fffffffffuuuuuuuuudddddddddrrrrrrrrrlllllllllbbbbbbbbb') {
    return '';
  }
  
  try {
    const solution = cfopSolver(stateString);
    if (!solution) return '';
    const formattedSolution = solution.replace(/prime/g, "'");
    console.log('[cubeSolver] AI Branch CFOP solution:', formattedSolution);
    return formattedSolution;
  } catch(e) {
    console.warn("AI Branch CFOP solver unavailable for this pattern:", e);
    return '';
  }
};
export const invertFormula = (formula) => {
  if (!formula || formula.trim() === '') return '';
  const moves = formula.trim().split(/\s+/);
  const inverted = moves.reverse().map(move => {
    if (move.endsWith("'")) return move.slice(0, -1);
    if (move.endsWith("2")) return move;
    return move + "'";
  });
  return inverted.join(' ');
};

export const solveStateStringKociemba = (cfopStr) => {
  if (!cfopStr || cfopStr.length !== 54) return '';
  const f = cfopStr.slice(0, 9);
  const r = cfopStr.slice(9, 18);
  const u = cfopStr.slice(18, 27);
  const d = cfopStr.slice(27, 36);
  const l = cfopStr.slice(36, 45);
  const b = cfopStr.slice(45, 54);
  
  const kociembaStr = (u + r + f + d + l + b).toUpperCase();
  try {
    Cube.initSolver();
    const cube = Cube.fromString(kociembaStr);
    const solution = cube.solve();
    console.log('[cubeSolver] AI Branch Kociemba solution:', solution);
    return solution;
  } catch (e) {
    console.warn("Kociemba solver failed:", e);
    return "";
  }
};
