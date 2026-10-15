const { RubiksCube, default: cfopSolver } = require('rubiks-cube-solver');

try {
  const solved = 'fffffffff' + 'rrrrrrrrr' + 'uuuuuuuuu' + 'ddddddddd' + 'lllllllll' + 'bbbbbbbbb';
  const cube = new RubiksCube(solved);
  console.log('Initial state:', cube.toString());
  
  // Apply a simple scramble
  cube.move("R");
  cube.move("U");
  const scrambledState = cube.toString();
  console.log('Scrambled state (R U):', scrambledState);
  
  // Try to solve it
  const solverFunc = typeof cfopSolver === 'function' ? cfopSolver : require('rubiks-cube-solver');
  const solution = solverFunc(scrambledState);
  console.log('Solution for R U:', solution);
} catch (e) {
  console.error('Failed:', e.stack || e.message || e);
}
