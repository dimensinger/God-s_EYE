const cfopSolver = require('rubiks-cube-solver');

try {
  // Try solved state
  const state = 'fffffffff' + 'rrrrrrrrr' + 'uuuuuuuuu' + 'ddddddddd' + 'lllllllll' + 'bbbbbbbbb';
  console.log('Testing solved state:', state);
  const solution = cfopSolver(state);
  console.log('Solved state solution:', solution);
} catch (e) {
  console.error('Solved state failed:', e.stack || e.message || e);
}
