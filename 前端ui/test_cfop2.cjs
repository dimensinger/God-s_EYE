const solver = require('rubiks-cube-solver');
try {
  let state = 'f'.repeat(9) + 'r'.repeat(9) + 'u'.repeat(9) + 'd'.repeat(9) + 'l'.repeat(9) + 'b'.repeat(9);
  console.log('Solved:', solver(state));

  // Scramble a little bit: R move (rotates right face, and edges)
  // Let's just use the cube class to scramble and export state
  const RubiksCube = solver.RubiksCube;
  let cube = new RubiksCube();
  cube.move('R U');
  let scrambledStr = cube.toString();
  console.log('Scrambled string:', scrambledStr);
  console.log('CFOP Solve:', solver(scrambledStr));
} catch (e) {
  console.error(e);
}
