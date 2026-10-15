const Cube = require('rubiks-cube-solver');

// Usually there is a string-based initialization or array.
let cubeState = [
  'f', 'f', 'f', 'f', 'f', 'f', 'f', 'f', 'f',
  'r', 'r', 'r', 'r', 'r', 'r', 'r', 'r', 'r',
  'u', 'u', 'u', 'u', 'u', 'u', 'u', 'u', 'u',
  'd', 'd', 'd', 'd', 'd', 'd', 'd', 'd', 'd',
  'l', 'l', 'l', 'l', 'l', 'l', 'l', 'l', 'l',
  'b', 'b', 'b', 'b', 'b', 'b', 'b', 'b', 'b'
];
// Or maybe it parses string?
// Let's scramble a solved cube
let cube = new Cube.RubiksCube();
console.log("INITIAL:", cube);

// cube.move("R U R' U'");
// or let solver = new Cube.Solver(cube); solver.solve(); ?
console.log(Object.getOwnPropertyNames(Object.getPrototypeOf(cube)));
