const Cube = require('rubiks-cube-solver');

let cube = new Cube.RubiksCube();
console.log("Initial state:", cube.toString());

cube.move("R");
cube.move("U");

let state = cube.toString();
console.log("Scrambled:", state);

let solution = Cube(state);
console.log("Solution:", solution);

// Notice that the moves are relative. 
