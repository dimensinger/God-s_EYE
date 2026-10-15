import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as THREE from 'three';
import { applyMove, createInitialState } from '../src/lib/cubeLogic.js';
import { invertFormula, solveHexahedronState } from '../src/lib/cubeSolver.js';

const payload = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const faces = payload.hexahedron_state || payload.result?.final_state?.hexahedron_state;
assert(faces, 'Missing six-face state');
const order = 'URFDLB';
const centers = Object.fromEntries([...order].map(f => [faces[f][1][1], f]));
const expected = [...order].flatMap(f => faces[f].flat().map(hex => centers[hex])).join('');
let state = createInitialState();
const solution = solveHexahedronState(faces);
for (const move of invertFormula(solution).split(/\s+/).filter(Boolean)) state = applyMove(state, move);

const directions = { U: [0,1,0], R: [1,0,0], F: [0,0,1], D: [0,-1,0], L: [-1,0,0], B: [0,0,-1] };
const slot = (f, r, c) => ({
  U: [c-1,1,r-1], R: [1,1-r,1-c], F: [c-1,1-r,1],
  D: [c-1,-1,1-r], L: [-1,1-r,c-1], B: [1-c,1-r,-1],
})[f];
let actual = '';
for (const face of order) for (let r=0;r<3;r++) for (let c=0;c<3;c++) {
  const position = slot(face,r,c);
  const piece = state.find(p => p.position.every((v,i) => Math.abs(v-position[i]) < .01));
  assert(piece, 'Missing visual cubie');
  const normal = new THREE.Vector3(...directions[face]);
  const orientation = new THREE.Quaternion(...piece.quaternion);
  const colorFace = Object.entries(directions).find(([, direction]) =>
    piece.initialPos.some((v,i) => direction[i] && v === direction[i]) &&
    new THREE.Vector3(...direction).applyQuaternion(orientation).dot(normal) > .99)?.[0];
  assert(colorFace, 'Missing outward sticker');
  actual += colorFace;
}
assert.equal(actual, expected, 'Recognized colors do not match reconstructed 3D cubies');
console.log('Recognized state -> existing solver -> 3D cubies: 54/54 match');
