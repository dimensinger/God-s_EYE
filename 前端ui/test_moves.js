import * as THREE from 'three';
import { applyMove, createInitialState } from './src/lib/cubeLogic.js';

let state = createInitialState();
state = applyMove(state, 'E'); 
state = applyMove(state, 'F'); 

const piece3 = state.find(c => c.initialPos.join() === '1,1,0'); // Top-Right edge
console.log("Piece initial: 1,1,0 -> Current pos:", piece3.position);
