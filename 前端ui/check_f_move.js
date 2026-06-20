import { createInitialState, applyMove } from './src/lib/cubeLogic.js';
import * as THREE from 'three';

const BRIGHT_COLORS = {
  U: '#FFDD00', // Yellow
  D: '#FFFFFF', // White
  F: '#00EA44', // Green
  B: '#0088FF', // Blue
  R: '#FF2222', // Red
  L: '#FF8800'  // Orange
};

const getFaceColor = (initialPos, faceIndex) => {
  let color = null;
  if (faceIndex === 0 && initialPos[0] === 1) color = BRIGHT_COLORS.R;
  if (faceIndex === 1 && initialPos[0] === -1) color = BRIGHT_COLORS.L;
  if (faceIndex === 2 && initialPos[1] === 1) color = BRIGHT_COLORS.U;
  if (faceIndex === 3 && initialPos[1] === -1) color = BRIGHT_COLORS.D;
  if (faceIndex === 4 && initialPos[2] === 1) color = BRIGHT_COLORS.F;
  if (faceIndex === 5 && initialPos[2] === -1) color = BRIGHT_COLORS.B;
  return color;
};

const FACES = [
  { name: 'R', normal: new THREE.Vector3(1, 0, 0), index: 0 },
  { name: 'L', normal: new THREE.Vector3(-1, 0, 0), index: 1 },
  { name: 'U', normal: new THREE.Vector3(0, 1, 0), index: 2 },
  { name: 'D', normal: new THREE.Vector3(0, -1, 0), index: 3 },
  { name: 'F', normal: new THREE.Vector3(0, 0, 1), index: 4 },
  { name: 'B', normal: new THREE.Vector3(0, 0, -1), index: 5 },
];

function check() {
  let state = createInitialState();
  
  console.log("Initial state center cubies:");
  state.forEach(c => {
    if (c.initialPos.filter(x => x === 0).length === 2) {
      // It is a center
      console.log(`Center at initialPos ${c.initialPos} position ${c.position}`);
    }
  });

  // Apply F
  state = applyMove(state, 'F');
  console.log("\nAfter F, let's see which cubies moved:");
  state.forEach(c => {
    const dx = c.position[0] - c.initialPos[0];
    const dy = c.position[1] - c.initialPos[1];
    const dz = c.position[2] - c.initialPos[2];
    if (dx !== 0 || dy !== 0 || dz !== 0) {
      // Cubie moved!
      // Let's print its face stickers and their colors
      const stickers = [];
      FACES.forEach(f => {
        const color = getFaceColor(c.initialPos, f.index);
        if (color) {
          stickers.push({ face: f.name, colorName: Object.keys(BRIGHT_COLORS).find(k => BRIGHT_COLORS[k] === color) });
        }
      });
      console.log(`Cubie initialPos ${c.initialPos} moved to ${c.position}. Stickers:`, stickers);
    }
  });
}

check();
