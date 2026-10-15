import * as THREE from 'three';
import { getSolverApiBase } from './apiConfig.js';

export const translateFormulaToWhiteBottom = (formula, baseColor) => {
  if (!baseColor || baseColor === 'white' || baseColor === 'auto') return formula;
  
  // Mapping definitions to bring baseColor face to 'D' (white)
  // standard: U=yellow, D=white, F=green, B=blue, R=red, L=orange
  const mappings = {
    yellow: { U: 'D', D: 'U', F: 'B', B: 'F', R: 'R', L: 'L', x: 'x', y: "y'", z: "z'" }, // x2
    green: { U: 'F', F: 'D', D: 'B', B: 'U', R: 'R', L: 'L', x: 'x', y: 'z', z: "y'" }, // x'
    blue: { U: 'B', B: 'D', D: 'F', F: 'U', R: 'R', L: 'L', x: 'x', y: "z'", z: 'y' }, // x
    red: { U: 'R', R: 'D', D: 'L', L: 'U', F: 'F', B: 'B', x: "y'", y: 'x', z: 'z' }, // z
    orange: { U: 'L', L: 'D', D: 'R', R: 'U', F: 'F', B: 'B', x: 'y', y: "x'", z: 'z' }, // z'
  };
  
  const map = mappings[baseColor];
  if (!map) return formula;
  
  return formula.split(/\s+/).map(token => {
    if (!token) return token;
    let base = token[0];
    let isLower = base === base.toLowerCase();
    let upperBase = base.toUpperCase();
    
    // Check if we have a mapping for the base character
    if (map[upperBase]) {
      let mapped = map[upperBase];
      // For face moves, keep the case (u -> mapped lower, U -> mapped upper)
      // For rotations (x, y, z), map value might be something like "y'", we need to combine with existing suffixes
      if (['X', 'Y', 'Z'].includes(upperBase)) {
         // It's a rotation, the map key is lowercase x, y, z
      }
    }
    
    // Simplified mapping for face moves
    if (map[upperBase] && !['x', 'y', 'z'].includes(base)) {
      let mappedBase = isLower ? map[upperBase].toLowerCase() : map[upperBase];
      return mappedBase + token.slice(1);
    }
    
    // Mapping for rotations (x, y, z)
    if (['x', 'y', 'z'].includes(base)) {
      let mappedRot = map[base];
      // If original token has ', we invert the mapped rotation
      let originalInverted = token.includes("'");
      let mappedBase = mappedRot[0];
      let mappedInverted = mappedRot.includes("'");
      let isDouble = token.includes("2");
      
      let finalInverted = originalInverted !== mappedInverted;
      let suffix = isDouble ? '2' : (finalInverted ? "'" : "");
      return mappedBase + suffix;
    }
    
    // For M, E, S or other unsupported tokens, return as is (M,E,S usually not in CFOP cross)
    return token;
  }).join(' ');
};

const ABS_FACE_VECTORS = {
  U: [0, 1, 0],
  D: [0, -1, 0],
  F: [0, 0, 1],
  B: [0, 0, -1],
  R: [1, 0, 0],
  L: [-1, 0, 0],
};

const COLOR_TO_ABS_FACE = {
  white: 'U',
  yellow: 'D',
  green: 'F',
  blue: 'B',
  red: 'R',
  orange: 'L',
};

const PREFERRED_FRONT_BY_BOTTOM = {
  white: 'green',
  yellow: 'green',
  green: 'white',
  blue: 'white',
  red: 'white',
  orange: 'white',
};

const vectorKey = (vector) => vector.join(',');

const vectorByFace = Object.fromEntries(
  Object.entries(ABS_FACE_VECTORS).map(([face, vector]) => [vectorKey(vector), face])
);

const negateVector = ([x, y, z]) => [-x, -y, -z];

const crossVectors = ([ax, ay, az], [bx, by, bz]) => [
  ay * bz - az * by,
  az * bx - ax * bz,
  ax * by - ay * bx,
];

const sameVector = (a, b) => a[0] === b[0] && a[1] === b[1] && a[2] === b[2];

const invertMoveSuffix = (suffix = '') => {
  if (suffix.includes('2')) return '2';
  return suffix.includes("'") ? '' : "'";
};

const splitMoveToken = (token) => {
  const match = String(token).match(/^([A-Za-z])((?:w)?)(2|'|2'|'2)?$/);
  if (!match) return null;
  const [, face, wide = '', suffix = ''] = match;
  return { face, wide, suffix };
};

const sliceForReferenceVector = (vector) => {
  const sliceRefs = [
    { move: 'M', ref: ABS_FACE_VECTORS.L },
    { move: 'E', ref: ABS_FACE_VECTORS.D },
    { move: 'S', ref: ABS_FACE_VECTORS.F },
  ];
  for (const item of sliceRefs) {
    if (sameVector(vector, item.ref)) return { move: item.move, invert: false };
    if (sameVector(vector, negateVector(item.ref))) return { move: item.move, invert: true };
  }
  return null;
};

const rotationForAxisVector = (vector) => {
  const rotationRefs = [
    { move: 'x', ref: ABS_FACE_VECTORS.R },
    { move: 'y', ref: ABS_FACE_VECTORS.U },
    { move: 'z', ref: ABS_FACE_VECTORS.F },
  ];
  for (const item of rotationRefs) {
    if (sameVector(vector, item.ref)) return { move: item.move, invert: false };
    if (sameVector(vector, negateVector(item.ref))) return { move: item.move, invert: true };
  }
  return null;
};

export const translateRelativeFormulaToAbsoluteByBase = (formula, bottomColor = 'yellow') => {
  if (!formula) return '';
  const bottomFace = COLOR_TO_ABS_FACE[bottomColor] || COLOR_TO_ABS_FACE.yellow;
  const frontColor = PREFERRED_FRONT_BY_BOTTOM[bottomColor] || 'green';
  const frontFace = COLOR_TO_ABS_FACE[frontColor] || COLOR_TO_ABS_FACE.green;

  const relativeD = ABS_FACE_VECTORS[bottomFace];
  const relativeU = negateVector(relativeD);
  const relativeF = ABS_FACE_VECTORS[frontFace];
  const relativeB = negateVector(relativeF);
  const relativeR = crossVectors(relativeU, relativeF);
  const relativeL = negateVector(relativeR);

  const relativeFaces = {
    U: vectorByFace[vectorKey(relativeU)],
    D: vectorByFace[vectorKey(relativeD)],
    F: vectorByFace[vectorKey(relativeF)],
    B: vectorByFace[vectorKey(relativeB)],
    R: vectorByFace[vectorKey(relativeR)],
    L: vectorByFace[vectorKey(relativeL)],
  };

  const sliceReferences = {
    M: relativeL,
    E: relativeD,
    S: relativeF,
  };

  const rotationAxes = {
    x: relativeR,
    y: relativeU,
    z: relativeF,
  };

  return formula.trim().split(/\s+/).filter(Boolean).map((token) => {
    const parsed = splitMoveToken(token);
    if (!parsed) return token;

    const { face, wide, suffix } = parsed;
    const upperFace = face.toUpperCase();
    const isLower = face === face.toLowerCase();

    if (relativeFaces[upperFace]) {
      const mapped = relativeFaces[upperFace];
      const mappedFace = isLower ? mapped.toLowerCase() : mapped;
      return `${mappedFace}${wide}${suffix}`;
    }

    if (sliceReferences[upperFace]) {
      const mapped = sliceForReferenceVector(sliceReferences[upperFace]);
      if (!mapped) return token;
      return `${mapped.move}${mapped.invert ? invertMoveSuffix(suffix) : suffix}`;
    }

    if (rotationAxes[face]) {
      const mapped = rotationForAxisVector(rotationAxes[face]);
      if (!mapped) return token;
      return `${mapped.move}${mapped.invert ? invertMoveSuffix(suffix) : suffix}`;
    }

    return token;
  }).join(' ');
};

export const convertAbsoluteToRelativeFormula = (formula) => {
  if (!formula) return "";
  const tokens = formula.trim().split(/\s+/).filter(m => m);
  const result = [];
  
  // Track which physical face color is at which relative position of the 3D model.
  // Physical colors: U=Yellow, D=White, F=Green, B=Blue, L=Orange, R=Red.
  // In standard orientation:
  // - Yellow is at Top (U)
  // - White is at Bottom (D)
  // - Green is at Front (F)
  // - Blue is at Back (B)
  // - Orange is at Left (L)
  // - Red is at Right (R)
  let current = { U: 'U', D: 'D', F: 'F', B: 'B', L: 'L', R: 'R' };
  
  const rotMap = {
    "x":  () => {
      let temp = { ...current };
      for (const [absFace, rel] of Object.entries(temp)) {
        if (rel === 'U') current[absFace] = 'B';
        else if (rel === 'B') current[absFace] = 'D';
        else if (rel === 'D') current[absFace] = 'F';
        else if (rel === 'F') current[absFace] = 'U';
      }
    },
    "x'": () => {
      let temp = { ...current };
      for (const [absFace, rel] of Object.entries(temp)) {
        if (rel === 'U') current[absFace] = 'F';
        else if (rel === 'F') current[absFace] = 'D';
        else if (rel === 'D') current[absFace] = 'B';
        else if (rel === 'B') current[absFace] = 'U';
      }
    },
    "x2": () => {
      let temp = { ...current };
      for (const [absFace, rel] of Object.entries(temp)) {
        if (rel === 'U') current[absFace] = 'D';
        else if (rel === 'D') current[absFace] = 'U';
        else if (rel === 'F') current[absFace] = 'B';
        else if (rel === 'B') current[absFace] = 'F';
      }
    },
    "y":  () => {
      let temp = { ...current };
      for (const [absFace, rel] of Object.entries(temp)) {
        if (rel === 'F') current[absFace] = 'L';
        else if (rel === 'L') current[absFace] = 'B';
        else if (rel === 'B') current[absFace] = 'R';
        else if (rel === 'R') current[absFace] = 'F';
      }
    },
    "y'": () => {
      let temp = { ...current };
      for (const [absFace, rel] of Object.entries(temp)) {
        if (rel === 'F') current[absFace] = 'R';
        else if (rel === 'R') current[absFace] = 'B';
        else if (rel === 'B') current[absFace] = 'L';
        else if (rel === 'L') current[absFace] = 'F';
      }
    },
    "y2": () => {
      let temp = { ...current };
      for (const [absFace, rel] of Object.entries(temp)) {
        if (rel === 'F') current[absFace] = 'B';
        else if (rel === 'B') current[absFace] = 'F';
        else if (rel === 'L') current[absFace] = 'R';
        else if (rel === 'R') current[absFace] = 'L';
      }
    },
    "z":  () => {
      let temp = { ...current };
      for (const [absFace, rel] of Object.entries(temp)) {
        if (rel === 'U') current[absFace] = 'R';
        else if (rel === 'R') current[absFace] = 'D';
        else if (rel === 'D') current[absFace] = 'L';
        else if (rel === 'L') current[absFace] = 'U';
      }
    },
    "z'": () => {
      let temp = { ...current };
      for (const [absFace, rel] of Object.entries(temp)) {
        if (rel === 'U') current[absFace] = 'L';
        else if (rel === 'L') current[absFace] = 'D';
        else if (rel === 'D') current[absFace] = 'R';
        else if (rel === 'R') current[absFace] = 'U';
      }
    },
    "z2": () => {
      let temp = { ...current };
      for (const [absFace, rel] of Object.entries(temp)) {
        if (rel === 'U') current[absFace] = 'D';
        else if (rel === 'D') current[absFace] = 'U';
        else if (rel === 'L') current[absFace] = 'R';
        else if (rel === 'R') current[absFace] = 'L';
      }
    }
  };
  
  for (let token of tokens) {
    let move = token.replace(/[’‘´`]/g, "'");
    
    if (rotMap[move]) {
      rotMap[move]();
      result.push(move);
    } else {
      let face = move[0];
      let rest = move.substring(1);
      
      if (move.length > 1 && move[1] === 'w') {
        face = move.substring(0, 2);
        rest = move.substring(2);
      }
      
      const singleFace = face[0].toUpperCase();
      const isWide = face.length > 1 && face[1] === 'w';
      const relativeFace = current[singleFace];
      
      if (relativeFace) {
        let mappedMove = isWide ? (relativeFace + 'w') : relativeFace;
        if (face[0] === face[0].toLowerCase()) {
          mappedMove = mappedMove.toLowerCase();
        }
        result.push(mappedMove + rest);
      } else {
        result.push(token);
      }
    }
  }
  
  return result.join(' ');
};


export const COLORS = {
  U: '#ffffff', // White (Up)
  D: '#ffd500', // Yellow (Down)
  F: '#009e60', // Green (Front)
  B: '#0051ba', // Blue (Back)
  R: '#c41e3a', // Red (Right)
  L: '#ff5800', // Orange (Left)
  CORE: '#222222', // Inside black plastic
};

export const FACE_TO_COORD = {
  'U': [0, 1, 0],
  'D': [0, -1, 0],
  'F': [0, 0, 1],
  'B': [0, 0, -1],
  'R': [1, 0, 0],
  'L': [-1, 0, 0]
};

export const getPieceInitialPos = (logicalSlot, basis) => {
  let pos = [0, 0, 0];
  for (let i = 0; i < logicalSlot.length; i++) {
    const logicalFace = logicalSlot[i];
    let stdFace = logicalFace;
    if (basis && basis[logicalFace]) {
      const match = basis[logicalFace].match(/\((.*?)\)/);
      if (match) stdFace = match[1];
    }
    const offset = FACE_TO_COORD[stdFace];
    if (offset) {
      pos[0] += offset[0];
      pos[1] += offset[1];
      pos[2] += offset[2];
    }
  }
  return pos;
};

const getAnalysisStageAt = (analysisData, tokenIndex) => {
  if (!analysisData) return null;
  const timelinePoint = Array.isArray(analysisData.timeline)
    ? analysisData.timeline.find(point => Number(point.token_index) === tokenIndex)
    : null;
  const snapshotPoint = Array.isArray(analysisData.snapshots) ? analysisData.snapshots[tokenIndex] : null;
  const stage = timelinePoint?.stage || snapshotPoint?.phase || null;
  if (stage === 'Solved') return 'P';
  if (stage === 'O/P') return 'O';
  return stage;
};

export const createInitialState = () => {
  const cubies = [];
  let id = 0;
  for (let x = -1; x <= 1; x++) {
    for (let y = -1; y <= 1; y++) {
      for (let z = -1; z <= 1; z++) {
        cubies.push({
          id: id++,
          position: [x, y, z], 
          quaternion: [0, 0, 0, 1], 
          initialPos: [x, y, z],
        });
      }
    }
  }
  return cubies;
};

const IDENTITY_QUATERNION = [0, 0, 0, 1];

const isFiniteVector = (value, length) => (
  Array.isArray(value) &&
  value.length >= length &&
  value.slice(0, length).every(item => Number.isFinite(Number(item)))
);

const normalizeVector3 = (value) => value.slice(0, 3).map(item => Number(item));
const normalizeQuaternion = (value) => value.slice(0, 4).map(item => Number(item));

export const normalizeCubie = (cubie, index = 0) => {
  if (!cubie || !isFiniteVector(cubie.position, 3) || !isFiniteVector(cubie.initialPos, 3)) {
    return null;
  }

  return {
    ...cubie,
    id: cubie.id ?? index,
    position: normalizeVector3(cubie.position),
    initialPos: normalizeVector3(cubie.initialPos),
    quaternion: isFiniteVector(cubie.quaternion, 4)
      ? normalizeQuaternion(cubie.quaternion)
      : [...IDENTITY_QUATERNION],
  };
};

export const normalizeCubieState = (state) => {
  if (!Array.isArray(state)) return [];
  return state.map((cubie, index) => normalizeCubie(cubie, index)).filter(Boolean);
};

export const invertSequence = (formula) => {
  const moves = formula.trim().split(/\s+/).filter(m => m.length > 0);
  return moves.reverse().map(move => {
    if (move.endsWith("'")) return move[0];
    if (move.endsWith("2")) return move;
    return move + "'";
  }).join(' ');
};

export const optimizeFormula = (formula) => {
  const moves = formula.trim().split(/\s+/).filter(m => m.length > 0);
  const stack = [];

  const getFaceAndAmount = (m) => {
    if (!m) return { face: '', amt: 0 };
    const face = m.replace(/['2]/g, '');
    let amt = 1;
    if (m.endsWith("'")) amt = -1;
    else if (m.endsWith("2")) amt = 2;
    return { face, amt };
  };

  const getMoveStr = (face, amt) => {
    let modAmt = ((amt % 4) + 4) % 4;
    if (modAmt === 0) return null;
    if (modAmt === 1) return face;
    if (modAmt === 2) return face + "2";
    if (modAmt === 3) return face + "'";
  };

  for (const move of moves) {
    if (stack.length === 0) {
      stack.push(move);
      continue;
    }
    
    const topMove = stack[stack.length - 1];
    const topParts = getFaceAndAmount(topMove);
    const currParts = getFaceAndAmount(move);

    if (topParts.face === currParts.face && topParts.face !== '') {
      stack.pop();
      const combined = getMoveStr(topParts.face, topParts.amt + currParts.amt);
      if (combined) {
        stack.push(combined);
      }
    } else {
      stack.push(move);
    }
  }

  return stack.join(" ");
};

export const applyMove = (state, move, step0CenterPos = null, baseColor = 'white') => {
  const safeState = normalizeCubieState(state);
  if (!move || move === 'Start') return safeState;
  if (safeState.length === 0) return safeState;

  let face = move[0];
  let remainder = move.slice(1);
  let isWide = false;

  if (remainder.startsWith('w')) {
    isWide = true;
    remainder = remainder.slice(1);
  }

  // standard lowercase is also wide
  if (face >= 'a' && face <= 'z' && face !== 'x' && face !== 'y' && face !== 'z') {
    isWide = true;
  }

  let logicalFace = face;
  if (isWide && face >= 'A' && face <= 'Z') {
    logicalFace = face.toLowerCase();
  }

  let turns = 1;
  if (remainder.includes("'")) turns = -1;
  if (remainder.includes("2")) turns *= 2;

  const LOGICAL_CENTER_MAP = {
    'R': [1, 0, 0], 'r': [1, 0, 0], 'x': [1, 0, 0],
    'L': [-1, 0, 0], 'l': [-1, 0, 0], 'M': [-1, 0, 0],
    'U': [0, 1, 0], 'u': [0, 1, 0], 'y': [0, 1, 0],
    'D': [0, -1, 0], 'd': [0, -1, 0], 'E': [0, -1, 0],
    'F': [0, 0, 1], 'f': [0, 0, 1], 'S': [0, 0, 1], 'z': [0, 0, 1],
    'B': [0, 0, -1], 'b': [0, 0, -1]
  };

  const targetInitPos = LOGICAL_CENTER_MAP[logicalFace];
  if (!targetInitPos) return state;

  // Find the center cubie in the current state
  const centerCubie = safeState.find(c => 
    c.initialPos[0] === targetInitPos[0] &&
    c.initialPos[1] === targetInitPos[1] &&
    c.initialPos[2] === targetInitPos[2]
  );

  if (!centerCubie) return state;

  const [cx, cy, cz] = centerCubie.position;
  
  let axis = 'x';
  if (Math.abs(cy) === 1) axis = 'y';
  if (Math.abs(cz) === 1) axis = 'z';

  const dir = -(cx + cy + cz);

  let layers = [];
  const layerVal = cx + cy + cz;

  let actualTurns = turns;
  let useMethod2 = false;

  if (['R', 'L', 'U', 'D', 'F', 'B'].includes(face) && !isWide && step0CenterPos) {
    const baseInitPos = CENTER_INITIAL_POSITIONS[baseColor] || [0, 1, 0];
    const baseCenterCubie = safeState.find(c =>
      c.initialPos[0] === baseInitPos[0] &&
      c.initialPos[1] === baseInitPos[1] &&
      c.initialPos[2] === baseInitPos[2]
    );
    if (baseCenterCubie) {
      const baseCenterPos = baseCenterCubie.position;
      const isAlreadyAtStep0 = baseCenterPos[0] === step0CenterPos[0] &&
                               baseCenterPos[1] === step0CenterPos[1] &&
                               baseCenterPos[2] === step0CenterPos[2];

      if (!isAlreadyAtStep0) {
        // Method 2 would rotate layers [0, -layerVal] by -turns
        const testAxisVec = new THREE.Vector3(
          axis === 'x' ? 1 : 0,
          axis === 'y' ? 1 : 0,
          axis === 'z' ? 1 : 0
        );
        const testDir = (-turns) > 0 ? dir : -dir;
        const testAngle = testDir * (Math.PI / 2) * Math.abs(-turns);
        const method2Quat = new THREE.Quaternion().setFromAxisAngle(testAxisVec, testAngle);

        const posAxisValue = axis === 'x' ? baseCenterPos[0] : axis === 'y' ? baseCenterPos[1] : baseCenterPos[2];
        const roundedVal = Math.round(posAxisValue);

        // Check if base center is in the layers rotated by Method 2
        if (roundedVal === 0 || roundedVal === -layerVal) {
          const testPos = new THREE.Vector3(baseCenterPos[0], baseCenterPos[1], baseCenterPos[2]);
          testPos.applyQuaternion(method2Quat);
          const newPos = [Math.round(testPos.x), Math.round(testPos.y), Math.round(testPos.z)];

          if (newPos[0] === step0CenterPos[0] &&
              newPos[1] === step0CenterPos[1] &&
              newPos[2] === step0CenterPos[2]) {
            useMethod2 = true;
          }
        }
      }
    }
  }

  if (['R', 'L', 'U', 'D', 'F', 'B'].includes(face) && !isWide) {
    if (useMethod2) {
      layers = [0, -layerVal];
      actualTurns = -turns;
    } else {
      layers = [layerVal];
    }
  } else if (isWide) {
    layers = [layerVal, 0];
  } else if (['M', 'E', 'S'].includes(face)) {
    layers = [0];
    actualTurns = turns;
  } else if (['x', 'y', 'z'].includes(face)) {
    layers = [1, 0, -1];
  }

  const newState = safeState.map(cubie => ({
    ...cubie,
    position: [...cubie.position],
    quaternion: [...cubie.quaternion]
  }));

  const axisVec = new THREE.Vector3(
    axis === 'x' ? 1 : 0,
    axis === 'y' ? 1 : 0,
    axis === 'z' ? 1 : 0
  );

  const actualDir = actualTurns > 0 ? dir : -dir;
  const angle = actualDir * (Math.PI / 2) * Math.abs(actualTurns);

  const moveQuat = new THREE.Quaternion();
  moveQuat.setFromAxisAngle(axisVec, angle);

  for (let i = 0; i < newState.length; i++) {
    const cubie = newState[i];
    const posAxisValue = axis === 'x' ? cubie.position[0] : axis === 'y' ? cubie.position[1] : cubie.position[2];
    
    if (layers.includes(Math.round(posAxisValue))) {
      const pos = new THREE.Vector3(cubie.position[0], cubie.position[1], cubie.position[2]);
      pos.applyQuaternion(moveQuat);
      cubie.position = [Math.round(pos.x), Math.round(pos.y), Math.round(pos.z)];

      const currentQuat = new THREE.Quaternion().fromArray(cubie.quaternion);
      cubie.quaternion = moveQuat.clone().multiply(currentQuat).toArray();
    }
  }

  return newState;
};

const isPieceSolved = (piece) => {
  const safePiece = normalizeCubie(piece);
  if (!safePiece) return false;

  const dx = Math.abs(safePiece.position[0] - safePiece.initialPos[0]);
  const dy = Math.abs(safePiece.position[1] - safePiece.initialPos[1]);
  const dz = Math.abs(safePiece.position[2] - safePiece.initialPos[2]);
  if (dx > 0.1 || dy > 0.1 || dz > 0.1) return false;

  const nonZeroInitialAxes = safePiece.initialPos.filter(v => Math.abs(v) > 0.1).length;
  if (nonZeroInitialAxes <= 1) return true;

  const q = new THREE.Quaternion(...safePiece.quaternion);
  const vx = new THREE.Vector3(1, 0, 0).applyQuaternion(q);
  const vy = new THREE.Vector3(0, 1, 0).applyQuaternion(q);
  const vz = new THREE.Vector3(0, 0, 1).applyQuaternion(q);
  
  return Math.abs(vx.x - 1) < 0.1 && Math.abs(vy.y - 1) < 0.1 && Math.abs(vz.z - 1) < 0.1;
};

export const isCubeSolved = (state) => {
  const safeState = normalizeCubieState(state);
  if (safeState.length === 0) return false;
  return safeState.every(isPieceSolved);
};

export const getCFOPPhaseForState = (state, baseColor = 'white', fallbackLastLayerPhase = 'O') => {
  state = normalizeCubieState(state);
  if (state.length === 0) return 'Init';
  if (isCubeSolved(state)) return 'Solved';

  const findPiece = (x, y, z) => state.find(p => p.initialPos[0] === x && p.initialPos[1] === y && p.initialPos[2] === z);
  const baseInitPos = CENTER_INITIAL_POSITIONS[baseColor] || [0, 1, 0];
  const axisIdx = baseInitPos[0] !== 0 ? 0 : (baseInitPos[1] !== 0 ? 1 : 2);
  const baseVal = baseInitPos[axisIdx];
  const otherAxes = [0, 1, 2].filter(i => i !== axisIdx);

  const crossEdgesPos = [];
  otherAxes.forEach((ax, idx) => {
    const nextAx = otherAxes[1 - idx];
    [1, -1].forEach(val => {
      const pos = [0, 0, 0];
      pos[axisIdx] = baseVal;
      pos[ax] = val;
      pos[nextAx] = 0;
      crossEdgesPos.push(pos);
    });
  });

  const crossDone = crossEdgesPos.every(pos => {
    const piece = findPiece(...pos);
    return piece && isPieceSolved(piece);
  });
  if (!crossDone) return 'C';

  const f2lDone = [1, -1].every(v1 => [1, -1].every(v2 => {
    const corner = [0, 0, 0];
    corner[axisIdx] = baseVal;
    corner[otherAxes[0]] = v1;
    corner[otherAxes[1]] = v2;

    const edge = [0, 0, 0];
    edge[axisIdx] = 0;
    edge[otherAxes[0]] = v1;
    edge[otherAxes[1]] = v2;

    const cornerPiece = findPiece(...corner);
    const edgePiece = findPiece(...edge);
    return cornerPiece && edgePiece && isPieceSolved(cornerPiece) && isPieceSolved(edgePiece);
  }));
  if (!f2lDone) return 'F';

  return fallbackLastLayerPhase === 'P' ? 'P' : 'O';
};
const OPPOSITE_COLOR = {
  white: 'yellow',
  yellow: 'white',
  green: 'blue',
  blue: 'green',
  red: 'orange',
  orange: 'red'
};

const getSortedF2LGoals = (analysisData) => {
  const f2lGoals = analysisData?.f2l_goals ? Object.values(analysisData.f2l_goals) : [];
  return f2lGoals
    .filter(g => g?.completed_at && Number.isFinite(Number(g.completed_at.token_index)))
    .sort((a, b) => Number(a.completed_at.token_index) - Number(b.completed_at.token_index));
};

const getF2LGoalPositions = (goal, basis) => ({
  cornerPos: getPieceInitialPos(goal?.slot, basis),
  edgePos: getPieceInitialPos(goal?.edge_slot, basis),
});

export const getTeachingFocus = (analysisData, tokenIndex) => {
  const analysisStage = getAnalysisStageAt(analysisData, tokenIndex);
  if (analysisStage !== 'F') return null;

  const f2lGoals = getSortedF2LGoals(analysisData);
  const activeIndex = f2lGoals.findIndex(g => Number(g.completed_at.token_index) > tokenIndex);
  if (activeIndex < 0) return null;

  const activeGoal = f2lGoals[activeIndex];
  const nextGoal = f2lGoals[activeIndex + 1] || null;
  const { cornerPos, edgePos } = getF2LGoalPositions(activeGoal, analysisData?.basis);
  const movesUntilComplete = Number(activeGoal.completed_at.token_index) - tokenIndex;

  return {
    type: 'f2l-slot',
    key: `f2l:${activeGoal.slot || ''}:${activeGoal.edge_slot || ''}`,
    slot: activeGoal.slot || '',
    edgeSlot: activeGoal.edge_slot || '',
    targetPosition: cornerPos || edgePos || null,
    movesUntilComplete,
    nextKey: nextGoal ? `f2l:${nextGoal.slot || ''}:${nextGoal.edge_slot || ''}` : '',
  };
};

export const getActivePieceIds = (state, baseColor = 'white') => {
  state = normalizeCubieState(state);
  const findPiece = (x, y, z) => state.find(p => p.initialPos[0] === x && p.initialPos[1] === y && p.initialPos[2] === z);

  const baseInitPos = CENTER_INITIAL_POSITIONS[baseColor] || [0, 1, 0];
  const axisIdx = baseInitPos[0] !== 0 ? 0 : (baseInitPos[1] !== 0 ? 1 : 2);
  const baseVal = baseInitPos[axisIdx];
  const otherAxes = [0, 1, 2].filter(i => i !== axisIdx);

  // 1. Cross Check
  const crossEdgesPos = [];
  otherAxes.forEach((ax, idx) => {
    const nextAx = otherAxes[1 - idx];
    [1, -1].forEach(val => {
      const pos = [0, 0, 0];
      pos[axisIdx] = baseVal;
      pos[ax] = val;
      pos[nextAx] = 0;
      crossEdgesPos.push(pos);
    });
  });

  const unsolvedCross = crossEdgesPos.map(pos => findPiece(...pos)).filter(p => p && !isPieceSolved(p));
  if (unsolvedCross.length > 0) {
    return unsolvedCross.map(p => p.id);
  }

  // 2. F2L Check
  const f2lPairsPos = [];
  [1, -1].forEach(v1 => {
    [1, -1].forEach(v2 => {
      const corner = [0, 0, 0];
      corner[axisIdx] = baseVal;
      corner[otherAxes[0]] = v1;
      corner[otherAxes[1]] = v2;
      
      const edge = [0, 0, 0];
      edge[axisIdx] = 0;
      edge[otherAxes[0]] = v1;
      edge[otherAxes[1]] = v2;
      
      f2lPairsPos.push({ corner, edge });
    });
  });

  for (const pair of f2lPairsPos) {
    const corner = findPiece(...pair.corner);
    const edge = findPiece(...pair.edge);
    if (corner && edge && (!isPieceSolved(corner) || !isPieceSolved(edge))) {
      return [corner.id, edge.id];
    }
  }

  // 3. OLL / PLL Check (Last Layer)
  const topPieces = state.filter(p => p.initialPos[axisIdx] === -baseVal);
  const unsolvedTop = topPieces.filter(p => !isPieceSolved(p));
  if (unsolvedTop.length > 0) {
    return unsolvedTop.map(p => p.id);
  }

  return [];
};

export const computePieceLevels = (analysisData, tokenIndex, totalMoves, activePieceIds, currentState, baseColor = 'white') => {
  currentState = normalizeCubieState(currentState);
  const levels = {};
  for(let x=-1; x<=1; x++) {
    for(let y=-1; y<=1; y++) {
      for(let z=-1; z<=1; z++) {
        levels[`${x},${y},${z}`] = 3;
      }
    }
  }

  const centerPos = [[1,0,0], [-1,0,0], [0,1,0], [0,-1,0], [0,0,1], [0,0,-1], [0,0,0]];
  centerPos.forEach(p => levels[p.join(',')] = 2);

  // At the end of the playback, completely turn off all highlights
  if (totalMoves !== undefined && tokenIndex >= totalMoves) {
    Object.keys(levels).forEach(k => levels[k] = 2);
    return levels;
  }

  if (!analysisData || !analysisData.cross_goals) {
    if (currentState && activePieceIds) {
      currentState.forEach(cubie => {
        const key = cubie.initialPos.join(',');
        if (levels[key] === 2) return;
        if (activePieceIds.includes(cubie.id)) {
          levels[key] = 1;
        } else {
          levels[key] = 3;
        }
      });
    } else {
      Object.keys(levels).forEach(k => levels[k] = 2);
    }
    return levels;
  }

  const crossGoals = Object.values(analysisData.cross_goals);
  const f2lGoals = getSortedF2LGoals(analysisData);
  
  const maxCrossToken = crossGoals.length > 0 ? Math.max(...crossGoals.map(g => g.completed_at.token_index)) : -1;
  const maxF2lToken = f2lGoals.length > 0 ? Math.max(...f2lGoals.map(g => g.completed_at.token_index)) : -1;
  const analysisStage = getAnalysisStageAt(analysisData, tokenIndex);

  if ((analysisStage && analysisStage === 'C') || (!analysisStage && tokenIndex <= maxCrossToken)) {
    crossGoals.forEach(g => {
      const pos = getPieceInitialPos(g.slot, analysisData.basis);
      if (pos) {
        if (tokenIndex < g.completed_at.token_index) {
          levels[pos.join(',')] = 1; 
        } else {
          levels[pos.join(',')] = 2; 
        }
      }
    });
  } else if ((analysisStage && analysisStage === 'F') || (!analysisStage && tokenIndex <= maxF2lToken)) {
    crossGoals.forEach(g => {
      const pos = getPieceInitialPos(g.slot, analysisData.basis);
      if (pos) levels[pos.join(',')] = 2;
    });

    const uncompletedF2L = f2lGoals.filter(g => Number(g.completed_at.token_index) > tokenIndex);
    const activeF2L = uncompletedF2L.length > 0 ? uncompletedF2L[0] : null;
    const nextF2L = uncompletedF2L.length > 1 ? uncompletedF2L[1] : null;
    const shouldPreviewNextF2L = activeF2L
      ? Number(activeF2L.completed_at.token_index) - tokenIndex <= 3
      : false;

    f2lGoals.forEach(g => {
      const { cornerPos, edgePos } = getF2LGoalPositions(g, analysisData.basis);
      
      if (Number(g.completed_at.token_index) <= tokenIndex) {
        if (cornerPos) levels[cornerPos.join(',')] = 2;
        if (edgePos) levels[edgePos.join(',')] = 2;
      } else if (g === activeF2L) {
        if (cornerPos) levels[cornerPos.join(',')] = 1;
        if (edgePos) levels[edgePos.join(',')] = 1;
      } else if (shouldPreviewNextF2L && g === nextF2L) {
        if (cornerPos) levels[cornerPos.join(',')] = 4;
        if (edgePos) levels[edgePos.join(',')] = 4;
      } else {
        if (cornerPos) levels[cornerPos.join(',')] = 3;
        if (edgePos) levels[edgePos.join(',')] = 3;
      }
    });
  } else {
    // Dynamic Last Layer (OP phase) Highlight
    const currentBaseColor = baseColor || (analysisData && (analysisData.base_color || (analysisData.auto_detection && analysisData.auto_detection.bottom_color))) || 'white';
    const baseInitPos = CENTER_INITIAL_POSITIONS[currentBaseColor] || [0, 1, 0];
    const axisIdx = baseInitPos[0] !== 0 ? 0 : (baseInitPos[1] !== 0 ? 1 : 2);
    const baseVal = baseInitPos[axisIdx];

    Object.keys(levels).forEach(k => {
      const parts = k.split(',').map(Number);
      if (parts[axisIdx] === -baseVal) {
        levels[k] = 1; // Highlight the last layer (opposite of base color)
      } else {
        levels[k] = 2; // Normal display for solved bottom and middle layers
      }
    });
  }
  return levels;
};

export const parseFormulaToSnapshots = async (initialState, formula, backendAnalysisData = null, options = {}) => {
  initialState = normalizeCubieState(initialState);
  const moves = formula.trim().split(/\s+/).filter(m => m.length > 0);
  
  // Fetch from the actual user CFOP backend at port 5057
  let analysisData = backendAnalysisData;
  if (!analysisData && !options.skipBackendAnalysis) {
    try {
      const res = await fetch(`${getSolverApiBase()}/api/analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ formula, base: 'auto' })
      });
      if (res.ok) {
        const data = await res.json();
        if (data.selected) {
          analysisData = data.selected;
        }
      }
    } catch (err) {
      console.warn("Python Backend not available. Falling back to local heuristic.", err);
    }
  }

  const backendBaseColor = analysisData && (analysisData.base_color || (analysisData.auto_detection && analysisData.auto_detection.bottom_color));
  let detectedColor = null;
  try {
    detectedColor = detectCrossFace([{ state: initialState }]);
  } catch (e) {
    console.warn(e);
  }
  const finalBaseColor = backendBaseColor || detectedColor || 'white';

  const baseInitPos = CENTER_INITIAL_POSITIONS[finalBaseColor] || [0, 1, 0];
  const step0CenterCubie = initialState.find(c =>
    c.initialPos[0] === baseInitPos[0] &&
    c.initialPos[1] === baseInitPos[1] &&
    c.initialPos[2] === baseInitPos[2]
  );
  const step0CenterPos = step0CenterCubie ? step0CenterCubie.position : baseInitPos;

  let initialCoachReview = null;
  if (analysisData && analysisData.coach && analysisData.coach.benefit_reviews) {
    initialCoachReview = analysisData.coach.benefit_reviews.find(r => r.token_index === 0) || null;
  }

  const snapshots = [{
    state: initialState,
    move: 'Start',
    phase: getAnalysisStageAt(analysisData, 0)
      || (options.skipBackendAnalysis ? getCFOPPhaseForState(initialState, finalBaseColor) : 'Init'),
    activePieceIds: getActivePieceIds(initialState, finalBaseColor),
    pieceLevels: computePieceLevels(analysisData, 0, moves.length, getActivePieceIds(initialState, finalBaseColor), initialState, finalBaseColor),
    viewFocus: getTeachingFocus(analysisData, 0),
    flashPieces: [],
    coachReview: initialCoachReview
  }];
  
  let currentState = initialState;
  
  moves.forEach((move, index) => {
    currentState = applyMove(currentState, move, step0CenterPos, finalBaseColor);
    
    let phaseText = 'C';
    let activeIds = [];
    let flashIds = [];

    const backendPhase = getAnalysisStageAt(analysisData, index + 1);
    if (backendPhase) {
      phaseText = backendPhase;
    } else if (options.skipBackendAnalysis) {
      phaseText = getCFOPPhaseForState(currentState, finalBaseColor);
    } else {
      if (index > moves.length * 0.25) phaseText = 'F';
      if (index > moves.length * 0.6) phaseText = 'O';
      if (index > moves.length * 0.8) phaseText = 'P';
    }
    
    // We compute active piece IDs via frontend fallback for now since backend doesn't explicitly expose activePieceIds
    // if not provided by backend. In a real scenario, backend should return this array.
    activeIds = getActivePieceIds(currentState, finalBaseColor);

    let currentCoachReview = null;
    if (analysisData && analysisData.coach && analysisData.coach.benefit_reviews) {
      currentCoachReview = analysisData.coach.benefit_reviews.find(r => r.token_index === index + 1) || null;
    }

    const currentSnapshotObj = {
      state: currentState,
      move: move,
      phase: phaseText,
      activePieceIds: activeIds,
      pieceLevels: computePieceLevels(analysisData, index + 1, moves.length, activeIds, currentState, finalBaseColor),
      viewFocus: getTeachingFocus(analysisData, index + 1),
      flashPieces: flashIds,
      isOptimal: true,
      coachReview: currentCoachReview
    };

    let branchData = null;
    if (analysisData && Array.isArray(analysisData.playback_branches)) {
      const branch = analysisData.playback_branches.find(b => b.start_token_index === index + 1);
      if (branch) {
        const unrolledReplacement = unrollDoubleMoves(branch.replacement_formula || "");
        const unrolledOriginal = unrollDoubleMoves(branch.original_formula || "");
        
        const branchMovesArr = unrolledReplacement ? unrolledReplacement.split(' ').filter(m => m) : [];
        const originalMovesCount = unrolledOriginal ? unrolledOriginal.split(' ').filter(m => m).length : 0;
        const savedMoves = originalMovesCount - branchMovesArr.length;

        const branchFullSnapshots = [...snapshots, currentSnapshotObj];
        let tempState = currentState;
        for (const bMove of branchMovesArr) {
          tempState = applyMove(tempState, bMove, step0CenterPos, finalBaseColor);
          branchFullSnapshots.push({ state: tempState, move: bMove, phase: 'P' });
        }
        
        branchData = {
          moves: branchMovesArr,
          formula: moves.slice(0, index + 1).join(" ") + " " + unrolledReplacement,
          fullSnapshots: branchFullSnapshots,
          savedMoves: savedMoves
        };
      }
    } else if (index > 0 && index % 4 === 0 && !analysisData) {
      // Simulate finding a branch opportunity (e.g. alternative F2L insert)
      const branchMovesArr = ["U'", "F'"];
      const branchFullSnapshots = [...snapshots, currentSnapshotObj];
      let tempState = currentState;
      for (const bMove of branchMovesArr) {
        tempState = applyMove(tempState, bMove, step0CenterPos, finalBaseColor);
        branchFullSnapshots.push({ state: tempState, move: bMove, phase: 'P' });
      }

      branchData = {
        moves: branchMovesArr,
        formula: moves.slice(0, index + 1).join(" ") + " U' F'",
        fullSnapshots: branchFullSnapshots,
        savedMoves: 1
      };
    }

    snapshots.push({
      ...currentSnapshotObj,
      branch: branchData
    });
  });

  return snapshots;
};

const FACES = [
  { name: 'F', normal: new THREE.Vector3(0, 0, 1) },
  { name: 'R', normal: new THREE.Vector3(1, 0, 0) },
  { name: 'U', normal: new THREE.Vector3(0, 1, 0) },
  { name: 'D', normal: new THREE.Vector3(0, -1, 0) },
  { name: 'L', normal: new THREE.Vector3(-1, 0, 0) },
  { name: 'B', normal: new THREE.Vector3(0, 0, -1) },
];

const getFaceletCharacter = (cubies, absX, absY, absZ, faceNormal) => {
  const cubie = cubies.find(c => 
    c &&
    isFiniteVector(c.position, 3) &&
    isFiniteVector(c.initialPos, 3) &&
    Math.abs(c.position[0] - absX) < 0.1 && 
    Math.abs(c.position[1] - absY) < 0.1 && 
    Math.abs(c.position[2] - absZ) < 0.1
  );
  if (!cubie) return null;

  const quat = new THREE.Quaternion(...cubie.quaternion);
  const invQuat = quat.clone().invert();
  const localNormal = faceNormal.clone().applyQuaternion(invQuat);
  
  for (let face of FACES) {
    if (localNormal.distanceTo(face.normal) < 0.1) {
      const expectedVal = face.normal.x !== 0 ? face.normal.x : (face.normal.y !== 0 ? face.normal.y : face.normal.z);
      const coordIdx = face.normal.x !== 0 ? 0 : (face.normal.y !== 0 ? 1 : 2);
      if (Math.abs(cubie.initialPos[coordIdx] - expectedVal) < 0.1) {
        return face.name.toLowerCase();
      }
    }
  }
  return null;
}

export const extractCFOPStateString = (cubies) => {
  cubies = normalizeCubieState(cubies);
  let state = '';
  // F
  for(let y=1; y>=-1; y--) {
    for(let x=-1; x<=1; x++) {
      state += getFaceletCharacter(cubies, x, y, 1, new THREE.Vector3(0,0,1));
    }
  }
  // R
  for(let y=1; y>=-1; y--) {
    for(let z=1; z>=-1; z--) {
      state += getFaceletCharacter(cubies, 1, y, z, new THREE.Vector3(1,0,0));
    }
  }
  // U: match the native CFOP facelet orientation (top face is rotated in model space).
  for(let x=1; x>=-1; x--) {
    for(let z=-1; z<=1; z++) {
      state += getFaceletCharacter(cubies, x, 1, z, new THREE.Vector3(0,1,0));
    }
  }
  // D
  for(let x=-1; x<=1; x++) {
    for(let z=-1; z<=1; z++) {
      state += getFaceletCharacter(cubies, x, -1, z, new THREE.Vector3(0,-1,0));
    }
  }
  // L
  for(let y=1; y>=-1; y--) {
    for(let z=-1; z<=1; z++) {
      state += getFaceletCharacter(cubies, -1, y, z, new THREE.Vector3(-1,0,0));
    }
  }
  // B
  for(let y=1; y>=-1; y--) {
    for(let x=1; x>=-1; x--) {
      state += getFaceletCharacter(cubies, x, y, -1, new THREE.Vector3(0,0,-1));
    }
  }
  return state;
};

const checkFaceCrossSolved = (state, edgeCoords) => {
  return edgeCoords.every(pos => {
    const piece = state.find(p => 
      p.initialPos[0] === pos[0] && 
      p.initialPos[1] === pos[1] && 
      p.initialPos[2] === pos[2]
    );
    return piece && isPieceSolved(piece);
  });
};

export const detectCrossFace = (snapshots) => {
  if (!snapshots || snapshots.length === 0) return null;

  const faceEdges = {
    white: [[0, 1, 1], [0, 1, -1], [1, 1, 0], [-1, 1, 0]],
    yellow: [[0, -1, 1], [0, -1, -1], [1, -1, 0], [-1, -1, 0]],
    green: [[0, 1, 1], [0, -1, 1], [1, 0, 1], [-1, 0, 1]],
    blue: [[0, 1, -1], [0, -1, -1], [1, 0, -1], [-1, 0, -1]],
    red: [[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1]],
    orange: [[-1, 1, 0], [-1, -1, 0], [-1, 0, 1], [-1, 0, -1]]
  };

  // Only check early snapshots for CFOP cross detection (first 15 steps)
  const maxSearchIndex = Math.min(15, snapshots.length - 1);
  for (let i = 0; i <= maxSearchIndex; i++) {
    const state = snapshots[i].state;
    for (const [color, coords] of Object.entries(faceEdges)) {
      if (checkFaceCrossSolved(state, coords)) {
        return color;
      }
    }
  }
  return null;
};

export const CENTER_INITIAL_POSITIONS = {
  white: [0, 1, 0],
  yellow: [0, -1, 0],
  green: [0, 0, 1],
  blue: [0, 0, -1],
  red: [1, 0, 0],
  orange: [-1, 0, 0]
};

export const unrollDoubleMoves = (formula) => {
  if (!formula) return "";
  return formula.trim().split(/\s+/).filter(m => m).map(token => {
    let normalized = token.replace(/[’‘´`]/g, "'");
    if (normalized.includes("2")) {
      let single = normalized.replace("2'", "'").replace("2", "");
      return single + " " + single;
    }
    return normalized;
  }).join(' ');
};
