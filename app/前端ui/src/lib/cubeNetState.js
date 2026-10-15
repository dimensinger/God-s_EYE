import * as THREE from 'three';
import { normalizeCubieState } from './cubeLogic.js';

export const CUBE_NET_VERSION = 'cube-net-v1';
export const CUBE_NET_FACE_ORDER = ['U', 'R', 'F', 'D', 'L', 'B'];
export const CUBE_NET_SOLVED =
  'WWWWWWWWWRRRRRRRRRGGGGGGGGGYYYYYYYYYOOOOOOOOOBBBBBBBBB';
export const CUBE_NET_SOLVED_CENTERS = 'WRGYOB';
const CUBE_NET_FACE_SIZE = 9;

const FACE_DEFS = {
  U: { normal: [0, 1, 0], color: 'W', axis: 1, layer: 1 },
  R: { normal: [1, 0, 0], color: 'R', axis: 0, layer: 1 },
  F: { normal: [0, 0, 1], color: 'G', axis: 2, layer: 1 },
  D: { normal: [0, -1, 0], color: 'Y', axis: 1, layer: -1 },
  L: { normal: [-1, 0, 0], color: 'O', axis: 0, layer: -1 },
  B: { normal: [0, 0, -1], color: 'B', axis: 2, layer: -1 },
};

const NORMAL_TO_FACE = FACE_DEFS;
const COLOR_TO_NATIVE = { W: 'u', R: 'r', G: 'f', Y: 'd', O: 'l', B: 'b' };
const MOVE_RE = /^([URFDLBMESxyzurfdlb])(?:w)?([2']?)$/;
const MOVE_REFERENCE_FACE = {
  R: 'R', L: 'L', U: 'U', D: 'D', F: 'F', B: 'B',
  r: 'R', l: 'L', u: 'U', d: 'D', f: 'F', b: 'B',
  M: 'L', E: 'D', S: 'F',
  x: 'R', y: 'U', z: 'F',
};

const axisVector = (axis) => {
  const vec = [0, 0, 0];
  vec[axis] = 1;
  return vec;
};

const rotateVec = (vec, axis, quarterTurns) => {
  let [x, y, z] = vec;
  const turns = ((quarterTurns % 4) + 4) % 4;
  for (let i = 0; i < turns; i += 1) {
    if (axis === 0) {
      [y, z] = [-z, y];
    } else if (axis === 1) {
      [x, z] = [z, -x];
    } else {
      [x, y] = [-y, x];
    }
  }
  return [x, y, z];
};

const faceFromNormal = (normal) => {
  for (const [face, def] of Object.entries(NORMAL_TO_FACE)) {
    if (def.normal.every((value, index) => value === normal[index])) return face;
  }
  return null;
};

const faceletIndex = (face, position) => {
  const [x, y, z] = position;
  let row = 0;
  let col = 0;

  switch (face) {
    case 'U':
      row = z + 1;
      col = x + 1;
      break;
    case 'R':
      row = 1 - y;
      col = 1 - z;
      break;
    case 'F':
      row = 1 - y;
      col = x + 1;
      break;
    case 'D':
      row = 1 - z;
      col = x + 1;
      break;
    case 'L':
      row = 1 - y;
      col = z + 1;
      break;
    case 'B':
      row = 1 - y;
      col = 1 - x;
      break;
    default:
      return -1;
  }

  return row * 3 + col;
};

const transformFace = (facelets, transformName) => {
  const transforms = {
    id: (r, c) => [r, c],
    rot90: (r, c) => [2 - c, r],
    rot270: (r, c) => [c, 2 - r],
  };
  const transform = transforms[transformName] || transforms.id;
  let out = '';
  for (let r = 0; r < 3; r += 1) {
    for (let c = 0; c < 3; c += 1) {
      const [rr, cc] = transform(r, c);
      out += facelets[rr * 3 + cc];
    }
  }
  return out;
};

const parseMove = (move) => {
  const normalized = String(move || '').replace(/[’‘´`]/g, "'").trim();
  const match = normalized.match(MOVE_RE);
  if (!match) return null;
  const [, face, suffix] = match;
  const amount = suffix === '2' ? 2 : (suffix === "'" ? -1 : 1);
  const isWide = /^[urfdlb]$/.test(face) || /w/.test(normalized);
  const referenceFace = MOVE_REFERENCE_FACE[face];
  if (!referenceFace) return null;
  return { face, referenceFace, amount, isWide };
};

export const makeSolvedCubeNetState = () => ({
  version: CUBE_NET_VERSION,
  faceOrder: [...CUBE_NET_FACE_ORDER],
  centerColor: {
    U: 'white',
    R: 'red',
    F: 'green',
    D: 'yellow',
    L: 'orange',
    B: 'blue',
  },
  stickers: Object.fromEntries(
    CUBE_NET_FACE_ORDER.map(face => [face, Array(9).fill(FACE_DEFS[face].color)])
  ),
});

export const exportCubeNetFacelet54 = (cubeNetState) =>
  CUBE_NET_FACE_ORDER.map(face => cubeNetState.stickers[face].join('')).join('');

export const getCubeNetCenterSignature = (facelet54) =>
  CUBE_NET_FACE_ORDER.map((_, index) => facelet54[index * 9 + 4]).join('');

export const hasSolvedCubeNetCenters = (facelet54) =>
  getCubeNetCenterSignature(facelet54) === CUBE_NET_SOLVED_CENTERS;

export const isCubeNetColorSolved = (facelet54) => {
  if (!facelet54 || facelet54.length !== CUBE_NET_FACE_ORDER.length * CUBE_NET_FACE_SIZE) {
    return false;
  }

  const centers = [];
  for (let faceIndex = 0; faceIndex < CUBE_NET_FACE_ORDER.length; faceIndex += 1) {
    const offset = faceIndex * CUBE_NET_FACE_SIZE;
    const face = facelet54.slice(offset, offset + CUBE_NET_FACE_SIZE);
    const center = face[4];
    if (!center || !face.split('').every(color => color === center)) {
      return false;
    }
    centers.push(center);
  }

  return new Set(centers).size === CUBE_NET_FACE_ORDER.length;
};

export const importCubeNetFacelet54 = (facelet54) => {
  const state = makeSolvedCubeNetState();
  CUBE_NET_FACE_ORDER.forEach((face, index) => {
    state.stickers[face] = facelet54.slice(index * 9, index * 9 + 9).split('');
  });
  return state;
};

const currentFaceForReference = (facelet54, referenceFace) => {
  const referenceColor = FACE_DEFS[referenceFace]?.color;
  if (!referenceColor) return null;
  for (let index = 0; index < CUBE_NET_FACE_ORDER.length; index += 1) {
    const face = CUBE_NET_FACE_ORDER[index];
    if (facelet54[index * 9 + 4] === referenceColor) return face;
  }
  return null;
};

export const cubeNetToNativeCfopStateString = (cubeNetStateOrFacelet54) => {
  const facelet54 = typeof cubeNetStateOrFacelet54 === 'string'
    ? cubeNetStateOrFacelet54
    : exportCubeNetFacelet54(cubeNetStateOrFacelet54);
  const faces = Object.fromEntries(
    CUBE_NET_FACE_ORDER.map((face, index) => [face, facelet54.slice(index * 9, index * 9 + 9)])
  );

  return [
    transformFace(faces.F, 'id'),
    transformFace(faces.R, 'id'),
    transformFace(faces.U, 'rot270'),
    transformFace(faces.D, 'rot90'),
    transformFace(faces.L, 'id'),
    transformFace(faces.B, 'id'),
  ].join('').replace(/[WRGYOB]/g, ch => COLOR_TO_NATIVE[ch] || ch);
};

export const cubiesToCubeNetState = (cubies) => {
  const cubeNetState = makeSolvedCubeNetState();
  cubeNetState.stickers = Object.fromEntries(
    CUBE_NET_FACE_ORDER.map(face => [face, Array(9).fill(null)])
  );

  for (const cubie of normalizeCubieState(cubies)) {
    const position = cubie.position.map(value => Math.round(value));
    const quat = new THREE.Quaternion(...cubie.quaternion);
    const invQuat = quat.clone().invert();

    for (const face of CUBE_NET_FACE_ORDER) {
      const faceNormal = new THREE.Vector3(...FACE_DEFS[face].normal);
      const localNormal = faceNormal.applyQuaternion(invQuat);
      const stickerFace = Object.entries(FACE_DEFS).find(([, def]) =>
        localNormal.distanceTo(new THREE.Vector3(...def.normal)) < 0.1
      )?.[0];

      if (!stickerFace) continue;
      const axis = FACE_DEFS[stickerFace].axis;
      const layer = FACE_DEFS[stickerFace].layer;
      if (Math.abs(cubie.initialPos[axis] - layer) > 0.1) continue;

      const index = faceletIndex(face, position);
      if (index >= 0) cubeNetState.stickers[face][index] = FACE_DEFS[stickerFace].color;
    }
  }

  return cubeNetState;
};

const faceletStickersFromState = (facelet54) => {
  const stickers = [];
  const cubeNetState = importCubeNetFacelet54(facelet54);
  for (const face of CUBE_NET_FACE_ORDER) {
    const normal = FACE_DEFS[face].normal;
    for (let index = 0; index < 9; index += 1) {
      const row = Math.floor(index / 3);
      const col = index % 3;
      let position;
      if (face === 'U') position = [col - 1, 1, row - 1];
      if (face === 'R') position = [1, 1 - row, 1 - col];
      if (face === 'F') position = [col - 1, 1 - row, 1];
      if (face === 'D') position = [col - 1, -1, 1 - row];
      if (face === 'L') position = [-1, 1 - row, col - 1];
      if (face === 'B') position = [1 - col, 1 - row, -1];
      stickers.push({ position, normal, color: cubeNetState.stickers[face][index] });
    }
  }
  return stickers;
};

const stateFromFaceletStickers = (stickers) => {
  const state = makeSolvedCubeNetState();
  state.stickers = Object.fromEntries(
    CUBE_NET_FACE_ORDER.map(face => [face, Array(9).fill(null)])
  );
  for (const sticker of stickers) {
    const face = faceFromNormal(sticker.normal);
    const index = faceletIndex(face, sticker.position);
    if (face && index >= 0) state.stickers[face][index] = sticker.color;
  }
  return exportCubeNetFacelet54(state);
};

export const applyMoveToCubeNetFacelet54 = (facelet54, move) => {
  const parsed = parseMove(move);
  if (!parsed) return null;

  const { face, referenceFace, amount, isWide } = parsed;
  const currentFace = currentFaceForReference(facelet54, referenceFace);
  const currentFaceDef = currentFace ? FACE_DEFS[currentFace] : null;
  if (!currentFaceDef) return null;

  const { axis, layer } = currentFaceDef;
  const direction = layer > 0 ? -1 : 1;
  const quarterTurns = direction * amount;
  let layers = [layer];

  if (isWide) {
    layers = [layer, 0];
  } else if (['M', 'E', 'S'].includes(face)) {
    layers = [0];
  } else if (['x', 'y', 'z'].includes(face)) {
    layers = [1, 0, -1];
  }

  const stickers = faceletStickersFromState(facelet54).map(sticker => {
    if (!layers.includes(sticker.position[axis])) return sticker;
    return {
      ...sticker,
      position: rotateVec(sticker.position, axis, quarterTurns),
      normal: rotateVec(sticker.normal, axis, quarterTurns),
    };
  });

  return stateFromFaceletStickers(stickers);
};

export const applyFormulaToCubeNetFacelet54 = (facelet54, formula) => {
  let current = facelet54;
  const moves = String(formula || '').trim().split(/\s+/).filter(Boolean);
  for (const move of moves) {
    const next = applyMoveToCubeNetFacelet54(current, move);
    if (!next) {
      return { ok: false, state: current, unsupportedMove: move };
    }
    current = next;
  }
  return { ok: true, state: current };
};

export const cubeNetFormulaSolves = (facelet54, formula) => {
  const result = applyFormulaToCubeNetFacelet54(facelet54, formula);
  return result.ok && isCubeNetColorSolved(result.state);
};

export const findCubeNetCenterRestoreFormula = (facelet54, options = {}) => {
  if (!facelet54 || facelet54.length !== 54) {
    return { ok: false, formula: '', state: facelet54 || '', reason: 'invalid-facelet54' };
  }
  if (hasSolvedCubeNetCenters(facelet54)) {
    return { ok: true, formula: '', state: facelet54, depth: 0 };
  }

  const moves = options.moves || ['M', "M'", 'M2', 'E', "E'", 'E2', 'S', "S'", 'S2'];
  const maxDepth = Math.max(0, options.maxDepth ?? 6);
  const queue = [{ state: facelet54, formula: '', depth: 0, lastBase: '' }];
  const seen = new Set([getCubeNetCenterSignature(facelet54)]);

  while (queue.length) {
    const current = queue.shift();
    if (current.depth >= maxDepth) continue;

    for (const move of moves) {
      const base = move[0];
      if (base === current.lastBase) continue;

      const nextState = applyMoveToCubeNetFacelet54(current.state, move);
      if (!nextState) continue;

      const signature = getCubeNetCenterSignature(nextState);
      if (seen.has(signature)) continue;

      const formula = current.formula ? `${current.formula} ${move}` : move;
      if (signature === CUBE_NET_SOLVED_CENTERS) {
        return { ok: true, formula, state: nextState, depth: current.depth + 1 };
      }

      seen.add(signature);
      queue.push({ state: nextState, formula, depth: current.depth + 1, lastBase: base });
    }
  }

  return {
    ok: false,
    formula: '',
    state: facelet54,
    centerSignature: getCubeNetCenterSignature(facelet54),
    reason: 'center-restore-not-found',
  };
};
