import * as THREE from 'three';

export const COLORS = {
  U: '#ffd500', // Yellow (Up)
  D: '#ffffff', // White (Down)
  F: '#009e60', // Green (Front)
  B: '#0051ba', // Blue (Back)
  L: '#ff5800', // Orange (Left)
  R: '#c41e3a', // Red (Right)
  CORE: '#222222', // Inside black plastic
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

export const splitFormula = (formula) => (
  formula
    .replace(/[’‘´`]/g, "'")
    .trim()
    .split(/\s+/)
    .filter(Boolean)
);

export const invertMove = (move) => {
  if (!move) return move;
  if (move.endsWith("'")) return move.slice(0, -1);
  if (move.endsWith('2')) return move;
  return `${move}'`;
};

export const invertSequence = (formula) => {
  const moves = splitFormula(formula);
  return moves.reverse().map(move => {
    if (move.endsWith("'")) return move.slice(0, -1);
    if (move.endsWith('2')) return move;
    return `${move}'`;
  }).join(' ');
};

export const applyMove = (state, move) => {
  if (!move) return state;

  const face = move[0];
  const isWide = move[1] === 'w';
  const modifier = isWide ? move.slice(2) : move.slice(1);
  
  let turns = 1;
  if (modifier.startsWith("'")) turns = -1;
  else if (modifier.startsWith('2')) turns = 2;

  let axis;
  let layers = [];
  let dir = 1;
  switch (face) {
    case 'R': axis = 'x'; layers = isWide ? [1, 0] : [1]; dir = -1; break;
    case 'r': axis = 'x'; layers = [1, 0]; dir = -1; break;
    case 'L': axis = 'x'; layers = isWide ? [-1, 0] : [-1]; dir = 1; break;
    case 'l': axis = 'x'; layers = [-1, 0]; dir = 1; break;
    case 'M': axis = 'x'; layers = [0]; dir = 1; break;
    case 'x': axis = 'x'; layers = [-1, 0, 1]; dir = -1; break;

    case 'U': axis = 'y'; layers = isWide ? [1, 0] : [1]; dir = -1; break;
    case 'u': axis = 'y'; layers = [1, 0]; dir = -1; break;
    case 'D': axis = 'y'; layers = isWide ? [-1, 0] : [-1]; dir = 1; break;
    case 'd': axis = 'y'; layers = [-1, 0]; dir = 1; break;
    case 'E': axis = 'y'; layers = [0]; dir = 1; break;
    case 'y': axis = 'y'; layers = [-1, 0, 1]; dir = -1; break;

    case 'F': axis = 'z'; layers = isWide ? [1, 0] : [1]; dir = -1; break;
    case 'f': axis = 'z'; layers = [1, 0]; dir = -1; break;
    case 'B': axis = 'z'; layers = isWide ? [-1, 0] : [-1]; dir = 1; break;
    case 'b': axis = 'z'; layers = [-1, 0]; dir = 1; break;
    case 'S': axis = 'z'; layers = [0]; dir = -1; break;
    case 'z': axis = 'z'; layers = [-1, 0, 1]; dir = -1; break;

    default: return state;
  }

  const newState = state.map(cubie => ({
    ...cubie,
    position: [...cubie.position],
    quaternion: [...cubie.quaternion]
  }));

  const axisVec = new THREE.Vector3(
    axis === 'x' ? 1 : 0,
    axis === 'y' ? 1 : 0,
    axis === 'z' ? 1 : 0
  );

  const actualDir = turns > 0 ? dir : -dir;
  const angle = actualDir * (Math.PI / 2) * Math.abs(turns);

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
  const dx = Math.abs(piece.position[0] - piece.initialPos[0]);
  const dy = Math.abs(piece.position[1] - piece.initialPos[1]);
  const dz = Math.abs(piece.position[2] - piece.initialPos[2]);
  if (dx > 0.1 || dy > 0.1 || dz > 0.1) return false;

  const q = new THREE.Quaternion(...piece.quaternion);
  const vx = new THREE.Vector3(1, 0, 0).applyQuaternion(q);
  const vy = new THREE.Vector3(0, 1, 0).applyQuaternion(q);
  const vz = new THREE.Vector3(0, 0, 1).applyQuaternion(q);
  
  return Math.abs(vx.x - 1) < 0.1 && Math.abs(vy.y - 1) < 0.1 && Math.abs(vz.z - 1) < 0.1;
};

const getActivePieceIds = (state) => {
  const findPiece = (x, y, z) => state.find(p => p.initialPos[0] === x && p.initialPos[1] === y && p.initialPos[2] === z);

  // 1. Cross Check
  const whiteEdgesPos = [ [0, -1, 1], [0, -1, -1], [1, -1, 0], [-1, -1, 0] ];
  const unsolvedCross = whiteEdgesPos.map(pos => findPiece(...pos)).filter(p => p && !isPieceSolved(p));
  if (unsolvedCross.length > 0) {
    return unsolvedCross.map(p => p.id);
  }

  // 2. F2L Check (Find the FIRST unsolved pair)
  const f2lPairsPos = [
    { corner: [1, -1, 1], edge: [1, 0, 1] },
    { corner: [-1, -1, 1], edge: [-1, 0, 1] },
    { corner: [1, -1, -1], edge: [1, 0, -1] },
    { corner: [-1, -1, -1], edge: [-1, 0, -1] },
  ];
  for (const pair of f2lPairsPos) {
    const corner = findPiece(...pair.corner);
    const edge = findPiece(...pair.edge);
    if (corner && edge && (!isPieceSolved(corner) || !isPieceSolved(edge))) {
      return [corner.id, edge.id];
    }
  }

  // 3. OLL / PLL Check
  const topPieces = state.filter(p => p.initialPos[1] === 1);
  const unsolvedTop = topPieces.filter(p => !isPieceSolved(p));
  if (unsolvedTop.length > 0) {
    return unsolvedTop.map(p => p.id);
  }

  return [];
};

const sameBaseMove = (a, b) => a?.replace(/['2]/g, '') === b?.replace(/['2]/g, '');

const compressSameFaceRun = (run) => {
  const base = run[0].replace(/['2]/g, '');
  const quarterTurns = run.reduce((sum, move) => {
    if (move.endsWith("'")) return sum - 1;
    if (move.endsWith('2')) return sum + 2;
    return sum + 1;
  }, 0);
  const normalized = ((quarterTurns % 4) + 4) % 4;
  if (normalized === 0) return [];
  if (normalized === 1) return [base];
  if (normalized === 2) return [`${base}2`];
  return [`${base}'`];
};

export const buildReviewBranches = (moves) => {
  const branches = [];
  let i = 0;

  while (i < moves.length - 1) {
    const run = [moves[i]];
    let j = i + 1;
    while (j < moves.length && sameBaseMove(moves[i], moves[j])) {
      run.push(moves[j]);
      j += 1;
    }

    if (run.length > 1) {
      const replacementMoves = compressSameFaceRun(run);
      if (replacementMoves.length < run.length) {
        branches.push({
          id: `branch-${i}-${j}`,
          title: replacementMoves.length === 0 ? '废步修正' : '同面转动压缩',
          type: replacementMoves.length === 0 ? 'waste' : 'compression',
          phase: i < moves.length * 0.35 ? 'C/F' : i < moves.length * 0.72 ? 'F' : 'O/P',
          startIndex: i,
          endIndex: j,
          originalMoves: run,
          replacementMoves,
          savings: run.length - replacementMoves.length,
          score: Math.min(96, 72 + (run.length - replacementMoves.length) * 8),
          reason: replacementMoves.length === 0
            ? '连续同面转动回到原状态，属于可删除区间。'
            : '连续同面转动可合并为更短的等价转动。',
          mode: 'rejoinable'
        });
      }
    }

    i = Math.max(j, i + 1);
  }

  return branches
    .sort((a, b) => b.savings - a.savings || a.startIndex - b.startIndex)
    .slice(0, 5);
};

export const createRouteSnapshots = async (initialState, formula, options = {}) => {
  const moves = splitFormula(formula);
  
  let analysisData = null;
  if (!options.skipBackend) {
    try {
      const res = await fetch('http://127.0.0.1:5000/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ formula })
      });
      if (res.ok) {
        analysisData = await res.json();
      }
    } catch (err) {
      console.warn("Python Backend not available. Falling back to local heuristic.", err);
    }
  }

  const snapshots = [{
    state: initialState,
    move: 'Start',
    phase: analysisData ? analysisData.snapshots[0].phase : 'Init',
    activePieceIds: analysisData ? analysisData.snapshots[0].activePieceIds : getActivePieceIds(initialState)
  }];
  
  let currentState = initialState;
  
  moves.forEach((move, index) => {
    currentState = applyMove(currentState, move);
    
    let phaseText = 'C';
    let activeIds = [];
    let flashIds = [];

    if (analysisData && analysisData.snapshots[index + 1]) {
      // Use Python Deep Intent Engine
      phaseText = analysisData.snapshots[index + 1].phase;
      activeIds = analysisData.snapshots[index + 1].activePieceIds;
      flashIds = analysisData.snapshots[index + 1].flashPieces || [];
    } else {
      // Fallback
      if (index > moves.length * 0.25) phaseText = 'F';
      if (index > moves.length * 0.6) phaseText = 'O';
      if (index > moves.length * 0.8) phaseText = 'P';
      activeIds = getActivePieceIds(currentState);
    }

    snapshots.push({
      state: currentState,
      move: move,
      phase: phaseText,
      activePieceIds: activeIds,
      flashPieces: flashIds,
      isOptimal: true
    });
  });

  return snapshots;
};

export const parseFormulaToSnapshots = createRouteSnapshots;
