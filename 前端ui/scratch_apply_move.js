import * as THREE from 'three';

const createInitialState = () => {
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

const LOGICAL_CENTER_MAP = {
  'R': [1, 0, 0], 'r': [1, 0, 0], 'x': [1, 0, 0],
  'L': [-1, 0, 0], 'l': [-1, 0, 0], 'M': [-1, 0, 0],
  'U': [0, 1, 0], 'u': [0, 1, 0], 'y': [0, 1, 0],
  'D': [0, -1, 0], 'd': [0, -1, 0], 'E': [0, -1, 0],
  'F': [0, 0, 1], 'f': [0, 0, 1], 'S': [0, 0, 1], 'z': [0, 0, 1],
  'B': [0, 0, -1], 'b': [0, 0, -1]
};

const applyMoveDynamic = (state, move) => {
  if (!move || move === 'Start') return state;

  let face = move[0];
  let remainder = move.slice(1);
  let isWide = false;

  if (remainder.startsWith('w')) {
    isWide = true;
    remainder = remainder.slice(1);
  }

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

  const targetInitPos = LOGICAL_CENTER_MAP[logicalFace];
  if (!targetInitPos) return state;

  // Find the center cubie in the current state
  const centerCubie = state.find(c => 
    c.initialPos[0] === targetInitPos[0] &&
    c.initialPos[1] === targetInitPos[1] &&
    c.initialPos[2] === targetInitPos[2]
  );

  const [cx, cy, cz] = centerCubie.position;
  
  let axis = 'x';
  if (Math.abs(cy) === 1) axis = 'y';
  if (Math.abs(cz) === 1) axis = 'z';

  const dir = -(cx + cy + cz);

  let layers = [];
  const layerVal = cx + cy + cz;

  // Single layer moves
  if (['R', 'L', 'U', 'D', 'F', 'B'].includes(face)) {
    layers = [layerVal];
  } 
  // Wide moves
  else if (['r', 'l', 'u', 'd', 'f', 'b'].includes(logicalFace)) {
    layers = [layerVal, 0];
  }
  // Slice moves
  else if (['M', 'E', 'S'].includes(face)) {
    layers = [0];
  }
  // Whole cube rotations
  else if (['x', 'y', 'z'].includes(face)) {
    layers = [1, 0, -1];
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

// Let's test standard moves to make sure they match
let s1 = createInitialState();
s1 = applyMoveDynamic(s1, 'R');
console.log("R move: cubie at [1,0,1] goes to", s1.find(c => c.initialPos.join() === '1,0,1').position);

// Let's test a slice move 'S' which moves the centers, then an 'F' move
let state = createInitialState();
state = applyMoveDynamic(state, "S'"); 
// S' (slice following F). F center is [0,0,1]. S' means turns=-1. 
// S rotates z=0. Green center doesn't move. Wait! 
// S is a slice move. It moves centers!
console.log("After S', F center pos:", state.find(c => c.initialPos.join() === '0,0,1').position);
console.log("After S', U center pos:", state.find(c => c.initialPos.join() === '0,1,0').position);

state = applyMoveDynamic(state, "F");
// F move should still rotate the face where the Green center is.
// Since S' didn't move the Green center (it rotates around Z axis), F still rotates the Z face.
