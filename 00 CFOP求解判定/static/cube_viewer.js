import * as THREE from "/vendor/three/build/three.module.js";

const COLOR_HEX = {
  white: 0xf8f5ea,
  yellow: 0xf2c84b,
  green: 0x16834a,
  blue: 0x2359a6,
  red: 0xc73631,
  orange: 0xe27a22,
};

const CUBIE_SIZE = 0.92;
const SPACING = 1.08;
const STICKER_SIZE = 0.68;
const BASE_NORMAL = new THREE.Vector3(0, 0, 1);
const DEFAULT_ROOT_ROTATION = { x: -0.18, y: -0.42 };
const FACE_ORDER = ["U", "D", "F", "B", "R", "L"];
const SHADOW_STICKER = 0xaeb8c6;
const SHADOW_CORE = 0x252b35;

function vectorFromArray(values) {
  return new THREE.Vector3(values[0], values[1], values[2]);
}

function hasLayer(position, axis, layers) {
  const value = Math.round(position[0] * axis[0] + position[1] * axis[1] + position[2] * axis[2]);
  return layers.includes(value);
}

function disposeObject(object) {
  object.traverse((child) => {
    if (child.geometry) child.geometry.dispose();
    if (child.material) child.material.dispose();
  });
}

function pointIndex(point) {
  return point ? Number(point.token_index) : Number.POSITIVE_INFINITY;
}

function cubieIdFromFixedFaces(faces) {
  const set = new Set(faces);
  return FACE_ORDER.filter((face) => set.has(face)).join("");
}

function localSlotToCubieId(localSlot, basisFaces) {
  if (!localSlot || !basisFaces) return localSlot;
  return cubieIdFromFixedFaces([...localSlot].map((face) => basisFaces[face] || face));
}

function sortedGoals(goals) {
  return Object.values(goals || {}).sort((a, b) => {
    const aIndex = pointIndex(a.completed_at);
    const bIndex = pointIndex(b.completed_at);
    if (aIndex !== bIndex) return aIndex - bIndex;
    return String(a.slot).localeCompare(String(b.slot));
  });
}

function buildFocusProfile(result) {
  const selected = result?.selected;
  if (!selected) return null;

  const basisFaces = selected.basis_faces || parseBasisFaces(selected.basis);
  const crossGoals = sortedGoals(selected.cross_goals).map((goal) => ({
    ...goal,
    pieceIds: [localSlotToCubieId(goal.slot, basisFaces)],
  }));
  const f2lGoals = sortedGoals(selected.f2l_goals).map((goal) => ({
    ...goal,
    pieceIds: [
      localSlotToCubieId(goal.slot, basisFaces),
      localSlotToCubieId(goal.edge_slot, basisFaces),
    ],
  }));

  return {
    cIndex: pointIndex(selected.milestones?.C),
    fIndex: pointIndex(selected.milestones?.F),
    crossGoals,
    f2lGoals,
  };
}

function parseBasisFaces(basis) {
  const entries = Object.entries(basis || {}).map(([local, label]) => {
    const fixed = String(label).match(/\(([UDFBRL])\)/)?.[1] || local;
    return [local, fixed];
  });
  return Object.fromEntries(entries);
}

export function initCubeViewer({ container, stepLabel, playButton, range, highlightToggle, shadowToggle }) {
  const scene = new THREE.Scene();
  scene.background = null;

  const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 100);
  camera.position.set(6.4, 5.2, 8.2);
  camera.lookAt(0, 0, 0);

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.setClearColor(0x000000, 0);
  container.appendChild(renderer.domElement);

  const root = new THREE.Group();
  root.position.set(-0.35, 0.42, 0);
  root.rotation.x = -0.18;
  root.rotation.y = -0.42;
  root.scale.setScalar(0.72);
  scene.add(root);

  const cubePose = new THREE.Group();
  root.add(cubePose);

  scene.add(new THREE.AmbientLight(0xffffff, 1.7));
  const key = new THREE.DirectionalLight(0xffffff, 2.4);
  key.position.set(4, 7, 5);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0xd5e8ff, 1.1);
  rim.position.set(-5, 3, -4);
  scene.add(rim);

  const cubieObjects = new Map();
  let frames = [];
  let turns = [];
  let currentIndex = 0;
  let isPlaying = false;
  let drag = null;
  let activeAnimation = null;
  let resetViewAnimation = null;
  let focusProfile = null;
  let focusOffset = 0;
  let highlightMode = highlightToggle?.checked ?? true;
  let shadowMode = shadowToggle?.checked ?? true;

  function resize() {
    const rect = container.getBoundingClientRect();
    const width = Math.max(320, Math.floor(rect.width));
    const height = Math.max(280, Math.floor(rect.height));
    if (width >= 420) {
      root.position.set(-0.2, 0.2, 0);
      root.scale.setScalar(0.78);
    } else {
      root.position.set(-0.18, 0.18, 0);
      root.scale.setScalar(0.66);
    }
    if (!drag && !resetViewAnimation) {
      root.rotation.x = DEFAULT_ROOT_ROTATION.x;
      root.rotation.y = DEFAULT_ROOT_ROTATION.y;
    }
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height, false);
  }

  function focusStateAt(frame) {
    if (!focusProfile) {
      return { active: new Set(), processed: new Set(), allNormal: true };
    }

    const tokenIndex = Number(frame.main_token_index ?? (focusOffset + (frame.token_index ?? currentIndex)));
    if (tokenIndex >= focusProfile.fIndex) {
      return { active: new Set(), processed: new Set(), allNormal: true };
    }

    if (tokenIndex < focusProfile.cIndex) {
      return {
        active: new Set(focusProfile.crossGoals.flatMap((goal) => goal.pieceIds)),
        processed: new Set(),
        allNormal: false,
      };
    }

    const processed = new Set(
      [
        ...focusProfile.crossGoals,
        ...focusProfile.f2lGoals.filter((goal) => pointIndex(goal.completed_at) <= tokenIndex),
      ].flatMap((goal) => goal.pieceIds),
    );
    const currentF2l = focusProfile.f2lGoals.find(
      (goal) => pointIndex(goal.completed_at) > tokenIndex,
    );

    return {
      active: new Set(currentF2l?.pieceIds || []),
      processed,
      allNormal: false,
    };
  }

  function toneForCubie(cubie, focusState) {
    if (focusState.allNormal) return "normal";
    if (focusState.active.has(cubie.id)) return highlightMode ? "highlight" : "normal";
    if (focusState.processed.has(cubie.id)) return "normal";
    return shadowMode ? "shadow" : "normal";
  }

  function createCubie(cubie, tone = "normal") {
    const group = new THREE.Group();
    group.name = cubie.id;
    group.position.set(
      cubie.position[0] * SPACING,
      cubie.position[1] * SPACING,
      cubie.position[2] * SPACING,
    );
    group.userData.logicalPosition = cubie.position;

    const core = new THREE.Mesh(
      new THREE.BoxGeometry(CUBIE_SIZE, CUBIE_SIZE, CUBIE_SIZE),
      new THREE.MeshStandardMaterial({
        color: tone === "shadow" ? SHADOW_CORE : 0x151515,
        roughness: 0.48,
        metalness: 0.04,
      }),
    );
    group.add(core);
    if (tone === "highlight") group.scale.setScalar(1.035);

    cubie.stickers.forEach((sticker) => {
      const normal = vectorFromArray(sticker.normal).normalize();
      const stickerMesh = new THREE.Mesh(
        new THREE.PlaneGeometry(STICKER_SIZE, STICKER_SIZE),
        new THREE.MeshStandardMaterial({
          color: tone === "shadow" ? SHADOW_STICKER : COLOR_HEX[sticker.color],
          roughness: tone === "highlight" ? 0.22 : 0.44,
          metalness: 0.02,
          emissive: tone === "highlight" ? 0xffd45c : 0x000000,
          emissiveIntensity: tone === "highlight" ? 0.26 : 0,
          side: THREE.DoubleSide,
        }),
      );
      stickerMesh.quaternion.setFromUnitVectors(BASE_NORMAL, normal);
      stickerMesh.position.copy(normal.multiplyScalar(CUBIE_SIZE / 2 + 0.012));
      group.add(stickerMesh);
    });

    return group;
  }

  function viewQuaternion(frame) {
    const axes = frame?.view_axes;
    if (!axes) return new THREE.Quaternion();

    const fixedX = new THREE.Vector3(axes.x[0], axes.y[0], axes.z[0]);
    const fixedY = new THREE.Vector3(axes.x[1], axes.y[1], axes.z[1]);
    const fixedZ = new THREE.Vector3(axes.x[2], axes.y[2], axes.z[2]);
    const matrix = new THREE.Matrix4().makeBasis(fixedX, fixedY, fixedZ);
    return new THREE.Quaternion().setFromRotationMatrix(matrix);
  }

  function clearCube() {
    [...cubePose.children].forEach((child) => {
      disposeObject(child);
      cubePose.remove(child);
    });
    cubieObjects.clear();
  }

  function renderFrame(index) {
    if (!frames.length) return;
    currentIndex = Math.max(0, Math.min(index, frames.length - 1));
    const frame = frames[currentIndex];
    const focusState = focusStateAt(frame);
    cubePose.quaternion.copy(viewQuaternion(frame));
    clearCube();
    frame.cubies.forEach((cubie) => {
      const object = createCubie(cubie, toneForCubie(cubie, focusState));
      cubieObjects.set(cubie.id, object);
      cubePose.add(object);
    });
    range.value = String(currentIndex);
    stepLabel.textContent = `#${frame.token_index} · ${frame.token}`;
  }

  function animateBasisMove(toIndex, done) {
    const startQuaternion = cubePose.quaternion.clone();
    const targetQuaternion = viewQuaternion(frames[toIndex]);
    const duration = 420;
    const startedAt = performance.now();

    activeAnimation = (now) => {
      const t = Math.min(1, (now - startedAt) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      cubePose.quaternion.copy(startQuaternion).slerp(targetQuaternion, eased);
      if (t < 1) return;
      activeAnimation = null;
      renderFrame(toIndex);
      done?.();
    };
  }

  function animateMove(toIndex, done) {
    const turn = turns[toIndex - 1];
    if (!turn || (!turn.changes_state && !turn.changes_basis)) {
      renderFrame(toIndex);
      done?.();
      return;
    }

    if (turn.changes_basis && !turn.changes_state) {
      animateBasisMove(toIndex, done);
      return;
    }

    const axisArray = turn.axis;
    const axis = vectorFromArray(axisArray).normalize();
    const affected = [...cubieObjects.values()].filter((object) =>
      hasLayer(object.userData.logicalPosition, axisArray, turn.layers),
    );
    const rotatingGroup = new THREE.Group();
    cubePose.add(rotatingGroup);
    affected.forEach((object) => rotatingGroup.attach(object));

    const duration = Math.max(260, Math.min(620, Math.abs(turn.turns) * 320));
    const targetAngle = -turn.turns * Math.PI * 0.5;
    const startedAt = performance.now();

    activeAnimation = (now) => {
      const t = Math.min(1, (now - startedAt) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      rotatingGroup.setRotationFromAxisAngle(axis, targetAngle * eased);
      if (t < 1) return;
      activeAnimation = null;
      renderFrame(toIndex);
      done?.();
    };
  }

  function stepTo(index, animated = true, done) {
    if (!frames.length) return;
    const target = Math.max(0, Math.min(index, frames.length - 1));
    if (!animated || Math.abs(target - currentIndex) !== 1 || target < currentIndex) {
      renderFrame(target);
      done?.();
      return;
    }
    animateMove(target, done);
  }

  function playNext() {
    if (!isPlaying) return;
    if (currentIndex >= frames.length - 1) {
      isPlaying = false;
      playButton.textContent = "播放";
      return;
    }
    stepTo(currentIndex + 1, true, () => {
      window.setTimeout(playNext, 120);
    });
  }

  function animate() {
    requestAnimationFrame(animate);
    resetViewAnimation?.(performance.now());
    activeAnimation?.(performance.now());
    renderer.render(scene, camera);
  }

  function resetView() {
    const startedAt = performance.now();
    const fromX = root.rotation.x;
    const fromY = root.rotation.y;
    resetViewAnimation = (now) => {
      const t = Math.min(1, (now - startedAt) / 560);
      const eased = 1 - Math.pow(1 - t, 3);
      root.rotation.x = THREE.MathUtils.lerp(fromX, DEFAULT_ROOT_ROTATION.x, eased);
      root.rotation.y = THREE.MathUtils.lerp(fromY, DEFAULT_ROOT_ROTATION.y, eased);
      if (t >= 1) resetViewAnimation = null;
    };
  }

  function attachInteractions() {
    renderer.domElement.addEventListener("pointerdown", (event) => {
      resetViewAnimation = null;
      drag = {
        x: event.clientX,
        y: event.clientY,
        rx: root.rotation.x,
        ry: root.rotation.y,
      };
      renderer.domElement.setPointerCapture(event.pointerId);
    });

    renderer.domElement.addEventListener("pointermove", (event) => {
      if (!drag) return;
      root.rotation.y = drag.ry + (event.clientX - drag.x) * 0.008;
      root.rotation.x = THREE.MathUtils.clamp(
        drag.rx + (event.clientY - drag.y) * 0.008,
        -1.35,
        1.35,
      );
    });

    renderer.domElement.addEventListener("pointerup", () => {
      drag = null;
      resetView();
    });

    renderer.domElement.addEventListener("pointercancel", () => {
      drag = null;
      resetView();
    });

    renderer.domElement.addEventListener("wheel", (event) => {
      event.preventDefault();
      camera.position.multiplyScalar(event.deltaY > 0 ? 1.08 : 0.92);
      camera.position.clampLength(4.2, 10);
      camera.lookAt(0, 0, 0);
    }, { passive: false });
  }

  playButton.addEventListener("click", () => {
    isPlaying = !isPlaying;
    playButton.textContent = isPlaying ? "暂停" : "播放";
    if (isPlaying) {
      if (currentIndex >= frames.length - 1) renderFrame(0);
      playNext();
    }
  });

  highlightToggle?.addEventListener("change", () => {
    highlightMode = highlightToggle.checked;
    renderFrame(currentIndex);
  });

  shadowToggle?.addEventListener("change", () => {
    shadowMode = shadowToggle.checked;
    renderFrame(currentIndex);
  });

  range.addEventListener("input", () => {
    isPlaying = false;
    playButton.textContent = "播放";
    stepTo(Number(range.value), false);
  });

  window.addEventListener("resize", resize);
  attachInteractions();
  resize();
  animate();

  return {
    setAnalysis(result, focusSource = result) {
      isPlaying = false;
      playButton.textContent = "播放";
      frames = result.visual_frames || [];
      turns = result.visual_turns || [];
      focusProfile = buildFocusProfile(focusSource);
      focusOffset = Number(result.start_token_index || 0);
      range.max = String(Math.max(0, frames.length - 1));
      renderFrame(0);
    },
    goTo(index) {
      isPlaying = false;
      playButton.textContent = "播放";
      stepTo(index, false);
    },
  };
}
