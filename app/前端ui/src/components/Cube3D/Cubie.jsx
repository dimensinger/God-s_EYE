import { useRef, useEffect, useMemo } from 'react';
import { RoundedBox } from '@react-three/drei';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import gsap from 'gsap';
import { useCubeStore } from '../../store/useCubeStore';
import { normalizeCubie } from '../../lib/cubeLogic';

const SPACING = 1.02;

const createRoundedSquareGeometry = (size, rTR, rTL, rBL, rBR) => {
  const half = size / 2;
  const shape = new THREE.Shape();
  
  shape.moveTo(-half + rBL, -half);
  shape.lineTo(half - rBR, -half);
  if (rBR > 0) shape.quadraticCurveTo(half, -half, half, -half + rBR);
  else shape.lineTo(half, -half);

  shape.lineTo(half, half - rTR);
  if (rTR > 0) shape.quadraticCurveTo(half, half, half - rTR, half);
  else shape.lineTo(half, half);

  shape.lineTo(-half + rTL, half);
  if (rTL > 0) shape.quadraticCurveTo(-half, half, -half, half - rTL);
  else shape.lineTo(-half, half);

  shape.lineTo(-half, -half + rBL);
  if (rBL > 0) shape.quadraticCurveTo(-half, -half, -half + rBL, -half);
  else shape.lineTo(-half, -half);

  return new THREE.ShapeGeometry(shape);
};

const BRIGHT_COLORS = {
  U: '#FFFFFF', // 纯白
  D: '#FFDD00', // 极致亮黄
  F: '#00EA44', // 纯净亮绿
  B: '#0088FF', // 湛蓝
  R: '#FF2222', // 正红
  L: '#FF8800'  // 亮橙
};

const FrameLines = ({ size, color = '#AEB8C5', opacity = 0.42 }) => {
  const positions = useMemo(() => {
    const h = size / 2;
    const corners = [
      [-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
      [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h],
    ];
    const edges = [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [4, 5], [5, 6], [6, 7], [7, 4],
      [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    return new Float32Array(edges.flatMap(([a, b]) => [...corners[a], ...corners[b]]));
  }, [size]);

  return (
    <lineSegments renderOrder={3}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[positions, 3]} />
      </bufferGeometry>
      <lineBasicMaterial
        color={color}
        transparent
        opacity={opacity}
        depthWrite={false}
      />
    </lineSegments>
  );
};

const Sticker = ({ face, color, opacity = 1 }) => {
  const geometry = useMemo(() => {
    const TILE_SIZE = 0.92;
    const RADIUS = 0.12;

    return createRoundedSquareGeometry(
      TILE_SIZE,
      RADIUS, RADIUS, RADIUS, RADIUS
    );
  }, []);

  return (
    <mesh position={face.position} rotation={face.rotation} geometry={geometry}>
      <meshBasicMaterial
        color={color}
        side={THREE.DoubleSide}
        toneMapped={false}
        transparent={opacity < 1}
        opacity={opacity}
        depthWrite={opacity >= 0.95}
      />
    </mesh>
  );
};

export const Cubie = ({ data, level = 2, isHighlightMode = true, isGrayscaleMode = true, move }) => {
  const meshRef = useRef();
  const coreMaterialRef = useRef();
  const outlineRef = useRef();
  const animationRef = useRef(null);
  const animationSpeed = useCubeStore(state => state.animationSpeed);
  const safeData = useMemo(() => normalizeCubie(data), [data]);

  const isHighlight = isHighlightMode && level === 1;
  const isSecondaryHighlight = isHighlightMode && level === 4;
  const isGray = isGrayscaleMode && level === 3;
  const coreColor = isGray ? '#C9D0DA' : '#FFFFFF';
  const grayStickerColor = '#AEB7C3';

  // 极小的缝隙和 45度微小切角
  const CORE_SIZE = 0.96;

  useEffect(() => {
    animationRef.current?.kill();
    animationRef.current = null;

    if (meshRef.current && safeData) {
      const qStart = meshRef.current.quaternion.clone();
      const qTarget = new THREE.Quaternion().fromArray(safeData.quaternion);
      const initPosVec = new THREE.Vector3(...safeData.initialPos);

      const isMoving = qStart.angleTo(qTarget) > 0.01;
      const isDoubleTurn = move && move.endsWith('2') && isMoving;
      let midQ = null;
      let duration = 0.3 / animationSpeed;

      if (isDoubleTurn) {
        duration = 0.5 / animationSpeed; // 连续转两次：比一步慢，比两步快
        
        const face = move[0];
        let axisVec = new THREE.Vector3(1, 0, 0);
        if (['U', 'u', 'D', 'd', 'E', 'y'].includes(face)) axisVec.set(0, 1, 0);
        else if (['F', 'f', 'B', 'b', 'S', 'z'].includes(face)) axisVec.set(0, 0, 1);

        // 世界坐标下的90度中转四元数，解决180度slerp直接翻转/扭曲的Bug
        const halfRot = new THREE.Quaternion().setFromAxisAngle(axisVec, Math.PI / 2);
        midQ = halfRot.clone().multiply(qStart);
      } else if (move && move.endsWith('2')) {
        // 如果是双转动作，但该块没有移动，也要保持相同的动画时长同步
        duration = 0.5 / animationSpeed;
      }

      const proxy = { t: 0 };
      
      const animation = gsap.to(proxy, {
        t: 1,
        duration: duration,
        ease: 'power2.inOut',
        onUpdate: () => {
          const mesh = meshRef.current;
          if (!mesh) {
            animation.kill();
            return;
          }

          let currentQ = new THREE.Quaternion();
          
          if (isDoubleTurn && midQ) {
            // 分两段插值，确保展现完整的旋转过程
            if (proxy.t <= 0.5) {
              currentQ.slerpQuaternions(qStart, midQ, proxy.t * 2);
            } else {
              currentQ.slerpQuaternions(midQ, qTarget, (proxy.t - 0.5) * 2);
            }
          } else {
            currentQ.slerpQuaternions(qStart, qTarget, proxy.t);
          }
          
          mesh.quaternion.copy(currentQ);
          const currentPos = initPosVec.clone().applyQuaternion(currentQ).multiplyScalar(SPACING);
          mesh.position.copy(currentPos);
        },
        onComplete: () => {
          if (animationRef.current === animation) animationRef.current = null;
        },
      });

      animationRef.current = animation;
    }

    return () => {
      animationRef.current?.kill();
      animationRef.current = null;
    };
  }, [safeData, animationSpeed, move]);

  useFrame(({ clock }) => {
    if (outlineRef.current && (isHighlight || isSecondaryHighlight)) {
      const time = clock.getElapsedTime();
      // 呼吸感动态缩放 (1.00 到 1.04 之间平滑起伏)
      const baseScale = isSecondaryHighlight ? 1.015 : 1.02;
      const scale = baseScale + Math.sin(time * 5.0) * 0.02;
      outlineRef.current.scale.set(scale, scale, scale);
    }
    
    if (coreMaterialRef.current) {
      coreMaterialRef.current.color.set(coreColor);
      coreMaterialRef.current.opacity = 1;
      coreMaterialRef.current.transparent = false;
      coreMaterialRef.current.depthWrite = true;
    }
  });

  if (!safeData) return null;

  const getFaceColor = (faceIndex) => {
    let color = null;
    if (faceIndex === 0 && safeData.initialPos[0] === 1) color = BRIGHT_COLORS.R;
    if (faceIndex === 1 && safeData.initialPos[0] === -1) color = BRIGHT_COLORS.L;
    if (faceIndex === 2 && safeData.initialPos[1] === 1) color = BRIGHT_COLORS.U;
    if (faceIndex === 3 && safeData.initialPos[1] === -1) color = BRIGHT_COLORS.D;
    if (faceIndex === 4 && safeData.initialPos[2] === 1) color = BRIGHT_COLORS.F;
    if (faceIndex === 5 && safeData.initialPos[2] === -1) color = BRIGHT_COLORS.B;
    
    if (!color) return null; 

    return isGray ? grayStickerColor : color;
  };

  const offset = CORE_SIZE / 2 + 0.001; // 紧贴核心

  const faces = [
    { index: 0, position: [offset, 0, 0], rotation: [0, Math.PI / 2, 0] },
    { index: 1, position: [-offset, 0, 0], rotation: [0, -Math.PI / 2, 0] },
    { index: 2, position: [0, offset, 0], rotation: [-Math.PI / 2, 0, 0] },
    { index: 3, position: [0, -offset, 0], rotation: [Math.PI / 2, 0, 0] },
    { index: 4, position: [0, 0, offset], rotation: [0, 0, 0] },
    { index: 5, position: [0, 0, -offset], rotation: [0, Math.PI, 0] },
  ];

  return (
    <group ref={meshRef}>
      {/* 动态外框：当前目标为黑框，下一组 F2L 为蓝色次级提示 */}
      {(isHighlight || isSecondaryHighlight) && (
        <RoundedBox ref={outlineRef} args={[CORE_SIZE * 1.06, CORE_SIZE * 1.06, CORE_SIZE * 1.06]} radius={0.065} smoothness={4}>
          <meshBasicMaterial color={isSecondaryHighlight ? '#7A828E' : '#000000'} side={THREE.BackSide} />
        </RoundedBox>
      )}

      {isGray && <FrameLines size={CORE_SIZE * 1.015} color="#8F98A5" opacity={0.16} />}

      {/* 白色/灰色 圆角内核，提供干净的边界线 */}
      <RoundedBox args={[CORE_SIZE, CORE_SIZE, CORE_SIZE]} radius={0.06} smoothness={4}>
        <meshBasicMaterial ref={coreMaterialRef} color={coreColor} />
      </RoundedBox>

      {/* 极度明亮的平涂贴纸，带动态圆角 */}
      {faces.map(face => {
        const color = getFaceColor(face.index);
        if (!color) return null; 
        
        return (
          <Sticker 
            key={face.index} 
            face={face} 
            color={color} 
          />
        );
      })}
    </group>
  );
};
