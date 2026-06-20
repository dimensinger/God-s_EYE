import React, { useRef, useEffect, useMemo } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import gsap from 'gsap';
import { useCubeStore } from '../../store/useCubeStore';

const SPACING = 1.02;

// 直角45度切角 (Chamfer / Octagon)
const createChamferedSquareGeometry = (size, c) => {
  const half = size / 2;
  const shape = new THREE.Shape();
  shape.moveTo(-half + c, -half);
  shape.lineTo(half - c, -half);
  shape.lineTo(half, -half + c);
  shape.lineTo(half, half - c);
  shape.lineTo(half - c, half);
  shape.lineTo(-half + c, half);
  shape.lineTo(-half, half - c);
  shape.lineTo(-half, -half + c);
  shape.lineTo(-half + c, -half);
  return new THREE.ShapeGeometry(shape);
};

// 标准西方配色：U 黄 / D 白 / F 绿 / B 蓝 / R 红 / L 橙
const BRIGHT_COLORS = {
  U: '#FFD500',
  D: '#FFFFFF',
  F: '#009E60',
  B: '#0051BA',
  L: '#FF5800',
  R: '#C41E3A'
};

export const Cubie = ({ data, phase, activePieceIds, flashPieces, move }) => {
  const meshRef = useRef();
  const coreMaterialRef = useRef();
  const animationSpeed = useCubeStore(state => state.animationSpeed);

  const flashTimeRef = useRef(0);
  const isFlashingRef = useRef(false);

  const shouldFlash = flashPieces.includes(data.id);

  // 极小的缝隙和 45度微小切角
  const CORE_SIZE = 0.98;
  const TILE_SIZE = 0.94;
  const TILE_CHAMFER = 0.04;

  const chamferedPlateGeo = useMemo(() => createChamferedSquareGeometry(TILE_SIZE, TILE_CHAMFER), []);

  useEffect(() => {
    if (shouldFlash) {
      flashTimeRef.current = 1.0; 
      isFlashingRef.current = true;
    }
  }, [shouldFlash]);

  useEffect(() => {
    if (meshRef.current) {
      const qStart = meshRef.current.quaternion.clone();
      const qTarget = new THREE.Quaternion().fromArray(data.quaternion);
      const initPosVec = new THREE.Vector3(...data.initialPos);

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
      
      gsap.to(proxy, {
        t: 1,
        duration: duration,
        ease: 'power2.inOut',
        onUpdate: () => {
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
          
          meshRef.current.quaternion.copy(currentQ);
          const currentPos = initPosVec.clone().applyQuaternion(currentQ).multiplyScalar(SPACING);
          meshRef.current.position.copy(currentPos);
        }
      });
    }
  }, [data.quaternion, data.initialPos, animationSpeed, move]);

  useFrame((state, delta) => {
    // 核心颜色：高级灰边，替代原本的深黑色
    let finalColor = new THREE.Color('#999999'); 
    
    if (isFlashingRef.current && flashTimeRef.current > 0) {
      flashTimeRef.current -= delta * animationSpeed;
      if (flashTimeRef.current <= 0) {
        isFlashingRef.current = false;
        flashTimeRef.current = 0;
      } else {
        const flashIntensity = flashTimeRef.current / 1.0;
        finalColor.lerp(new THREE.Color('#FFFFFF'), flashIntensity);
        if (coreMaterialRef.current) {
          coreMaterialRef.current.emissiveIntensity = flashIntensity * 2.0;
        }
      }
    } else {
      if (coreMaterialRef.current) {
        coreMaterialRef.current.emissiveIntensity = 0;
      }
    }
    
    if (coreMaterialRef.current) {
      coreMaterialRef.current.color = finalColor;
    }
  });

  const getFaceColor = (faceIndex) => {
    if (faceIndex === 0 && data.initialPos[0] === 1) return BRIGHT_COLORS.R;
    if (faceIndex === 1 && data.initialPos[0] === -1) return BRIGHT_COLORS.L;
    if (faceIndex === 2 && data.initialPos[1] === 1) return BRIGHT_COLORS.U;
    if (faceIndex === 3 && data.initialPos[1] === -1) return BRIGHT_COLORS.D;
    if (faceIndex === 4 && data.initialPos[2] === 1) return BRIGHT_COLORS.F;
    if (faceIndex === 5 && data.initialPos[2] === -1) return BRIGHT_COLORS.B;
    return null; 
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
      {/* 灰色实心内核，提供干净的边界线 */}
      <mesh>
        <boxGeometry args={[CORE_SIZE, CORE_SIZE, CORE_SIZE]} />
        <meshBasicMaterial 
          ref={coreMaterialRef}
          color="#999999"
        />
      </mesh>

      {/* 极度明亮的平涂贴纸，带45度切角 */}
      {faces.map(face => {
        const color = getFaceColor(face.index);
        if (!color) return null; 
        
        return (
          <mesh 
            key={face.index} 
            position={face.position} 
            rotation={face.rotation}
            geometry={chamferedPlateGeo}
          >
            <meshBasicMaterial 
              color={color} 
              side={THREE.DoubleSide}
            />
          </mesh>
        );
      })}
    </group>
  );
};
