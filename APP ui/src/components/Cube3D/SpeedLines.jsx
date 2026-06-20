import React, { useRef, useEffect, useState } from 'react';
import * as THREE from 'three';
import gsap from 'gsap';
import { useCubeStore } from '../../store/useCubeStore';

const getMoveAxisAndPos = (move) => {
  const baseMove = move.replace(/['2]/g, '');
  const isPrime = move.includes("'");
  const isDouble = move.includes("2");

  const dir = isPrime ? -1 : 1;
  const dur = isDouble ? 1.5 : 1.0;

  switch (baseMove) {
    case 'R': return { pos: [1.8, 0, 0], rot: [0, Math.PI / 2, 0], dir: -dir, dur };
    case 'L': return { pos: [-1.8, 0, 0], rot: [0, -Math.PI / 2, 0], dir: dir, dur };
    case 'U': return { pos: [0, 1.8, 0], rot: [-Math.PI / 2, 0, 0], dir: -dir, dur };
    case 'D': return { pos: [0, -1.8, 0], rot: [Math.PI / 2, 0, 0], dir: dir, dur };
    case 'F': return { pos: [0, 0, 1.8], rot: [0, 0, 0], dir: -dir, dur };
    case 'B': return { pos: [0, 0, -1.8], rot: [0, Math.PI, 0], dir: dir, dur };
    default: return null;
  }
};

const SpeedLineArc = ({ arc }) => {
  const meshRef = useRef();
  const materialRef = useRef();
  const animationSpeed = useCubeStore(state => state.animationSpeed);

  useEffect(() => {
    if (!meshRef.current || !materialRef.current) return;
    
    // 初始化状态
    meshRef.current.scale.set(0.5, 0.5, 0.5);
    meshRef.current.rotation.z = arc.startAngle;
    materialRef.current.opacity = 0;

    const tl = gsap.timeline();
    
    // ==========================================
    // MG (Motion Graphics) 风格特效动画
    // ==========================================
    
    // 1. 瞬间爆出并拉伸 (带弹性的 back.out)
    tl.to(meshRef.current.scale, {
      x: 1.15,
      y: 1.15,
      z: 1.15,
      duration: 0.2 / animationSpeed,
      ease: 'back.out(2)', // 夸张的弹性溢出
    }, 0);

    // 2. 极其锐利的旋转 (指数型减速 expo.out)
    tl.to(meshRef.current.rotation, {
      z: arc.startAngle + arc.dir * Math.PI * 1.2, // 旋转超过半圈
      duration: 0.5 / animationSpeed,
      ease: 'expo.out', // 起步极快，收尾极慢 (最经典的 MG 运动曲线)
    }, 0);

    // 3. 透明度：瞬间亮起，然后平滑消散
    tl.to(materialRef.current, {
      opacity: 0.8,
      duration: 0.05 / animationSpeed,
    }, 0);
    
    tl.to(materialRef.current, {
      opacity: 0,
      duration: 0.3 / animationSpeed,
      ease: 'power2.in',
    }, 0.2 / animationSpeed);

    return () => tl.kill();
  }, [arc, animationSpeed]);

  return (
    <mesh position={arc.pos} rotation={arc.rot} ref={meshRef}>
      <torusGeometry args={[arc.radius, 0.04, 8, 32, arc.arcLength]} />
      <meshBasicMaterial 
        ref={materialRef}
        color="#A8E6CF" 
        transparent 
        side={THREE.DoubleSide}
        depthWrite={false} 
      />
    </mesh>
  );
};

export const SpeedLines = ({ move }) => {
  const animationSpeed = useCubeStore(state => state.animationSpeed);
  const [arcs, setArcs] = useState([]);

  useEffect(() => {
    if (!move || move === 'Start' || move === 'Init') return;

    const moveData = getMoveAxisAndPos(move);
    if (!moveData) return;

    const newArcs = [1, 2, 3].map(i => {
      const radius = 1.3 + Math.random() * 0.4;
      const startAngle = Math.random() * Math.PI * 2;
      const arcLength = (Math.PI / 4) + Math.random() * (Math.PI / 2);
      
      return {
        id: Date.now() + i,
        radius,
        startAngle,
        arcLength,
        ...moveData
      };
    });

    setArcs(newArcs);

    const timer = setTimeout(() => {
      setArcs([]);
    }, 600 / animationSpeed);

    return () => clearTimeout(timer);
  }, [move, animationSpeed]);

  if (arcs.length === 0) return null;

  return (
    <group>
      {arcs.map((arc) => (
        <SpeedLineArc key={arc.id} arc={arc} />
      ))}
    </group>
  );
};
