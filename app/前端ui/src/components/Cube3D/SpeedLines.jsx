import React, { useRef, useEffect, useState, useMemo } from 'react';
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

const vertexShader = `
  varying vec2 vPos;
  void main() {
    vPos = position.xy;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const fragmentShader = `
  varying vec2 vPos;
  uniform float opacity;
  uniform vec3 color;
  uniform float arcLength;
  uniform float innerRadius;
  uniform float outerRadius;

  void main() {
    float angle = atan(vPos.y, vPos.x);
    if (angle < 0.0) angle += 2.0 * 3.14159265359;
    
    float t = angle / arcLength;
    if (t > 1.0) discard;
    
    float r = length(vPos);
    float rNorm = (r - innerRadius) / (outerRadius - innerRadius);
    
    // Width tapers: thin at tail (t=0), thick at head (t=1)
    float width = mix(0.05, 1.0, pow(t, 2.0));
    
    float distFromCenter = abs(rNorm - 0.5) * 2.0;
    
    // Soft shape edge
    float alphaShape = 1.0 - smoothstep(width - 0.2, width + 0.2, distFromCenter);
    
    // Fade out tail
    float alphaFade = smoothstep(0.0, 0.5, t); 
    
    // Bright glowing core
    float core = 1.0 - smoothstep(0.0, width * 0.4, distFromCenter);
    vec3 finalColor = mix(color, vec3(1.0, 1.0, 1.0), core * 0.6);
    
    gl_FragColor = vec4(finalColor, alphaShape * alphaFade * opacity);
  }
`;

const SpeedLineArc = ({ arc }) => {
  const meshRef = useRef();
  const materialRef = useRef();
  const animationSpeed = useCubeStore(state => state.animationSpeed);

  // Memoize geometry to prevent recreation
  const geometry = useMemo(() => {
    // RingGeometry(inner, outer, thetaSegs, phiSegs, thetaStart, thetaLength)
    return new THREE.RingGeometry(arc.radius - arc.thickness, arc.radius + arc.thickness, 64, 1, 0, arc.arcLength);
  }, [arc.radius, arc.thickness, arc.arcLength]);

  const uniforms = useMemo(() => ({
    opacity: { value: 0 },
    color: { value: new THREE.Color(arc.color || "#A8E6CF") },
    arcLength: { value: arc.arcLength },
    innerRadius: { value: arc.radius - arc.thickness },
    outerRadius: { value: arc.radius + arc.thickness }
  }), [arc]);

  useEffect(() => {
    if (!meshRef.current || !materialRef.current) return;
    
    meshRef.current.scale.set(0.5, 0.5, 0.5);
    meshRef.current.rotation.z = arc.startAngle;
    materialRef.current.uniforms.opacity.value = 0;

    const tl = gsap.timeline();
    
    // 1. Initial burst
    tl.to(meshRef.current.scale, {
      x: 1.1,
      y: 1.1,
      duration: 0.2 / animationSpeed,
      ease: 'back.out(1.5)',
    }, 0);

    // 2. Sharp rotation sweep
    tl.to(meshRef.current.rotation, {
      z: arc.startAngle + arc.dir * Math.PI * 1.5 * arc.dur, 
      duration: 0.5 / animationSpeed,
      ease: 'power3.out', 
    }, 0);

    // 3. Opacity fade in and out
    tl.to(materialRef.current.uniforms.opacity, {
      value: 0.9,
      duration: 0.05 / animationSpeed,
    }, 0);
    
    tl.to(materialRef.current.uniforms.opacity, {
      value: 0,
      duration: 0.3 / animationSpeed,
      ease: 'power2.in',
    }, 0.2 / animationSpeed);

    return () => tl.kill();
  }, [arc, animationSpeed]);

  return (
    <mesh position={arc.pos} rotation={arc.rot} ref={meshRef}>
      <primitive object={geometry} attach="geometry" />
      <shaderMaterial 
        ref={materialRef}
        vertexShader={vertexShader}
        fragmentShader={fragmentShader}
        uniforms={uniforms}
        transparent={true}
        depthWrite={false}
        side={THREE.DoubleSide}
        blending={THREE.AdditiveBlending}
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

    // Beautiful glowing color palette: Deep Blue, Mint Green, Cyan, White Blue
    const colors = ["#4A7FE5", "#47B881", "#00D4FF", "#EBF2FF"];

    const newArcs = [1, 2, 3].map(i => {
      const radius = 1.3 + Math.random() * 0.5;
      const thickness = 0.04 + Math.random() * 0.06; // Varied thicknesses
      const startAngle = Math.random() * Math.PI * 2;
      const arcLength = (Math.PI / 3) + Math.random() * (Math.PI / 1.5); // Longer, majestic swooshes
      const color = colors[Math.floor(Math.random() * colors.length)];
      
      return {
        id: Date.now() + i,
        radius,
        thickness,
        startAngle,
        arcLength,
        color,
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
