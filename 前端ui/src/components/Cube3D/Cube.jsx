import React, { useRef } from 'react';
import * as THREE from 'three';
import { Canvas, useThree } from '@react-three/fiber';
import { OrbitControls, ContactShadows } from '@react-three/drei';
import { useCubeStore } from '../../store/useCubeStore';
import { Cubie } from './Cubie';
import { SpeedLines } from './SpeedLines';
import gsap from 'gsap';

const AutoResetControls = () => {
  const { camera } = useThree();
  const controlsRef = useRef();
  const tweenRef = useRef(null);
  const isAutoResetView = useCubeStore(s => s.isAutoResetView);

  const resetCamera = () => {
    if (!controlsRef.current) return;
    if (tweenRef.current) tweenRef.current.kill();
    
    const currentPos = camera.position.clone();
    const currentTarget = controlsRef.current.target.clone();
    const offset = currentPos.clone().sub(currentTarget);
    const startSpherical = new THREE.Spherical().setFromVector3(offset);
    
    const endTarget = new THREE.Vector3(0, 0, 0);
    const endPos = new THREE.Vector3(5, 4, 6);
    const endOffset = endPos.clone().sub(endTarget);
    const endSpherical = new THREE.Spherical().setFromVector3(endOffset);

    // Animate back to the initial zoom level
    // (do not overwrite endSpherical.radius with startSpherical.radius)

    // Shortest path for theta
    let diff = endSpherical.theta - startSpherical.theta;
    if (diff > Math.PI) endSpherical.theta -= 2 * Math.PI;
    if (diff < -Math.PI) endSpherical.theta += 2 * Math.PI;

    const proxy = {
      radius: startSpherical.radius,
      phi: startSpherical.phi,
      theta: startSpherical.theta,
      targetX: currentTarget.x,
      targetY: currentTarget.y,
      targetZ: currentTarget.z
    };

    tweenRef.current = gsap.to(proxy, {
      radius: endSpherical.radius,
      phi: endSpherical.phi,
      theta: endSpherical.theta,
      targetX: endTarget.x,
      targetY: endTarget.y,
      targetZ: endTarget.z,
      duration: 1.8,
      delay: isAutoResetView ? 1 : 0, // No delay if forced
      ease: "elastic.out(1, 0.6)",
      onUpdate: () => {
        controlsRef.current.target.set(proxy.targetX, proxy.targetY, proxy.targetZ);
        const newOffset = new THREE.Vector3().setFromSphericalCoords(proxy.radius, proxy.phi, proxy.theta);
        camera.position.copy(controlsRef.current.target).add(newOffset);
        controlsRef.current.update();
      }
    });
  };

  React.useEffect(() => {
    const handleForceReset = () => resetCamera();
    window.addEventListener('reset-cube-view', handleForceReset);
    return () => window.removeEventListener('reset-cube-view', handleForceReset);
  }, [isAutoResetView]);

  const handleStart = () => {
    if (tweenRef.current) tweenRef.current.kill();
  };

  const handleEnd = () => {
    if (isAutoResetView) {
      resetCamera();
    }
  };

  return (
    <OrbitControls 
      ref={controlsRef}
      enablePan={false} 
      minDistance={4} 
      maxDistance={15}
      onStart={handleStart}
      onEnd={handleEnd}
    />
  );
};

export const Cube = () => {
  const snapshots = useCubeStore(state => state.snapshots);
  const currentIndex = useCubeStore(state => state.currentIndex);
  const activeBranch = useCubeStore(state => state.activeBranch);
  const groupRotation = useCubeStore(state => state.groupRotation) || [0, 0, 0];
  
  const currentSnapshot = activeBranch && currentIndex >= activeBranch.startIndex
    ? activeBranch.fullSnapshots[currentIndex]
    : snapshots[currentIndex];

  const isHighlightMode = useCubeStore(state => state.isHighlightMode);
  const isGrayscaleMode = useCubeStore(state => state.isGrayscaleMode);
  
  if (!currentSnapshot) return null;

  return (
    <div style={{ width: '100%', height: '100%' }}>
      <Canvas camera={{ position: [5, 4, 6], fov: 45 }}>
        {/* Disciplined Studio Lighting for Mecha Geometry */}
        <ambientLight intensity={0.25} />
        <directionalLight position={[10, 15, 10]} intensity={1.8} castShadow />
        <directionalLight position={[-5, -5, -5]} intensity={0.3} />
        
        {/* The Cube Group */}
        <group position={[0, -0.5, 0]} scale={0.80} rotation={groupRotation}>
          <SpeedLines move={currentSnapshot.move} />
          {currentSnapshot.state.map((cubieData) => {
            const initialPosKey = cubieData.initialPos.join(',');
            const level = currentSnapshot.pieceLevels ? currentSnapshot.pieceLevels[initialPosKey] : 2;
            return (
              <Cubie 
                key={cubieData.id} 
                data={cubieData} 
                level={level}
                isHighlightMode={isHighlightMode}
                isGrayscaleMode={isGrayscaleMode}
                move={currentSnapshot.move}
              />
            );
          })}
        </group>

        {/* Contact Shadow for Apple Space Lab float effect */}
        <ContactShadows 
          position={[0, -2.5, 0]} 
          opacity={0.4} 
          scale={10} 
          blur={2.5} 
          far={4} 
          color="#808080"
        />

        <AutoResetControls />
      </Canvas>
    </div>
  );
};
