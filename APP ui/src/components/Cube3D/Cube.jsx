import React, { useRef } from 'react';
import { Canvas, useThree } from '@react-three/fiber';
import { OrbitControls, ContactShadows } from '@react-three/drei';
import { useCubeStore } from '../../store/useCubeStore';
import { Cubie } from './Cubie';
import { SpeedLines } from './SpeedLines';
import gsap from 'gsap';

const AutoResetControls = () => {
  const { camera } = useThree();
  const controlsRef = useRef();

  const handleEnd = () => {
    // Animate camera back to initial position [5, 4, 6]
    gsap.to(camera.position, {
      x: 5, y: 4, z: 6,
      duration: 1,
      ease: "power3.out",
      onUpdate: () => controlsRef.current?.update()
    });
    // Animate controls target back to center [0, 0, 0]
    if (controlsRef.current) {
      gsap.to(controlsRef.current.target, {
        x: 0, y: 0, z: 0,
        duration: 1,
        ease: "power3.out"
      });
    }
  };

  return (
    <OrbitControls 
      ref={controlsRef}
      enablePan={false} 
      minDistance={4} 
      maxDistance={15}
      onEnd={handleEnd}
    />
  );
};

export const Cube = () => {
  const snapshots = useCubeStore(state => state.snapshots);
  const currentIndex = useCubeStore(state => state.currentIndex);
  
  const currentSnapshot = snapshots[currentIndex];
  
  if (!currentSnapshot) return null;

  return (
    <div style={{ width: '100%', height: '100%' }}>
      <Canvas camera={{ position: [5, 4, 6], fov: 45 }}>
        {/* Disciplined Studio Lighting for Mecha Geometry */}
        <ambientLight intensity={0.25} />
        <directionalLight position={[10, 15, 10]} intensity={1.8} castShadow />
        <directionalLight position={[-5, -5, -5]} intensity={0.3} />
        
        {/* The Cube Group */}
        <group position={[0, -0.5, 0]}>
          <SpeedLines move={currentSnapshot.move} />
          {currentSnapshot.state.map((cubieData) => (
            <Cubie 
              key={cubieData.id} 
              data={cubieData} 
              phase={currentSnapshot.phase} 
              activePieceIds={currentSnapshot.activePieceIds || []} 
              flashPieces={currentSnapshot.flashPieces || []}
              move={currentSnapshot.move}
            />
          ))}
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
