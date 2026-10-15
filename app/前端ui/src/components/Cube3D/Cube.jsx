import React, { useRef } from 'react';
import * as THREE from 'three';
import { Canvas, events as createPointerEvents, useThree } from '@react-three/fiber';
import { OrbitControls, ContactShadows } from '@react-three/drei';
import { useCubeStore } from '../../store/useCubeStore';
import { Cubie } from './Cubie';
import { SpeedLines } from './SpeedLines';
import { normalizeCubieState } from '../../lib/cubeLogic';
import gsap from 'gsap';

const DEFAULT_CAMERA_POSITION = new THREE.Vector3(5, 4, 6);
const DEFAULT_TARGET = new THREE.Vector3(0, 0, 0);

const createSafePointerEvents = (store) => {
  const eventManager = createPointerEvents(store);
  return {
    ...eventManager,
    connect: (target) => {
      if (!target?.addEventListener) return;
      eventManager.connect(target);
    },
  };
};

const getFocusCameraPosition = (viewFocus, groupRotation) => {
  if (viewFocus?.type !== 'f2l-slot' || !Array.isArray(viewFocus.targetPosition)) {
    return DEFAULT_CAMERA_POSITION.clone();
  }

  const slotDirection = new THREE.Vector3(...viewFocus.targetPosition);
  if (slotDirection.lengthSq() < 0.01) return DEFAULT_CAMERA_POSITION.clone();

  slotDirection.applyEuler(new THREE.Euler(...groupRotation));
  slotDirection.y = 0;
  if (slotDirection.lengthSq() < 0.01) return DEFAULT_CAMERA_POSITION.clone();
  slotDirection.normalize();

  return new THREE.Vector3(slotDirection.x * 7, 4.2, slotDirection.z * 7);
};

const AutoResetControls = ({ viewFocus, groupRotation }) => {
  const { camera } = useThree();
  const controlsRef = useRef();
  const tweenRef = useRef(null);
  const returnTimerRef = useRef(null);
  const isMountedRef = useRef(true);
  const isAutoResetView = useCubeStore(s => s.isAutoResetView);

  const clearReturnTimer = () => {
    if (returnTimerRef.current) {
      window.clearTimeout(returnTimerRef.current);
      returnTimerRef.current = null;
    }
  };

  const moveCameraTo = (endPos, options = {}) => {
    if (!isMountedRef.current || !controlsRef.current?.target) return;
    if (tweenRef.current) tweenRef.current.kill();
    
    const currentPos = camera.position.clone();
    const currentTarget = controlsRef.current.target.clone();
    const offset = currentPos.clone().sub(currentTarget);
    const startSpherical = new THREE.Spherical().setFromVector3(offset);
    
    const endTarget = options.target || DEFAULT_TARGET;
    const endOffset = endPos.clone().sub(endTarget);
    const endSpherical = new THREE.Spherical().setFromVector3(endOffset);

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
      duration: options.duration ?? 0.95,
      delay: options.delay ?? 0,
      ease: options.ease || 'power3.out',
      onUpdate: () => {
        if (!isMountedRef.current || !controlsRef.current?.target) {
          tweenRef.current?.kill();
          tweenRef.current = null;
          return;
        }
        controlsRef.current.target.set(proxy.targetX, proxy.targetY, proxy.targetZ);
        const newOffset = new THREE.Vector3().setFromSphericalCoords(proxy.radius, proxy.phi, proxy.theta);
        camera.position.copy(controlsRef.current.target).add(newOffset);
        controlsRef.current.update();
      }
    });
  };

  const resetCamera = (options = {}) => {
    moveCameraTo(DEFAULT_CAMERA_POSITION.clone(), {
      duration: options.duration ?? 1.2,
      delay: options.delay ?? 0,
      ease: options.ease || 'elastic.out(1, 0.65)',
    });
  };

  React.useEffect(() => {
    const handleForceReset = () => {
      clearReturnTimer();
      resetCamera();
    };
    window.addEventListener('reset-cube-view', handleForceReset);
    return () => {
      window.removeEventListener('reset-cube-view', handleForceReset);
    };
  }, [isAutoResetView]);

  React.useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      clearReturnTimer();
      if (tweenRef.current) {
        tweenRef.current.kill();
        tweenRef.current = null;
      }
    };
  }, []);

  React.useEffect(() => {
    if (!isAutoResetView || !controlsRef.current) return;
    clearReturnTimer();
    if (viewFocus?.type === 'f2l-slot') {
      moveCameraTo(getFocusCameraPosition(viewFocus, groupRotation), {
        duration: 0.85,
        ease: 'power2.inOut',
      });
    } else {
      resetCamera({ duration: 1.1 });
    }
  }, [isAutoResetView, viewFocus?.key, groupRotation?.join(',')]);

  const handleStart = () => {
    clearReturnTimer();
    if (tweenRef.current) tweenRef.current.kill();
  };

  const handleEnd = () => {
    clearReturnTimer();
    if (!isAutoResetView) return;

    returnTimerRef.current = window.setTimeout(() => {
      returnTimerRef.current = null;
      if (!isMountedRef.current || !isAutoResetView) return;

      if (viewFocus?.type === 'f2l-slot') {
        moveCameraTo(getFocusCameraPosition(viewFocus, groupRotation), {
          duration: 0.85,
          ease: 'power2.out',
        });
      } else {
        resetCamera();
      }
    }, 1000);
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
    ? activeBranch.fullSnapshots?.[currentIndex]
    : snapshots[currentIndex];

  const isHighlightMode = useCubeStore(state => state.isHighlightMode);
  const isGrayscaleMode = useCubeStore(state => state.isGrayscaleMode);
  
  if (!currentSnapshot || !Array.isArray(currentSnapshot.state)) return null;

  const visibleCubies = normalizeCubieState(currentSnapshot.state);

  return (
    <div style={{ width: '100%', height: '100%' }}>
      <Canvas camera={{ position: [5, 4, 6], fov: 45 }} events={createSafePointerEvents}>
        {/* Disciplined Studio Lighting for Mecha Geometry */}
        <ambientLight intensity={0.25} />
        <directionalLight position={[10, 15, 10]} intensity={1.8} castShadow />
        <directionalLight position={[-5, -5, -5]} intensity={0.3} />
        
        {/* The Cube Group */}
        <group position={[0, -0.5, 0]} scale={0.80} rotation={groupRotation}>
          <SpeedLines move={currentSnapshot.move} />
          {visibleCubies.map((cubieData) => {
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

        <AutoResetControls
          viewFocus={currentSnapshot.viewFocus}
          groupRotation={groupRotation}
        />
      </Canvas>
    </div>
  );
};
