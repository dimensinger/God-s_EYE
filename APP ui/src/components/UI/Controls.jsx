import React, { useState, useEffect, useRef } from 'react';
import { useCubeStore } from '../../store/useCubeStore';
import { Play, Pause, SkipBack, SkipForward, Check } from 'lucide-react';
import gsap from 'gsap';
import './Controls.css';

export const Controls = () => {
  const [solve, setSolve] = useState("R U R' U' R U R' U'");
  const [isPlaying, setIsPlaying] = useState(false);
  
  const nextStep = useCubeStore(state => state.nextStep);
  const prevStep = useCubeStore(state => state.prevStep);
  const setFormula = useCubeStore(state => state.setFormula);
  const animationSpeed = useCubeStore(state => state.animationSpeed);
  const setAnimationSpeed = useCubeStore(state => state.setAnimationSpeed);
  const currentIndex = useCubeStore(state => state.currentIndex);
  const snapshots = useCubeStore(state => state.snapshots);

  const applyBtnRef = useRef(null);

  // Playback logic
  useEffect(() => {
    let timer;
    if (isPlaying && currentIndex < snapshots.length - 1) {
      const currentSnapshot = snapshots[currentIndex];
      const hasFlash = currentSnapshot.flashPieces && currentSnapshot.flashPieces.length > 0;
      
      // Normal delay: 500ms. Bullet time delay: 2000ms.
      const delay = hasFlash ? (2000 / animationSpeed) : (500 / animationSpeed);
      
      timer = setTimeout(() => {
        nextStep();
      }, delay);
    } else if (currentIndex >= snapshots.length - 1) {
      setIsPlaying(false);
    }
    return () => clearTimeout(timer);
  }, [isPlaying, currentIndex, animationSpeed, snapshots.length, nextStep, snapshots]);

  const handleApply = (e) => {
    // Shatter effect on the button
    if (applyBtnRef.current) {
      const btn = applyBtnRef.current;
      gsap.to(btn, {
        scale: 0.9,
        duration: 0.1,
        yoyo: true,
        repeat: 1,
        onComplete: () => {
          // Add some particle divs for shatter (simplified here)
          const rect = btn.getBoundingClientRect();
          for(let i=0; i<5; i++) {
            const particle = document.createElement('div');
            particle.style.position = 'absolute';
            particle.style.left = `${e.clientX}px`;
            particle.style.top = `${e.clientY}px`;
            particle.style.width = '8px';
            particle.style.height = '8px';
            particle.style.backgroundColor = '#00f0ff';
            particle.style.pointerEvents = 'none';
            document.body.appendChild(particle);
            
            gsap.to(particle, {
              x: (Math.random() - 0.5) * 100,
              y: (Math.random() - 0.5) * 100,
              opacity: 0,
              duration: 0.5 + Math.random() * 0.5,
              onComplete: () => document.body.removeChild(particle)
            });
          }
        }
      });
    }

    setFormula(solve);
    setIsPlaying(false);
  };

  return (
    <div className="controls-container">
      <div className="input-group">
        <label className="input-label">Solve Formula (e.g. CFOP)</label>
        <input 
          className="formula-input" 
          value={solve} 
          onChange={(e) => setSolve(e.target.value)}
          placeholder="e.g. R U R' U'"
        />
      </div>

      <button className="btn-primary" ref={applyBtnRef} onClick={handleApply} style={{ alignSelf: 'flex-start' }}>
        <Check size={18} /> Apply Formulas
      </button>

      <div className="playback-controls">
        <div style={{ display: 'flex', gap: '10px' }}>
          <button className="btn-icon" onClick={prevStep}><SkipBack size={18} /></button>
          <button className="btn-icon" onClick={() => setIsPlaying(!isPlaying)}>
            {isPlaying ? <Pause size={18} /> : <Play size={18} />}
          </button>
          <button className="btn-icon" onClick={nextStep}><SkipForward size={18} /></button>
        </div>
        
        <div className="speed-control">
          <span>Speed: {animationSpeed}x</span>
          <input 
            type="range" 
            className="speed-slider" 
            min="0.5" 
            max="3" 
            step="0.5" 
            value={animationSpeed} 
            onChange={(e) => setAnimationSpeed(parseFloat(e.target.value))} 
          />
        </div>
      </div>
    </div>
  );
};
