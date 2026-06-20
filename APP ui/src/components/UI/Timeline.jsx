import React, { useEffect, useRef } from 'react';
import { useCubeStore } from '../../store/useCubeStore';
import './Timeline.css';

export const Timeline = () => {
  const snapshots = useCubeStore(state => state.snapshots);
  const currentIndex = useCubeStore(state => state.currentIndex);
  const setCurrentIndex = useCubeStore(state => state.setCurrentIndex);
  
  const containerRef = useRef(null);

  // Auto-scroll to active node
  useEffect(() => {
    if (containerRef.current) {
      const activeNode = containerRef.current.querySelector('.active');
      if (activeNode) {
        activeNode.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'center' });
      }
    }
  }, [currentIndex]);

  const handleNodeClick = (index) => {
    setCurrentIndex(index);
    // Play click sound placeholder
    playClickSound();
  };

  const playClickSound = () => {
    // Simple Web Audio API beep for placeholder block dropping sound
    try {
      const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const oscillator = audioCtx.createOscillator();
      const gainNode = audioCtx.createGain();
      oscillator.type = 'triangle';
      oscillator.frequency.setValueAtTime(200, audioCtx.currentTime);
      oscillator.frequency.exponentialRampToValueAtTime(50, audioCtx.currentTime + 0.1);
      gainNode.gain.setValueAtTime(0.5, audioCtx.currentTime);
      gainNode.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + 0.1);
      oscillator.connect(gainNode);
      gainNode.connect(audioCtx.destination);
      oscillator.start();
      oscillator.stop(audioCtx.currentTime + 0.1);
    } catch (e) {
      console.log('Audio error', e);
    }
  };

  return (
    <div className="timeline-container" ref={containerRef}>
      <div className="timeline-labels">
        <span>Timeline Progress</span>
      </div>
      <div className="timeline-track">
        <div className="timeline-line"></div>
        {snapshots.map((snapshot, index) => {
          let classes = `timeline-node phase-${snapshot.phase.toLowerCase()}`;
          if (index === currentIndex) classes += ' active';
          if (!snapshot.isOptimal && index !== 0) classes += ' suboptimal';

          return (
            <div 
              key={index} 
              className={classes}
              onClick={() => handleNodeClick(index)}
              title={`Phase: ${snapshot.phase}\nMove: ${snapshot.move}\nOptimal: ${snapshot.isOptimal}`}
            >
              {snapshot.move === 'Start' ? 'S' : snapshot.move}
            </div>
          );
        })}
      </div>
    </div>
  );
};
