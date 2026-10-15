import React, { useEffect, useRef } from 'react';
import { useCubeStore } from '../../store/useCubeStore';
import './Timeline.css';

// Phase color mapping
const PHASE_COLORS = {
  C: '#47B881',
  F: '#4A90D9',
  O: '#9B59B6',
  P: '#E67E22',
  Init: '#95A5A6',
  Solved: '#47B881',
};

const BRANCH_COLOR = '#E8834A';

export const Timeline = () => {
  const snapshots = useCubeStore(s => s.snapshots);
  const currentIndex = useCubeStore(s => s.currentIndex);
  const activeBranch = useCubeStore(s => s.activeBranch);
  const setCurrentIndex = useCubeStore(s => s.setCurrentIndex);
  const setFormula = useCubeStore(s => s.setFormula);
  const currentFormula = useCubeStore(s => s.currentFormula);
  const originalFormula = useCubeStore(s => s.originalFormula);
  const aiRecommendations = useCubeStore(s => s.aiRecommendations);
  const aiNodeMark = useCubeStore(s => s.aiNodeMark);
  const scrollRef = useRef(null);

  // Auto-scroll to active node
  useEffect(() => {
    if (scrollRef.current) {
      const activeEl = scrollRef.current.querySelector('.timeline-node.active, .branch-node.active');
      if (activeEl) {
        const container = scrollRef.current;
        const containerRect = container.getBoundingClientRect();
        const elRect = activeEl.getBoundingClientRect();
        const scrollTarget = container.scrollLeft + (elRect.left - containerRect.left) - (containerRect.width / 2) + (elRect.width / 2);
        container.scrollTo({ left: scrollTarget, behavior: 'smooth' });
      }
    }
  }, [currentIndex]);

  const totalSteps = Math.max(0, snapshots.length - 1);
  const isViewingBranch = currentFormula !== originalFormula;

  return (
    <div className="timeline-bar">
      {/* Background Layer */}
      <div className="timeline-bg" />

      {/* Grass Decoration Layer (Below text, above background) */}
      <img 
        src="/assets/grass-bottom.png" 
        alt=""
        style={{
          position: 'absolute',
          bottom: -16, /* Account for timeline margin-bottom */
          left: '-7.5%',
          width: '115%',
          pointerEvents: 'none',
          zIndex: 1,
          transform: 'translateY(8%)'
        }}
      />

      {/* Header */}
      <div className="timeline-header" style={{ position: 'relative', zIndex: 2 }}>
        <div style={{ display: 'flex', alignItems: 'center' }}>
          <h3>步骤节点 <span className="step-badge">( {totalSteps} 步 )</span></h3>
          {isViewingBranch && (
            <button 
              className="exit-branch-btn" 
              onClick={() => setFormula(originalFormula)}
              style={{ marginLeft: '12px', fontSize: '11px', padding: '2px 8px', borderRadius: '12px', border: '1px solid #E8834A', background: '#FFF0E5', color: '#E8834A', cursor: 'pointer', fontWeight: 600 }}
            >
              🔙 返回主干
            </button>
          )}
        </div>
      </div>

      {/* Scrollable Track */}
      <div className="timeline-scroll-area" style={{ position: 'relative', zIndex: 2 }} ref={scrollRef}>
        <div className="timeline-track">
          {snapshots.map((snap, idx) => {
            const phaseColor = PHASE_COLORS[snap.phase] || PHASE_COLORS.Init;
            const isMainActive = (!activeBranch && idx === currentIndex) || (activeBranch && idx === activeBranch.startIndex);
            const isStart = snap.move === 'Start';
            const isLast = idx === snapshots.length - 1;
            const recommendation = aiRecommendations?.find(r => r.index === idx);
            const isRecommended = !!recommendation;
            const isAIMarked = aiNodeMark?.type !== 'branch' && aiNodeMark?.index === idx;
            const aiSavedMoves = Math.max(0, aiNodeMark?.savedMoves || 0);

            return (
              <div
                className={`timeline-column ${isAIMarked ? 'ai-solve-column' : ''} ${snap.branch ? 'has-branch' : ''}`}
                key={idx}
              >
                {/* Node row: node + connector */}
                <div className="node-row">
                  <div
                    className={`timeline-node ${isMainActive ? 'active' : ''} ${isRecommended ? 'ai-recommend-node' : ''} ${isAIMarked ? 'ai-solve-marked-node' : ''} phase-${snap.phase}`}
                    style={{
                      '--phase-color': phaseColor
                    }}
                    onClick={() => {
                      useCubeStore.getState().switchBranch(null);
                      setCurrentIndex(idx);
                    }}
                    title={`Phase: ${snap.phase}`}
                  >
                    {/* Step number moved INSIDE node */}
                    <span className="step-number" style={{ visibility: isStart ? 'hidden' : 'visible' }}>{idx}</span>

                    {isStart ? '⬡' : snap.move}
                    {isAIMarked && (
                      <div
                        className="ai-solve-temp-badge"
                        title={aiNodeMark?.message || 'AI 求解结果'}
                      >
                        省{aiSavedMoves}步
                      </div>
                    )}
                    {isRecommended && (
                      <div 
                        className="ai-recommend-badge"
                        title={recommendation.message || `该节点可节省 ${recommendation.savedMoves} 步`}
                      >
                        节省{recommendation.savedMoves}步
                      </div>
                    )}

                    {snap.branch && (
                      <div className="branch-area">
                        <div className="branch-elbow"></div>
                        <div className="branch-track">
                          {snap.branch.moves.map((bMove, bIdx) => {
                            const targetIdx = idx + 1 + bIdx;
                            const branchSnap = snap.branch.fullSnapshots[targetIdx];
                            const branchPhase = branchSnap ? branchSnap.phase : 'P';
                            const isBranchActive = activeBranch && activeBranch.startIndex === idx && currentIndex === targetIdx;
                            const isBranchAIMarked = aiNodeMark?.type === 'branch' && aiNodeMark.branchStartIndex === idx && aiNodeMark.index === targetIdx;
                            const branchPhaseColor = PHASE_COLORS[branchPhase] || BRANCH_COLOR;
                            
                            return (
                              <React.Fragment key={bIdx}>
                                <div 
                                  className={`branch-node ${isBranchActive ? 'active' : ''} ${isBranchAIMarked ? 'ai-solve-marked-node' : ''} phase-${branchPhase}`}
                                  style={{
                                    '--phase-color': branchPhaseColor
                                  }}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    useCubeStore.getState().switchBranch(snap.branch, idx);
                                    setCurrentIndex(targetIdx);
                                  }}
                                >
                                  {bMove}
                                  {isBranchAIMarked && (
                                    <div
                                      className="ai-solve-temp-badge branch-ai-solve-temp-badge"
                                      title={aiNodeMark?.message || 'AI 求解结果'}
                                    >
                                      省{aiSavedMoves}步
                                    </div>
                                  )}
                                </div>
                                {bIdx < snap.branch.moves.length - 1 && (
                                  <div className="branch-connector">
                                    <div className="connector-line" style={{ background: BRANCH_COLOR }}></div>
                                    <div className="connector-dot" style={{ borderColor: BRANCH_COLOR }}></div>
                                    <div className="connector-line" style={{ background: BRANCH_COLOR }}></div>
                                  </div>
                                )}
                              </React.Fragment>
                            );
                          })}
                          <div className="branch-ellipsis">...</div>
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Connector line + dot to next node */}
                  {!isLast && (
                    <div className="connector">
                      <div className="connector-line" style={{ background: phaseColor }}></div>
                      <div className="connector-dot" style={{ borderColor: phaseColor }}></div>
                      <div className="connector-line" style={{ background: phaseColor }}></div>
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
