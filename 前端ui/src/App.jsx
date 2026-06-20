import React, { useEffect, useMemo, useState, useCallback, useRef } from 'react';
import { BrowserRouter as Router, Routes, Route, NavLink } from 'react-router-dom';
import {
  Home, Dumbbell, BookOpen,
  Bell, HelpCircle, Settings,
  ScanLine, PlayCircle, PieChart,
  ChevronRight, ChevronDown, RotateCcw, Box,
  SkipBack, Play, Pause, SkipForward,
  ChevronLeft,
  Upload, Camera, Loader,
  Zap, Wand2, Plus, Sun
} from 'lucide-react';
import { Cube } from './components/Cube3D/Cube';
import { Timeline } from './components/UI/Timeline';
import { useCubeStore } from './store/useCubeStore';
import './App.css';

/* ═══════════════════════════════════════════════════════════
   Left Sidebar: Feature Card (Expandable)
   ═══════════════════════════════════════════════════════════ */
const FeatureCard = ({ icon, title, desc, color = '#4A7FE5', children, onClickAction, className = '' }) => {
  const [expanded, setExpanded] = useState(false);
  const cardRef = useRef(null);

  useEffect(() => {
    if (!expanded) return;
    const handleClickOutside = (e) => {
      if (cardRef.current && !cardRef.current.contains(e.target)) {
        setExpanded(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, [expanded]);

  const handleClick = () => {
    if (onClickAction) {
      onClickAction();
    } else {
      setExpanded(prev => !prev);
    }
  };

  return (
    <div className={`feature-card ${className}`.trim()} ref={cardRef} onClick={handleClick} style={{ cursor: 'pointer' }}>
      <div className="card-header">
        <div className="card-icon" style={{ background: `${color}15` }}>
          {React.cloneElement(icon, { size: 22, color })}
        </div>
        <div className="card-title-row">
          <span className="card-title" style={{ color }}>{title}</span>
          {!onClickAction && (
            expanded
              ? <ChevronDown size={16} color={color} />
              : <ChevronRight size={16} color={color} />
          )}
        </div>
      </div>
      <p className="card-desc">{desc}</p>
      {expanded && !onClickAction && children && <div className="card-expand" onClick={e => e.stopPropagation()}>{children}</div>}
    </div>
  );
};

/* ═══════════════════════════════════════════════════════════
   Left Card 1: 识别求解 (Scan/Upload)
   ═══════════════════════════════════════════════════════════ */
const ScanCard = () => {
  const [subTab, setSubTab] = useState('video'); // 'video' | 'formula'
  const [uploadState, setUploadState] = useState('idle'); // idle | uploading | processing | done | error
  const [progressMsg, setProgressMsg] = useState('');
  const [progressPercent, setProgressPercent] = useState(0);
  const [hexaState, setHexaState] = useState(null);
  const fileInputRef = useRef(null);
  
  const setInitialStateFromColors = useCubeStore(s => s.setInitialStateFromColors);
  const isComputing = useCubeStore(s => s.isComputing);

  const setFormula = useCubeStore(s => s.setFormula);
  const currentFormula = useCubeStore(s => s.currentFormula);
  const [isMapped, setIsMapped] = useState(false);
  const [localFormula, setLocalFormula] = useState("");

  useEffect(() => {
    setLocalFormula(currentFormula);
  }, [currentFormula]);

  const pollJob = async (jobId) => {
    try {
      const res = await fetch(`http://127.0.0.1:8765/api/jobs/${jobId}`);
      if (!res.ok) throw new Error("Job not found");
      const data = await res.json();
      
      if (data.status === 'done') {
        setUploadState('done');
        setProgressMsg('分析完成');
        setProgressPercent(100);
        if (data.result?.final_state?.hexahedron_state) {
          setHexaState(data.result.final_state.hexahedron_state);
          setIsMapped(false);
        } else {
          setUploadState('error');
          setProgressMsg('未能成功识别魔方状态');
        }
      } else if (data.status === 'error') {
        setUploadState('error');
        setProgressMsg(`分析失败: ${data.message}`);
      } else {
        const pct = data.progress ? Math.round(data.progress * 100) : 0;
        setProgressPercent(pct);
        setProgressMsg(data.message || '分析中...');
        setTimeout(() => pollJob(jobId), 1000);
      }
    } catch (e) {
      setUploadState('error');
      setProgressMsg('网络错误或后端断开');
    }
  };

  const handleUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    
    setUploadState('uploading');
    setProgressMsg('正在上传...');
    setProgressPercent(0);
    setHexaState(null);
    setIsMapped(false);

    const formData = new FormData();
    formData.append('video', file);

    try {
      const res = await fetch('http://127.0.0.1:8765/api/process', {
        method: 'POST',
        body: formData
      });
      if (!res.ok) throw new Error('上传失败');
      const data = await res.json();
      setUploadState('processing');
      pollJob(data.job_id);
    } catch (err) {
      setUploadState('error');
      setProgressMsg('上传失败，请检查后端是否运行');
    }
    
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleSolve = () => {
    if (currentFormula) {
      setFormula(currentFormula);
    }
  };

  const handleFormulaSubmit = () => {
    if (localFormula.trim() && !isComputing) {
      setFormula(localFormula.trim());
    }
  };

  return (
    <FeatureCard icon={<ScanLine />} title="识别求解" desc={"扫描初始状态求解"} className="scan-feature-card">
      <div className="sub-tab-header">
        <button 
          className={`sub-tab-btn ${subTab === 'video' ? 'active' : ''}`}
          onClick={(e) => { e.stopPropagation(); setSubTab('video'); }}
        >
          上传视频识别
        </button>
        <button 
          className={`sub-tab-btn ${subTab === 'formula' ? 'active' : ''}`}
          onClick={(e) => { e.stopPropagation(); setSubTab('formula'); }}
        >
          输入公式求解
        </button>
      </div>

      {subTab === 'video' ? (
        <>
          <input 
            type="file" 
            accept="video/*" 
            style={{ display: 'none' }} 
            ref={fileInputRef} 
            onChange={handleUpload} 
          />
          
          {uploadState === 'idle' || uploadState === 'error' ? (
            <>
              {uploadState === 'error' && <div style={{ color: '#ef4444', fontSize: '11px', marginBottom: '8px' }}>{progressMsg}</div>}
              <button className="card-expand-btn" onClick={() => fileInputRef.current?.click()}>
                <Upload size={13} />
                选择视频并识别
              </button>
            </>
          ) : uploadState === 'done' ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              <div style={{ fontSize: '12px', color: '#10b981', display: 'flex', alignItems: 'center', gap: '4px' }}>
                <Box size={14} /> 状态识别成功！
              </div>
              
              {!isMapped ? (
                <button 
                  className="formula-submit-btn" 
                  onClick={() => {
                    setInitialStateFromColors(hexaState);
                    setIsMapped(true);
                  }}
                  disabled={isComputing}
                  style={{ 
                    opacity: isComputing ? 0.7 : 1, 
                    display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '6px',
                    background: 'linear-gradient(135deg, #10b981 0%, #059669 100%)',
                    color: 'white', border: 'none', padding: '8px 10px', borderRadius: '8px', cursor: 'pointer', fontWeight: 600
                  }}
                >
                  {isComputing ? <><Loader size={13} className="spin" /> 映射中...</> : <><RotateCcw size={13}/> 映射打乱状态</>}
                </button>
              ) : (
                <button 
                  className="formula-submit-btn" 
                  onClick={handleSolve}
                  disabled={isComputing}
                  style={{ 
                    opacity: isComputing ? 0.7 : 1, 
                    display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '6px',
                    background: 'linear-gradient(135deg, #4A7FE5 0%, #355EB5 100%)',
                    color: 'white', border: 'none', padding: '8px 10px', borderRadius: '8px', cursor: 'pointer', fontWeight: 600
                  }}
                >
                  {isComputing ? <><Loader size={13} className="spin" /> 求解中...</> : <><Play size={13}/> 生成求解动画</>}
                </button>
              )}

              <button 
                onClick={() => {
                  setUploadState('idle');
                  setProgressMsg('');
                  setProgressPercent(0);
                  setIsMapped(false);
                  if (fileInputRef.current) fileInputRef.current.value = '';
                  useCubeStore.getState().resetStore();
                }}
                style={{
                  display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '6px',
                  background: 'transparent', color: '#8899AA', border: '1px solid #E8EDF2', 
                  padding: '8px', borderRadius: '8px', cursor: 'pointer', fontSize: '11px', marginTop: '4px'
                }}
              >
                <RotateCcw size={13} /> 重新上传视频
              </button>
            </div>
          ) : (
            <div style={{ padding: '8px 0' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', color: '#666', marginBottom: '4px' }}>
                <span>{progressMsg}</span>
                <span>{progressPercent}%</span>
              </div>
              <div style={{ height: '4px', background: '#e2e8f0', borderRadius: '2px', overflow: 'hidden' }}>
                <div style={{ height: '100%', background: '#4A7FE5', width: `${progressPercent}%`, transition: 'width 0.3s' }} />
              </div>
            </div>
          )}
        </>
      ) : (
        <div className="formula-input-area">
          <textarea
            value={localFormula}
            onChange={e => setLocalFormula(e.target.value)}
            placeholder="输入复原公式 例如: R U R' U'"
            disabled={isComputing}
          />
          <button 
            className="formula-submit-btn" 
            onClick={handleFormulaSubmit}
            disabled={isComputing}
            style={{ opacity: isComputing ? 0.7 : 1, display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '6px' }}
          >
            {isComputing ? <><Loader size={13} className="spin" /> 求解中...</> : '求解公式'}
          </button>
        </div>
      )}
    </FeatureCard>
  );
};

const ReplayCard = () => {
  const [subTab, setSubTab] = useState('video'); // 'video' | 'absFormula'
  
  // Replay video mock upload state
  const [replayState, setReplayState] = useState('idle'); // idle | uploading | uploaded
  const [replayPercent, setReplayPercent] = useState(0);
  const [selectedFileName, setSelectedFileName] = useState('');
  const replayFileInputRef = useRef(null);

  const setAbsoluteFormula = useCubeStore(s => s.setAbsoluteFormula);
  const isComputing = useCubeStore(s => s.isComputing);
  const [absFormula, setAbsFormula] = useState("");

  const handleReplayUpload = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    
    setSelectedFileName(file.name);
    setReplayState('uploading');
    setReplayPercent(0);

    // Simulate file upload progress
    let currentPct = 0;
    const interval = setInterval(() => {
      currentPct += 10;
      setReplayPercent(currentPct);
      if (currentPct >= 100) {
        clearInterval(interval);
        setReplayState('uploaded');
      }
    }, 150);
  };

  const handleConfirmLoadAnimation = () => {
    const demoAbsoluteFormula = "F F R R B L U' L U' D R' D D R D' B' D B D' B D B' D B D' B' F' D D F D F' D' F U' U D' R' D R D' R' D R S' D L D' L' D' B D F' D E' U R D R' D' R' B R R D' R' D' R D R' B' D'";
    setAbsoluteFormula(demoAbsoluteFormula);
  };

  const handleCancelReplay = () => {
    setReplayState('idle');
    setReplayPercent(0);
    setSelectedFileName('');
    if (replayFileInputRef.current) replayFileInputRef.current.value = '';
  };

  const handleAbsFormulaSubmit = () => {
    if (absFormula.trim() && !isComputing) {
      setAbsoluteFormula(absFormula.trim());
    }
  };

  return (
    <FeatureCard icon={<PlayCircle />} title="视频复盘" desc={"回看完整细节，转换绝对公式"}>
      <div className="sub-tab-header">
        <button 
          className={`sub-tab-btn ${subTab === 'video' ? 'active' : ''}`}
          onClick={(e) => { e.stopPropagation(); setSubTab('video'); }}
        >
          上传视频
        </button>
        <button 
          className={`sub-tab-btn ${subTab === 'absFormula' ? 'active' : ''}`}
          onClick={(e) => { e.stopPropagation(); setSubTab('absFormula'); }}
        >
          绝对公式
        </button>
      </div>

      {subTab === 'video' ? (
        <>
          <input 
            type="file" 
            accept="video/*" 
            style={{ display: 'none' }} 
            ref={replayFileInputRef} 
            onChange={handleReplayUpload} 
          />
          
          {replayState === 'idle' ? (
            <button className="card-expand-btn" onClick={() => replayFileInputRef.current?.click()}>
              <Upload size={13} />
              选择视频上传
            </button>
          ) : replayState === 'uploading' ? (
            <div style={{ padding: '8px 0' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', color: '#666', marginBottom: '4px' }}>
                <span>视频上传中...</span>
                <span>{replayPercent}%</span>
              </div>
              <div style={{ height: '4px', background: '#e2e8f0', borderRadius: '2px', overflow: 'hidden' }}>
                <div style={{ height: '100%', background: '#4A7FE5', width: `${replayPercent}%`, transition: 'width 0.15s' }} />
              </div>
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              <div style={{ fontSize: '11px', color: '#334155', display: 'flex', flexDirection: 'column', gap: '2px' }}>
                <div style={{ fontWeight: 600, color: '#10b981' }}>✓ 上传完成！</div>
                <div style={{ color: '#8899AA', wordBreak: 'break-all' }}>文件: {selectedFileName}</div>
              </div>
              
              <div style={{ fontSize: '11px', color: '#4A5568', margin: '4px 0', background: '#F8FAFC', padding: '8px', borderRadius: '6px', border: '1px solid #E2E8F0' }}>
                已检测到绝对还原步骤。是否加载动画？
              </div>
              
              <div style={{ display: 'flex', gap: '6px' }}>
                <button 
                  className="formula-submit-btn" 
                  onClick={handleConfirmLoadAnimation}
                  disabled={isComputing}
                  style={{ 
                    flex: 1, margin: 0,
                    opacity: isComputing ? 0.7 : 1, 
                    display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '4px',
                    background: 'linear-gradient(135deg, #10b981 0%, #059669 100%)',
                    color: 'white', border: 'none', padding: '8px', borderRadius: '6px', cursor: 'pointer', fontWeight: 600, fontSize: '11px'
                  }}
                >
                  {isComputing ? <Loader size={12} className="spin" /> : <Play size={12} />}
                  加载动画
                </button>
                <button 
                  className="formula-submit-btn" 
                  onClick={handleCancelReplay}
                  style={{ 
                    flex: 1, margin: 0,
                    display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '4px',
                    background: '#F1F5F9',
                    color: '#64748B', border: '1px solid #E2E8F0', padding: '8px', borderRadius: '6px', cursor: 'pointer', fontWeight: 600, fontSize: '11px'
                  }}
                >
                  取消
                </button>
              </div>
            </div>
          )}
        </>
      ) : (
        <div className="formula-input-area">
          <textarea
            value={absFormula}
            onChange={e => setAbsFormula(e.target.value)}
            placeholder="输入物理绝对公式 进行测试"
            disabled={isComputing}
          />
          <button 
            className="formula-submit-btn" 
            onClick={handleAbsFormulaSubmit}
            disabled={isComputing}
            style={{ opacity: isComputing ? 0.7 : 1, display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '6px' }}
          >
            {isComputing ? <><Loader size={13} className="spin" /> 转换并加载中...</> : '加载绝对公式'}
          </button>
        </div>
      )}
    </FeatureCard>
  );
};

/* ═══════════════════════════════════════════════════════════
   Left Card 3: 节点分析 (shows analysis from backend)
   ═══════════════════════════════════════════════════════════ */
const PHASE_LABELS = { C: 'Cross（十字）', F: 'F2L（前两层）', 'O/P': 'OLL/PLL（顶层）', O: 'OLL', P: 'PLL', Solved: '已还原', Init: '初始状态' };
const PHASE_COLORS_MAP = { C: '#47B881', F: '#4A90D9', 'O/P': '#9B59B6', O: '#9B59B6', P: '#E67E22', Solved: '#47B881', Init: '#95A5A6' };

const AnalysisCard = () => {
  const { aiRecommendations, calculateAIRecommendations } = useCubeStore(s => s);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [hasAnalyzed, setHasAnalyzed] = useState(false);

  // 监听 timeline 切换以重置分析状态
  const activeTimelineIndex = useCubeStore(s => s.activeTimelineIndex);
  useEffect(() => {
    setHasAnalyzed(false);
  }, [activeTimelineIndex]);

  const handleAnalyze = async () => {
    setIsAnalyzing(true);
    try {
      await calculateAIRecommendations();
      setHasAnalyzed(true);
    } finally {
      setIsAnalyzing(false);
    }
  };

  const currentDesc = isAnalyzing 
    ? "分析中..." 
    : (hasAnalyzed ? `已在时间轴高亮 ${aiRecommendations?.length || 0} 个优化点` : "智能寻找最优分支节点");

  return (
    <FeatureCard 
      icon={isAnalyzing ? <Loader className="spin" /> : <PieChart />} 
      title="节点分析" 
      desc={currentDesc}
      onClickAction={handleAnalyze}
    />
  );
};

const AISolveCard = () => {
  const { generateAIFuture, aiSolveStatus } = useCubeStore(s => s);
  const [isSolving, setIsSolving] = useState(false);

  const handleSolve = async () => {
    if (isSolving) return;
    setIsSolving(true);
    setTimeout(async () => {
      await generateAIFuture();
      setIsSolving(false);
    }, 50);
  };

  return (
    <FeatureCard 
      icon={isSolving ? <Loader className="spin" color="#9B59B6" /> : <Zap color="#9B59B6" />} 
      title={isSolving ? "求解中..." : "AI 求解"} 
      desc={aiSolveStatus?.message || "生成该节点的后续最佳解法"}
      color="#9B59B6"
      onClickAction={handleSolve}
    />
  );
};

/* ═══════════════════════════════════════════════════════════
   Right Sidebar: CFOP Step Counts
   ═══════════════════════════════════════════════════════════ */
const CFOPPanel = () => {
  const snapshots = useCubeStore(s => s.snapshots);
  const activeBranch = useCubeStore(s => s.activeBranch);
  const cfopAnalysis = useCubeStore(s => s.cfopAnalysis);
  const setCurrentIndex = useCubeStore(s => s.setCurrentIndex);
  const switchBranch = useCubeStore(s => s.switchBranch);

  const targetSnaps = activeBranch ? activeBranch.fullSnapshots : snapshots;
  const normalizePhase = (phase) => {
    if (phase === 'O/P') return 'O';
    if (phase === 'Solved') return 'P';
    return phase;
  };

  const { counts, targetIndexes } = useMemo(() => {
    const c = { C: 0, F: 0, O: 0, P: 0 };
    const targets = { C: null, F: null, O: null, P: null };

    if (!activeBranch && cfopAnalysis?.milestones) {
      let previousTurnIndex = 0;
      ['C', 'F', 'O', 'P'].forEach(stage => {
        const milestone = cfopAnalysis.milestones[stage];
        const milestoneIndex = Number(milestone?.token_index);
        const milestoneTurnIndex = Number(milestone?.turn_index);
        const backendCount = cfopAnalysis.stage_turns?.[stage];
        const fallbackCount = Number.isFinite(milestoneTurnIndex)
          ? Math.max(0, milestoneTurnIndex - previousTurnIndex)
          : null;
        if (Number.isFinite(milestoneTurnIndex)) {
          previousTurnIndex = milestoneTurnIndex;
        }
        c[stage] = Number.isFinite(backendCount) ? backendCount : (fallbackCount ?? 0);
        targets[stage] = Number.isFinite(milestoneIndex) ? milestoneIndex : null;
      });
      return { counts: c, targetIndexes: targets };
    }

    if (!targetSnaps) return { counts: c, targetIndexes: targets };
    
    targetSnaps.forEach((s, idx) => {
      if (s.move === 'Start') return;
      // if it's the first step after 'Start', we can safely look back.
      const prevSnap = targetSnaps[idx - 1];
      if (!prevSnap) return;
      const phase = normalizePhase(prevSnap.phase);
      if (!['C', 'F', 'O', 'P'].includes(phase)) return;
      c[phase]++;
      if (targets[phase] === null) targets[phase] = idx;
    });
    return { counts: c, targetIndexes: targets };
  }, [activeBranch, cfopAnalysis, targetSnaps]);

  const phases = [
    { key: 'C', color: '#47B881' },
    { key: 'F', color: '#4A90D9' },
    { key: 'O', color: '#9B59B6' },
    { key: 'P', color: '#E67E22' },
  ];

  const jumpToPhase = (targetIndex) => {
    if (activeBranch && targetIndex < activeBranch.startIndex) {
      switchBranch(null);
    }
    setCurrentIndex(targetIndex);
  };

  return (
    <div className="cfop-panel">
      <div className="panel-header">
        <span className="panel-title">C/F/O/P 操作步数</span>
        <HelpCircle size={15} className="panel-help" />
      </div>
      <div className="cfop-rows-container">
        {phases.map(p => {
          const targetIndex = targetIndexes[p.key];
          const canJump = targetIndex !== null;
          return (
          <button
            type="button"
            className={`cfop-row ${canJump ? 'clickable' : 'disabled'}`}
            key={p.key}
            onClick={() => {
              if (canJump) jumpToPhase(targetIndex);
            }}
            disabled={!canJump}
            title={canJump ? `跳转到 ${p.key} 阶段第 ${targetIndex} 步` : `${p.key} 阶段暂无节点`}
          >
            <div className="cfop-badge" style={{ background: p.color }}>{p.key}</div>
            <span className="cfop-count">{counts[p.key]}</span>
          </button>
          );
        })}
      </div>
    </div>
  );
};

/* ═══════════════════════════════════════════════════════════
   Right Sidebar: Speed Control
   ═══════════════════════════════════════════════════════════ */
const SpeedPanel = () => {
  const speed = useCubeStore(s => s.animationSpeed);
  const setSpeed = useCubeStore(s => s.setAnimationSpeed);
  const options = [0.25, 0.5, 1, 1.5, 2];

  return (
    <div className="speed-panel" style={{ background: '#fff', borderRadius: '16px', padding: '16px', boxShadow: '0 2px 12px rgba(0,0,0,0.04)' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
        <span style={{ fontSize: '13px', fontWeight: 600, color: '#3A4A5A' }}>播放速度</span>
        <span style={{ fontSize: '13px', fontWeight: 600, color: '#4A7FE5' }}>{speed}x</span>
      </div>
      <div style={{ padding: '0 8px' }}>
        <input
          className="speed-slider-input"
          style={{ width: '100%', margin: 0 }}
          type="range" min={0} max={options.length - 1} step={1}
          value={options.indexOf(speed) >= 0 ? options.indexOf(speed) : 2}
          onChange={e => setSpeed(options[Number(e.target.value)])}
        />
        <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: '10px' }}>
          {options.map(opt => (
            <span 
              key={opt}
              style={{ 
                fontSize: '11px', 
                color: opt === speed ? '#4A7FE5' : '#8899AA',
                fontWeight: opt === speed ? 600 : 'normal',
                cursor: 'pointer'
              }}
              onClick={() => setSpeed(opt)}
            >
              {opt}x
            </span>
          ))}
        </div>
      </div>
    </div>
  );
};

/* ═══════════════════════════════════════════════════════════
   Right Sidebar: Playback Controls
   ═══════════════════════════════════════════════════════════ */
const PlaybackPanel = () => {
  const [isPlaying, setIsPlaying] = useState(false);
  const nextStep = useCubeStore(s => s.nextStep);
  const prevStep = useCubeStore(s => s.prevStep);
  const setCurrentIndex = useCubeStore(s => s.setCurrentIndex);
  const currentIndex = useCubeStore(s => s.currentIndex);
  const snapshots = useCubeStore(s => s.snapshots);
  const activeBranch = useCubeStore(s => s.activeBranch);
  const animationSpeed = useCubeStore(s => s.animationSpeed);

  useEffect(() => {
    let timer;
    const targetSnaps = activeBranch ? activeBranch.fullSnapshots : snapshots;
    const totalSteps = Math.max(0, targetSnaps.length - 1);
    
    if (isPlaying && currentIndex < totalSteps) {
      const snap = targetSnaps[currentIndex];
      const hasFlash = snap.flashPieces && snap.flashPieces.length > 0;
      const delay = hasFlash ? 2000 / animationSpeed : 500 / animationSpeed;
      timer = setTimeout(() => nextStep(), delay);
    } else if (currentIndex >= totalSteps) {
      setIsPlaying(false);
    }
    return () => clearTimeout(timer);
  }, [isPlaying, currentIndex, animationSpeed, snapshots, activeBranch, nextStep]);

  const targetSnaps = activeBranch ? activeBranch.fullSnapshots : snapshots;
  const totalStepsForRender = Math.max(0, targetSnaps.length - 1);

  return (
    <div className="playback-panel" style={{ padding: '12px' }}>
      <div className="playback-controls" style={{ justifyContent: 'space-between' }}>
        <button className="playback-btn" onClick={() => { setCurrentIndex(0); setIsPlaying(false); }}>
          <SkipBack size={18} />
        </button>
        <button className="playback-btn" onClick={prevStep}>
          <ChevronLeft size={20} />
        </button>
        <button className="playback-btn play-main" onClick={() => setIsPlaying(!isPlaying)}>
          {isPlaying ? <Pause size={22} /> : <Play size={22} fill="white" />}
        </button>
        <button className="playback-btn" onClick={nextStep}>
          <ChevronRight size={20} />
        </button>
        <button className="playback-btn" onClick={() => { setCurrentIndex(totalStepsForRender); setIsPlaying(false); }}>
          <SkipForward size={18} />
        </button>
      </div>
    </div>
  );
};

/* ═══════════════════════════════════════════════════════════
   Main Replay View
   ═══════════════════════════════════════════════════════════ */
const ReplayView = () => {
  const isAutoResetView = useCubeStore(s => s.isAutoResetView);
  const setAutoResetView = useCubeStore(s => s.setAutoResetView);

  return (
    <>
      <div className="main-body">
        {/* Left */}
        <aside className="left-sidebar">
          <ScanCard />
          <ReplayCard />
          <AnalysisCard />
          <AISolveCard />
        </aside>

        {/* Center */}
        <main className="center-viewport">
          <div className="sticky-note" style={{
            position: 'absolute',
            top: '0px',
            left: '16px',
            width: '160px',
            height: '130px',
            background: 'url(/assets/sticky-note.png) no-repeat center center / contain',
            zIndex: 20,
            padding: '34px 18px 15px 18px',
            display: 'flex',
            flexDirection: 'column',
            gap: '8px'
          }}>
            <div className="hint-label" style={{ fontSize: '16px', color: '#E67E22', display: 'flex', alignItems: 'center', justifyContent: 'center', fontWeight: 'bold' }}>
              提示
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', fontSize: '12px', color: '#334155', fontWeight: 600, marginTop: '8px' }}>
              <label style={{ cursor: 'pointer', display: 'flex', alignItems: 'center', gap: '6px' }}>
                <input 
                  type="checkbox" 
                  checked={useCubeStore(s => s.isHighlightMode)}
                  onChange={(e) => useCubeStore.getState().setHighlightMode(e.target.checked)}
                  style={{ accentColor: '#4A7FE5', margin: 0, width: '13px', height: '13px', cursor: 'pointer' }}
                />
                高光显示黑框
              </label>
              <label style={{ cursor: 'pointer', display: 'flex', alignItems: 'center', gap: '6px' }}>
                <input 
                  type="checkbox" 
                  checked={useCubeStore(s => s.isGrayscaleMode)}
                  onChange={(e) => useCubeStore.getState().setGrayscaleMode(e.target.checked)}
                  style={{ accentColor: '#4A7FE5', margin: 0, width: '13px', height: '13px', cursor: 'pointer' }}
                />
                灰度模式
              </label>
            </div>
          </div>
          <div className="cube-canvas-area" style={{ 
            flex: 1, 
            position: 'relative',
            background: 'url(/assets/bg-watercolor2.png) no-repeat center 80% / 100% auto',
            border: '2px solid rgba(255, 255, 255, 0.7)',
            borderRadius: '16px',
            boxShadow: 'inset 0 0 30px rgba(255, 255, 255, 0.4)'
          }}>
            <Cube />
            <button 
              className="view-toggle-btn"
              style={{
                position: 'absolute',
                bottom: '0px',
                left: '0px',
                background: isAutoResetView ? 'linear-gradient(135deg, #4A7FE5 0%, #355EB5 100%)' : '#2A3441',
                color: 'white',
                border: isAutoResetView ? 'none' : '1px solid #3A4A5A',
                padding: '4px 10px',
                borderRadius: '6px',
                fontSize: '11px',
                display: 'inline-flex',
                alignItems: 'center',
                gap: '4px',
                cursor: 'pointer',
                opacity: 0.9,
                zIndex: 20,
                width: 'fit-content',
                whiteSpace: 'nowrap'
              }}
              onClick={() => {
                const nextVal = !isAutoResetView;
                setAutoResetView(nextVal);
                if (nextVal) {
                  window.dispatchEvent(new Event('reset-cube-view'));
                }
              }}
            >
              <Box size={14} />
              <span>自动复原视角：{isAutoResetView ? '开' : '关'}</span>
              <RotateCcw size={12} />
            </button>
          </div>
        </main>

        {/* Right */}
        <aside className="right-sidebar">
          <CFOPPanel />
          <SpeedPanel />
          <PlaybackPanel />
        </aside>
      </div>

      <Timeline />
    </>
  );
};

/* ═══════════════════════════════════════════════════════════
   Placeholder
   ═══════════════════════════════════════════════════════════ */
const PlaceholderPage = ({ title }) => (
  <div className="placeholder-page">{title}</div>
);

/* ═══════════════════════════════════════════════════════════
   App Root
   ═══════════════════════════════════════════════════════════ */
function App() {
  return (
    <Router>
      <div className="app-root">
        <header className="top-nav">
          <div className="logo-section">
            <div className="logo-icon">
              <svg width="32" height="32" viewBox="0 0 32 32" fill="none">
                <circle cx="16" cy="16" r="14" stroke="#4A7FE5" strokeWidth="2" fill="#EBF2FF"/>
                <circle cx="16" cy="16" r="7" fill="#4A7FE5"/>
                <circle cx="16" cy="16" r="3" fill="white"/>
                <path d="M4 16C4 16 9 8 16 8C23 8 28 16 28 16C28 16 23 24 16 24C9 24 4 16 4 16Z" stroke="#4A7FE5" strokeWidth="1.5" fill="none"/>
              </svg>
            </div>
            <span className="logo-title">God's eye</span>
            <span className="logo-sparkle">✦</span>
          </div>

          <nav className="nav-tabs">
            <NavLink to="/" end className={({ isActive }) => `nav-tab ${isActive ? 'active' : ''}`}>
              <Home size={18} />
              <span>首页</span>
            </NavLink>
            <NavLink to="/training" className={({ isActive }) => `nav-tab ${isActive ? 'active' : ''}`}>
              <Dumbbell size={18} />
              <span>训练</span>
            </NavLink>
            <NavLink to="/formulas" className={({ isActive }) => `nav-tab ${isActive ? 'active' : ''}`}>
              <BookOpen size={18} />
              <span>公式库</span>
            </NavLink>
          </nav>

          <div className="nav-actions">
            <button className="nav-action-btn"><Bell size={18} /></button>
            <button className="nav-action-btn"><HelpCircle size={18} /></button>
            <button className="nav-action-btn"><Settings size={18} /></button>
            <div className="user-avatar"></div>
            <span className="user-level">Lv.23</span>
          </div>
        </header>

        <Routes>
          <Route path="/" element={<ReplayView />} />
          <Route path="/training" element={<PlaceholderPage title="训练" />} />
          <Route path="/formulas" element={<PlaceholderPage title="公式库" />} />
        </Routes>
      </div>
    </Router>
  );
}

export default App;
