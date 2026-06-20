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
const FeatureCard = ({ icon, title, desc, color = '#4A7FE5', children, onClickAction }) => {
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
    <div className="feature-card" ref={cardRef} onClick={handleClick} style={{ cursor: 'pointer' }}>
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
    
    // Clear input so same file can be uploaded again if needed
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleSolve = () => {
    if (currentFormula) {
      // Send formula to analyzer and generate timeline
      setFormula(currentFormula);
    }
  };

  return (
    <FeatureCard icon={<ScanLine />} title="识别求解" desc={"扫描初始状态"}>
      <input 
        type="file" 
        accept="video/*" 
        style={{ display: 'none' }} 
        ref={fileInputRef} 
        onChange={handleUpload} 
      />
      
      {uploadState === 'idle' || uploadState === 'error' ? (
        <>
          {uploadState === 'error' && <div style={{ color: '#ef4444', fontSize: '12px', marginBottom: '8px' }}>{progressMsg}</div>}
          <button className="card-expand-btn" onClick={() => fileInputRef.current?.click()}>
            <Upload size={14} />
            上传视频识别
          </button>
        </>
      ) : uploadState === 'done' ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
          <div style={{ fontSize: '12px', color: '#10b981', display: 'flex', alignItems: 'center', gap: '4px' }}>
            <Box size={14} /> 状态分析成功！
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
                color: 'white', border: 'none', padding: '10px', borderRadius: '8px', cursor: 'pointer', fontWeight: 600
              }}
            >
              {isComputing ? <><Loader size={14} className="spin" /> 映射中...</> : <><RotateCcw size={14}/> 映射打乱状态</>}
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
                color: 'white', border: 'none', padding: '10px', borderRadius: '8px', cursor: 'pointer', fontWeight: 600
              }}
            >
              {isComputing ? <><Loader size={14} className="spin" /> 求解中...</> : <><Play size={14}/> 生成求解动画</>}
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
              padding: '8px', borderRadius: '8px', cursor: 'pointer', fontSize: '12px', marginTop: '4px'
            }}
          >
            <RotateCcw size={14} /> 重新上传视频
          </button>
        </div>
      ) : (
        <div style={{ padding: '8px 0' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', color: '#666', marginBottom: '4px' }}>
            <span>{progressMsg}</span>
            <span>{progressPercent}%</span>
          </div>
          <div style={{ height: '4px', background: '#e2e8f0', borderRadius: '2px', overflow: 'hidden' }}>
            <div style={{ height: '100%', background: '#4A7FE5', width: `${progressPercent}%`, transition: 'width 0.3s' }} />
          </div>
        </div>
      )}
    </FeatureCard>
  );
};

/* ═══════════════════════════════════════════════════════════
   Left Card 2: 视频复盘 (Manual Formula Input)
   ═══════════════════════════════════════════════════════════ */
const ReplayCard = () => {
  const setFormula = useCubeStore(s => s.setFormula);
  const isComputing = useCubeStore(s => s.isComputing);
  const currentFormula = useCubeStore(s => s.currentFormula);
  const [formula, setLocalFormula] = useState("");

  useEffect(() => {
    setLocalFormula(currentFormula);
  }, [currentFormula]);

  const handleSubmit = useCallback(() => {
    if (formula.trim() && !isComputing) setFormula(formula.trim());
  }, [formula, setFormula, isComputing]);

  return (
    <FeatureCard icon={<PlayCircle />} title="视频复盘" desc={"回看完整细节"}>
      <div className="formula-input-area">
        <textarea
          value={formula}
          onChange={e => setLocalFormula(e.target.value)}
          placeholder="输入复原公式 例如: R U R' U'"
          disabled={isComputing}
        />
        <button 
          className="formula-submit-btn" 
          onClick={handleSubmit}
          disabled={isComputing}
          style={{ opacity: isComputing ? 0.7 : 1, display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '6px' }}
        >
          {isComputing ? <><Loader size={14} className="spin" /> 加载分析中...</> : '加载公式'}
        </button>
      </div>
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
    await calculateAIRecommendations();
    setIsAnalyzing(false);
    setHasAnalyzed(true);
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
  const { generateAIFuture } = useCubeStore(s => s);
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
      desc={"生成该节点的后续最佳解法"}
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

  const counts = useMemo(() => {
    const c = { C: 0, F: 0, O: 0, P: 0 };
    const targetSnaps = activeBranch ? activeBranch.fullSnapshots : snapshots;
    if (!targetSnaps) return c;
    
    targetSnaps.forEach((s, idx) => {
      if (s.move === 'Start') return;
      // if it's the first step after 'Start', we can safely look back.
      const prevSnap = targetSnaps[idx - 1];
      if (!prevSnap) return;
      const p = prevSnap.phase;
      if (p === 'C') c.C++;
      else if (p === 'F') c.F++;
      else if (p === 'O' || p === 'O/P') c.O++;
      else if (p === 'P' || p === 'Solved') c.P++;
    });
    return c;
  }, [snapshots, activeBranch]);

  const phases = [
    { key: 'C', color: '#47B881' },
    { key: 'F', color: '#4A90D9' },
    { key: 'O', color: '#9B59B6' },
    { key: 'P', color: '#E67E22' },
  ];

  return (
    <div className="cfop-panel">
      <div className="panel-header">
        <span className="panel-title">C/F/O/P 操作步数</span>
        <HelpCircle size={15} className="panel-help" />
      </div>
      {phases.map(p => (
        <div className="cfop-row" key={p.key}>
          <div className="cfop-badge" style={{ background: p.color }}>{p.key}</div>
          <span className="cfop-count">{counts[p.key]}</span>
        </div>
      ))}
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
    <div className="playback-panel" style={{ padding: '12px 24px' }}>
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
  const setFormula = useCubeStore(s => s.setFormula);
  const isAutoResetView = useCubeStore(s => s.isAutoResetView);
  const setAutoResetView = useCubeStore(s => s.setAutoResetView);

  useEffect(() => {
    // Default formula to scramble the cube
    setFormula("U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2");
  }, [setFormula]);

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
            width: '140px',
            height: '140px',
            background: 'url(/assets/sticky-note.png) no-repeat center center / contain',
            zIndex: 20,
            padding: '28px 20px 15px 20px',
            display: 'flex',
            flexDirection: 'column',
            gap: '4px'
          }}>
            <div className="hint-label" style={{ fontSize: '12px', color: '#E67E22', display: 'flex', alignItems: 'center', gap: '4px', fontWeight: 'bold' }}>
              <Sun size={12} /> 提示
            </div>
            <div className="hint-text" style={{ fontSize: '10px', color: '#5A6B7F' }}>黄色面朝上</div>
            <div className="hint-text" style={{ fontSize: '10px', color: '#5A6B7F', marginBottom: '6px' }}>绿色面朝前</div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', fontSize: '9px', color: '#5A6B7F', fontWeight: 600 }}>
              <label style={{ cursor: 'pointer', display: 'flex', alignItems: 'center', gap: '4px' }}>
                <input 
                  type="checkbox" 
                  checked={useCubeStore(s => s.isHighlightMode)}
                  onChange={(e) => useCubeStore.getState().setHighlightMode(e.target.checked)}
                  style={{ accentColor: '#4A7FE5', margin: 0, width: '10px', height: '10px' }}
                />
                高光显示黑框
              </label>
              <label style={{ cursor: 'pointer', display: 'flex', alignItems: 'center', gap: '4px' }}>
                <input 
                  type="checkbox" 
                  checked={useCubeStore(s => s.isGrayscaleMode)}
                  onChange={(e) => useCubeStore.getState().setGrayscaleMode(e.target.checked)}
                  style={{ accentColor: '#4A7FE5', margin: 0, width: '10px', height: '10px' }}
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
