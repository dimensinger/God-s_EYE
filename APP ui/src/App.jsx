import React, { useEffect, useMemo, useState } from 'react';
import {
  BookOpen,
  Camera,
  ChevronLeft,
  ChevronRight,
  FileVideo,
  History,
  Pause,
  Play,
  RotateCcw,
  ScanLine,
  Sparkles,
  Upload,
  Wand2
} from 'lucide-react';
import { Cube } from './components/Cube3D/Cube';
import { useCubeStore } from './store/useCubeStore';
import './App.css';

const DEMO_FORMULA = "x2 U L2 U' F2 B' D2 L' D2 y' R U' R' y' U R U' R' U' F' U F y' U' R U' R' U2 L' U L y' U' B U B' U B U' B' B L U L' U' B' F U R U' R' F' F U' F U F U F U' F' U' F2 U2 x2";

const workspaceNav = [
  { id: 'scan', label: '扫描求解', icon: ScanLine, meta: '摄像头 / 视频' },
  { id: 'review', label: '视频复盘', icon: FileVideo, meta: '公式串临时代替' },
  { id: 'records', label: '复盘记录', icon: History, meta: '训练历史' },
  { id: 'dict', label: '公式词典', icon: BookOpen, meta: 'CFOP 索引' }
];

const phaseSummary = [
  { label: 'C', value: 'Cross', tone: 'blue' },
  { label: 'F', value: 'F2L', tone: 'green' },
  { label: 'O', value: 'OLL', tone: 'yellow' },
  { label: 'P', value: 'PLL', tone: 'pink' }
];

function App() {
  const [formulaDraft, setFormulaDraft] = useState(DEMO_FORMULA);
  const [isPlaying, setIsPlaying] = useState(false);

  const setFormula = useCubeStore(state => state.setFormula);
  const snapshots = useCubeStore(state => state.snapshots);
  const mainSnapshots = useCubeStore(state => state.mainSnapshots);
  const currentIndex = useCubeStore(state => state.currentIndex);
  const setCurrentIndex = useCubeStore(state => state.setCurrentIndex);
  const nextStep = useCubeStore(state => state.nextStep);
  const prevStep = useCubeStore(state => state.prevStep);
  const animationSpeed = useCubeStore(state => state.animationSpeed);
  const setAnimationSpeed = useCubeStore(state => state.setAnimationSpeed);
  const reviewBranches = useCubeStore(state => state.reviewBranches);
  const activeBranchId = useCubeStore(state => state.activeBranchId);
  const playBranch = useCubeStore(state => state.playBranch);
  const returnToMain = useCubeStore(state => state.returnToMain);
  const moves = useCubeStore(state => state.moves);

  useEffect(() => {
    setFormula(DEMO_FORMULA);
  }, [setFormula]);

  useEffect(() => {
    let timer;
    if (isPlaying && currentIndex < snapshots.length - 1) {
      timer = setTimeout(nextStep, 520 / animationSpeed);
    } else if (currentIndex >= snapshots.length - 1) {
      setIsPlaying(false);
    }
    return () => clearTimeout(timer);
  }, [isPlaying, currentIndex, snapshots.length, animationSpeed, nextStep]);

  const activeSnapshot = snapshots[currentIndex] || snapshots[0];
  const activeBranch = reviewBranches.find(branch => branch.id === activeBranchId);
  const routeName = activeBranch ? activeBranch.title : '主线复盘';

  const stats = useMemo(() => {
    const saved = reviewBranches.reduce((sum, branch) => sum + branch.savings, 0);
    const branchCount = reviewBranches.length;
    const routeLength = activeBranch ? snapshots.length - 1 : moves.length;
    return { saved, branchCount, routeLength };
  }, [reviewBranches, activeBranch, snapshots.length, moves.length]);

  const handleAnalyze = () => {
    setFormula(formulaDraft);
    setIsPlaying(false);
  };

  const handleBranchPlay = (branchId) => {
    playBranch(branchId);
    setIsPlaying(true);
  };

  const jumpToBranchOrigin = (branch) => {
    returnToMain();
    setCurrentIndex(branch.startIndex);
  };

  return (
    <div className="app-shell">
      <aside className="workspace-sidebar">
        <div className="brand-lockup">
          <div className="brand-mark"><Camera size={21} /></div>
          <div>
            <strong>CFOP 复盘</strong>
            <span>Cube Coach</span>
          </div>
        </div>

        <nav className="workspace-nav">
          {workspaceNav.map(item => {
            const Icon = item.icon;
            const active = item.id === 'review';
            return (
              <button className={`workspace-nav-item ${active ? 'active' : ''}`} key={item.id}>
                <Icon size={20} />
                <span>{item.label}</span>
                <small>{item.meta}</small>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-note">
          <Wand2 size={18} />
          <span>后端接入点已保留：扫描、视频识别、beam search 推荐分支。</span>
        </div>
      </aside>

      <main className="review-workbench">
        <header className="workbench-topbar">
          <div>
            <p className="eyebrow">VIDEO REPLAY / CFOP</p>
            <h1>复盘教练</h1>
          </div>
          <div className="phase-strip" aria-label="CFOP phases">
            {phaseSummary.map(item => (
              <div className={`phase-pill ${item.tone}`} key={item.label}>
                <b>{item.label}</b>
                <span>{item.value}</span>
              </div>
            ))}
          </div>
        </header>

        <section className="formula-band">
          <div className="formula-input-wrap">
            <label htmlFor="formula-input">复原公式</label>
            <textarea
              id="formula-input"
              value={formulaDraft}
              onChange={(event) => setFormulaDraft(event.target.value)}
              spellCheck="false"
            />
          </div>
          <div className="formula-actions">
            <button className="ghost-button">
              <Upload size={18} />
              <span>上传视频</span>
            </button>
            <button className="primary-button" onClick={handleAnalyze}>
              <Sparkles size={18} />
              <span>解析复盘</span>
            </button>
          </div>
        </section>

        <section className="stage-grid">
          <div className="cube-stage">
            <div className="stage-hud top-left">
              <span>{routeName}</span>
              <strong>{activeSnapshot?.move || 'Start'}</strong>
            </div>
            <div className="stage-hud top-right">
              <span>固定观察视角</span>
              <strong>拖拽后自动回正</strong>
            </div>
            <Cube />
          </div>

          <aside className="coach-panel">
            <div className="panel-heading">
              <p className="eyebrow">REVIEW</p>
              <h2>路线诊断</h2>
            </div>

            <div className="metric-grid">
              <div className="metric-cell">
                <span>当前路线</span>
                <strong>{stats.routeLength}</strong>
                <small>步</small>
              </div>
              <div className="metric-cell">
                <span>推荐分支</span>
                <strong>{stats.branchCount}</strong>
                <small>条</small>
              </div>
              <div className="metric-cell accent">
                <span>可节省</span>
                <strong>{stats.saved}</strong>
                <small>步</small>
              </div>
            </div>

            <div className="branch-list">
              {reviewBranches.length === 0 ? (
                <div className="empty-branch">
                  <RotateCcw size={20} />
                  <span>当前前端未收到可播放分支，等待后端 beam search 返回候选路线。</span>
                </div>
              ) : reviewBranches.map(branch => (
                <article className="branch-card" key={branch.id}>
                  <div className="branch-card-title">
                    <div>
                      <strong>{branch.title}</strong>
                      <span>#{branch.startIndex + 1}-#{branch.endIndex}</span>
                    </div>
                    <em>{branch.phase}</em>
                  </div>
                  <div className="move-compare">
                    <code>{branch.originalMoves.join(' ') || '空操作'}</code>
                    <ChevronRight size={16} />
                    <code>{branch.replacementMoves.join(' ') || '空操作'}</code>
                  </div>
                  <p>{branch.reason}</p>
                  <div className="branch-actions">
                    <button onClick={() => jumpToBranchOrigin(branch)}>原窗口</button>
                    <button className="dark" onClick={() => handleBranchPlay(branch.id)}>播放分支</button>
                  </div>
                </article>
              ))}
            </div>
          </aside>
        </section>

        <section className="timeline-dock">
          <div className="timeline-toolbar">
            <div className="playback-cluster">
              <button className="icon-button" onClick={prevStep} aria-label="上一步">
                <ChevronLeft size={20} />
              </button>
              <button className="play-button" onClick={() => setIsPlaying(value => !value)} aria-label="播放">
                {isPlaying ? <Pause size={20} /> : <Play size={20} />}
              </button>
              <button className="icon-button" onClick={nextStep} aria-label="下一步">
                <ChevronRight size={20} />
              </button>
            </div>

            <div className="speed-field">
              <span>{animationSpeed}x</span>
              <input
                type="range"
                min="0.5"
                max="3"
                step="0.5"
                value={animationSpeed}
                onChange={(event) => setAnimationSpeed(Number(event.target.value))}
              />
            </div>

            {activeBranch && (
              <button className="return-button" onClick={returnToMain}>
                <RotateCcw size={17} />
                <span>返回主线</span>
              </button>
            )}
          </div>

          <div className="route-map">
            <div className="route-row main-route">
              <span className="route-label">主线</span>
              <div className="route-rail">
                {mainSnapshots.map((snapshot, index) => (
                  <button
                    key={`${snapshot.move}-${index}`}
                    className={`route-node ${!activeBranch && index === currentIndex ? 'active' : ''}`}
                    onClick={() => {
                      returnToMain();
                      setCurrentIndex(index);
                    }}
                    title={`${index}: ${snapshot.move}`}
                  >
                    {snapshot.move === 'Start' ? 'S' : snapshot.move}
                  </button>
                ))}
              </div>
            </div>

            <div className="route-row branch-route">
              <span className="route-label">支线</span>
              <div className="route-rail branch-rail">
                {reviewBranches.map(branch => (
                  <button
                    className={`branch-chip ${activeBranchId === branch.id ? 'active' : ''}`}
                    key={branch.id}
                    style={{ '--offset': `${Math.max(0, branch.startIndex * 36)}px` }}
                    onClick={() => handleBranchPlay(branch.id)}
                  >
                    <span>{branch.title}</span>
                    <code>{branch.replacementMoves.slice(0, 4).join(' ') || '空操作'} ...</code>
                  </button>
                ))}
              </div>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;
