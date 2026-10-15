import React, { useEffect, useMemo, useState, useCallback, useRef } from 'react';
import { BrowserRouter as Router, Routes, Route, NavLink, useNavigate } from 'react-router-dom';
import {
  Home, BookOpen,
  Bell, HelpCircle, Settings,
  ScanLine, PlayCircle, PieChart,
  ChevronRight, ChevronDown, RotateCcw, Box,
  SkipBack, Play, Pause, SkipForward,
  ChevronLeft,
  Upload, Camera, Loader, X,
  Zap, Wand2, Plus, Sun,
  ClipboardList, Search, Trash2, Clock, Target, CheckCircle, Copy, Filter, Layers,
  User, Info, Heart, Star, LogIn
} from 'lucide-react';
import { Cube } from './components/Cube3D/Cube';
import { Timeline } from './components/UI/Timeline';
import { useCubeStore } from './store/useCubeStore';
import { DEFAULT_LAN_API_HOST, getConfiguredApiHost, getRecognitionApiBase, getSolverApiBase, setConfiguredApiHost, getVideoRecognitionEndpoint, setVideoRecognitionEndpoint } from './lib/apiConfig';
import { normalizeRecognitionFormula, parseRecognitionResult, recognizeVideo } from './lib/videoRecognition';
import { CFOP_FORMULAS, CFOP_SOURCES, TRAINING_DRILLS } from './lib/cfopLibrary';
import { translateRelativeFormulaToAbsoluteByBase } from './lib/cubeLogic';
import { invertFormula, solveHexahedronState } from './lib/cubeSolver';
import { clearReplayRecords, deleteReplayRecord, formatRecordTime, readReplayRecords, saveReplayRecord } from './lib/replayRecords';
import './App.css';

/* ═══════════════════════════════════════════════════════════
   Left Sidebar: Feature Card (Expandable)
   ═══════════════════════════════════════════════════════════ */
const FeatureCard = ({ icon, title, desc, color = '#4A7FE5', children, onClickAction, className = '', isActive = false, onActivate }) => {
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
    onActivate?.();
    if (onClickAction) {
      onClickAction();
    } else {
      setExpanded(prev => !prev);
    }
  };

  return (
    <div className={`feature-card ${isActive ? 'active' : ''} ${className}`.trim()} ref={cardRef} onClick={handleClick} style={{ cursor: 'pointer' }}>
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
const ScanCard = ({ isActive, onActivate }) => {
  const [uploadState, setUploadState] = useState('idle'); // idle | uploading | processing | done | error
  const [progressMsg, setProgressMsg] = useState('');
  const [progressPercent, setProgressPercent] = useState(0);
  const [hexaState, setHexaState] = useState(null);
  const [scrambleCopy, setScrambleCopy] = useState({ formula: '', status: 'idle' });
  const fileInputRef = useRef(null);
  const uploadAbortRef = useRef(null);
  const activeJobIdRef = useRef(null);
  const cancelRequestedRef = useRef(false);
  
  const setInitialStateFromColors = useCubeStore(s => s.setInitialStateFromColors);
  const isComputing = useCubeStore(s => s.isComputing);

  const setFormula = useCubeStore(s => s.setFormula);
  const currentFormula = useCubeStore(s => s.currentFormula);
  const [isMapped, setIsMapped] = useState(false);

  const resetUploadFlow = useCallback(() => {
    setUploadState('idle');
    setProgressMsg('');
    setProgressPercent(0);
    setHexaState(null);
    setScrambleCopy({ formula: '', status: 'idle' });
    setIsMapped(false);
    activeJobIdRef.current = null;
    cancelRequestedRef.current = false;
    if (fileInputRef.current) fileInputRef.current.value = '';
  }, []);

  const handleCancelUpload = useCallback(async () => {
    cancelRequestedRef.current = true;
    uploadAbortRef.current?.abort();

    const jobId = activeJobIdRef.current;
    activeJobIdRef.current = null;
    setHexaState(null);
    setIsMapped(false);
    setProgressPercent(0);
    setProgressMsg('已取消导入');
    setUploadState('idle');
    if (fileInputRef.current) fileInputRef.current.value = '';

    if (!jobId) return;
    try {
      const baseUrl = getRecognitionApiBase();
      await fetch(`${baseUrl}/api/jobs/${jobId}/cancel`, { method: 'POST' });
    } catch (err) {
      console.warn('Cancel recognition job failed:', err);
    }
  }, []);

  const handleUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    uploadAbortRef.current?.abort();
    const controller = new AbortController();
    uploadAbortRef.current = controller;
    activeJobIdRef.current = null;
    cancelRequestedRef.current = false;
    
    setUploadState('uploading');
    setScrambleCopy({ formula: '', status: 'idle' });
    setProgressMsg('正在上传视频...');
    setProgressPercent(10);
    setHexaState(null);
    setIsMapped(false);

    try {
      const formData = new FormData();
      formData.append('video', file);
      formData.append('target_sample_frames', '60');

      const baseUrl = getRecognitionApiBase();
      const uploadRes = await fetch(`${baseUrl}/api/process`, {
        method: 'POST',
        body: formData,
        signal: controller.signal,
      });
      if (!uploadRes.ok) {
        const text = await uploadRes.text();
        throw new Error(text || `上传失败: ${uploadRes.status}`);
      }

      const uploadData = await uploadRes.json();
      const jobId = uploadData.job_id;
      if (!jobId) throw new Error('识别后端没有返回 job_id');
      activeJobIdRef.current = jobId;

      setUploadState('processing');
      setProgressMsg('视频已上传，正在识别...');
      setProgressPercent(20);

      const startedAt = Date.now();
      while (Date.now() - startedAt < 10 * 60 * 1000) {
        await new Promise(resolve => setTimeout(resolve, 1200));
        if (cancelRequestedRef.current) return;
        const jobRes = await fetch(`${baseUrl}/api/jobs/${jobId}`, {
          signal: controller.signal,
        });
        if (!jobRes.ok) {
          throw new Error(`查询识别任务失败: ${jobRes.status}`);
        }
        const job = await jobRes.json();
        const progress = typeof job.progress === 'number'
          ? Math.max(20, Math.min(95, Math.round(job.progress * 100)))
          : progressPercent;
        setProgressPercent(progress);

        const sampleInfo = job.frame_stride
          ? `采样间隔 ${job.frame_stride}${job.estimated_sample_frames ? `，约 ${job.estimated_sample_frames} 帧` : ''}`
          : '';
        setProgressMsg(job.message || sampleInfo || '正在识别视频...');

        if (job.status === 'canceled') {
          setProgressMsg('已取消导入');
          setProgressPercent(0);
          setUploadState('idle');
          return;
        }

        if (job.status === 'done') {
          const hexahedronState = job.result?.final_state?.hexahedron_state
            || job.result?.hexahedron_state
            || job.final_state?.hexahedron_state;
          if (!hexahedronState) {
            throw new Error('识别完成，但结果缺少 hexahedron_state');
          }
          setHexaState(hexahedronState);
          setUploadState('done');
          setProgressMsg('状态识别成功');
          setProgressPercent(100);
          saveReplayRecord({
            type: 'scan',
            title: file.name ? `视频识别：${file.name}` : '视频识别记录',
            source: '识别求解',
            fileName: file.name || '',
            hexaState: hexahedronState,
            summary: '已保存扫描得到的魔方状态，可从记录页重新载入。',
          });
          return;
        }

        if (job.status === 'error') {
          throw new Error(job.message || '识别失败');
        }
      }

      throw new Error('识别超时，请换一个更短或更清晰的视频');
    } catch (err) {
      if (cancelRequestedRef.current || err?.name === 'AbortError') {
        setUploadState('idle');
        setProgressMsg('已取消导入');
        setProgressPercent(0);
        return;
      }
      console.error('Video recognition failed:', err);
      setUploadState('error');
      setProgressMsg(err instanceof Error ? err.message : String(err));
      setProgressPercent(0);
    } finally {
      if (uploadAbortRef.current === controller) uploadAbortRef.current = null;
      if (!cancelRequestedRef.current) activeJobIdRef.current = null;
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleSolve = () => {
    if (currentFormula) {
      setFormula(currentFormula);
    }
  };

  const handleCopyScramble = async () => {
    let formula;
    try {
      // Invert the existing state solver, not the displayed solution or video moves.
      formula = scrambleCopy.formula || invertFormula(solveHexahedronState(hexaState));
    } catch {
      setScrambleCopy({ formula: '', status: 'error' });
      return;
    }
    if (!formula.trim()) {
      setScrambleCopy({ formula: '', status: 'solved' });
      return;
    }
    try {
      await navigator.clipboard.writeText(formula);
      setScrambleCopy({ formula, status: 'copied' });
    } catch {
      setScrambleCopy({ formula, status: 'manual' });
    }
  };

  return (
    <FeatureCard icon={<ScanLine />} title="识别求解" desc={"扫描初始状态求解"} className="scan-feature-card" isActive={isActive} onActivate={onActivate}>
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
          <button className="card-expand-btn" onClick={handleCopyScramble} disabled={isComputing}
            title={scrambleCopy.formula || '复制可重建当前识别状态的打乱公式'}>
            {scrambleCopy.status === 'copied' ? <CheckCircle size={13} /> : <Copy size={13} />}
            {scrambleCopy.status === 'copied' ? '已复制打乱公式' : '复制打乱公式'}
          </button>
          {scrambleCopy.status === 'manual' && <label className="recognition-scramble">
            请长按或选中公式复制
            <textarea readOnly value={scrambleCopy.formula} aria-label="识别状态的打乱公式"
              onFocus={event => event.currentTarget.select()} />
          </label>}
          {scrambleCopy.status === 'solved' && <p className="recognition-message">当前是复原状态，无需打乱。</p>}
          {scrambleCopy.status === 'error' && <p className="recognition-message error" role="alert">打乱公式生成失败，请重新识别。</p>}
          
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
              resetUploadFlow();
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
          <button className="import-cancel-btn" onClick={handleCancelUpload}>
            <X size={13} />
            取消导入
          </button>
        </div>
      )}
    </FeatureCard>
  );
};

const loadRecognizedFormula = async (result, fileName, initialScramble = '') => {
  const scramble = result.initialScramble || (initialScramble.trim()
    ? normalizeRecognitionFormula(initialScramble) : '');
  await useCubeStore.getState().setAbsoluteFormula(result.formula, { initialScramble: scramble, throwOnError: true });
  saveReplayRecord({
    type: 'formula', title: `视频识别：${fileName}`, source: '视频识别',
    fileName, formula: result.formula, initialScramble: scramble,
    moveCount: result.formula.split(/\s+/).length, hasTiming: result.hasTiming,
    summary: '已保存识别动作公式，可重新载入复盘。',
  });
  return scramble;
};

const ReplayCard = ({ isActive, onActivate }) => {
  const isComputing = useCubeStore(s => s.isComputing);
  const [endpoint] = useState(getVideoRecognitionEndpoint);
  const [initialScramble, setInitialScramble] = useState('');
  const [file, setFile] = useState(null);
  const [state, setState] = useState('idle');
  const [message, setMessage] = useState('');
  const [serviceStatus, setServiceStatus] = useState(null);
  const [recognitionProgress, setRecognitionProgress] = useState(null);
  const [startedAt, setStartedAt] = useState(0);
  const [now, setNow] = useState(0);
  const videoInputRef = useRef(null);
  const requestRef = useRef(null);
  const busy = ['uploading', 'processing'].includes(state) || isComputing;
  const canStopWaiting = state === 'uploading' && !isComputing;
  const waiting = ['uploading', 'processing'].includes(state);
  const stageLabels = { upload: '上传视频', queued: '等待识别', preparing: '准备识别',
    recognition: '逐帧识别 · 1/2', search: '动作推断 · 2/2', done: '识别完成' };
  const stageProgress = Number.isFinite(recognitionProgress?.stageProgress)
    ? Math.max(0, Math.min(1, recognitionProgress.stageProgress)) : undefined;
  const elapsed = Math.max(0, Math.floor((now - startedAt) / 1000));
  const unchanged = Math.max(0, Math.floor((now - (recognitionProgress?.updatedAt
    ? recognitionProgress.updatedAt * 1000 : recognitionProgress?.receivedAt || now)) / 1000));

  useEffect(() => {
    if (!waiting) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [waiting]);

  useEffect(() => () => requestRef.current?.abort(), []);

  useEffect(() => {
    if (!endpoint.trim()) return;
    let healthUrl;
    try { healthUrl = new URL('/health', endpoint); }
    catch { return; }
    if (!['http:', 'https:'].includes(healthUrl.protocol)) return;
    const controller = new AbortController();
    let disposed = false;
    const timer = setTimeout(() => controller.abort(), 3000);
    fetch(healthUrl, { signal: controller.signal, cache: 'no-store' })
      .then(response => response.json())
      .then(status => {
        if (!disposed) setServiceStatus(status.service === 'godseye-video-recognition' ? status : null);
      })
      .catch(() => {
        if (!disposed) setServiceStatus({ ready: false, message: '服务未连接，请先启动本地视频识别后端。' });
      })
      .finally(() => clearTimeout(timer));
    return () => { disposed = true; clearTimeout(timer); controller.abort(); };
  }, [endpoint]);

  const loadResult = async (result, fileName) => {
    setState('processing');
    setMessage('识别完成，正在加载公式…');
    setRecognitionProgress({ stage: 'done', stageProgress: 1, receivedAt: Date.now() });
    const scramble = await loadRecognizedFormula(result, fileName, initialScramble);
    setInitialScramble(scramble);
    setState('done');
    setMessage(scramble ? '公式已加载，可在时间轴播放。' : '公式已加载，按完整复原序列回放。');
  };

  const uploadVideo = async () => {
    const controller = new AbortController();
    requestRef.current = controller;
    setState('uploading');
    setMessage('正在上传视频…');
    setStartedAt(Date.now());
    setNow(Date.now());
    setRecognitionProgress(null);
    try {
      const savedEndpoint = setVideoRecognitionEndpoint(endpoint);
      const result = await recognizeVideo({
        endpoint: savedEndpoint, file, initialScramble, signal: controller.signal,
        onProgress: progress => {
          setMessage(progress.message);
          setRecognitionProgress({ ...progress, receivedAt: Date.now() });
          setNow(Date.now());
        },
      });
      if (!controller.signal.aborted) await loadResult(result, file.name);
    } catch (error) {
      setState(error.name === 'AbortError' ? 'idle' : 'error');
      setMessage(error.name === 'AbortError' ? '已停止等待。后端任务可能仍在运行。' : error.message);
    } finally {
      if (requestRef.current === controller) requestRef.current = null;
    }
  };

  return (
    <FeatureCard icon={<Upload />} title="视频识别" desc="上传魔方视频，识别动作并复盘" className="upload-recognition-card" isActive={isActive} onActivate={onActivate}>
      <div className="video-recognition-flow">
        <input type="file" accept="video/*" ref={videoInputRef} hidden aria-label="选择识别视频"
          onChange={event => {
            setFile(event.target.files?.[0] || null);
            event.target.value = '';
            setState('idle'); setMessage('');
            setRecognitionProgress(null);
          }} disabled={busy}
        />
        <button className="card-expand-btn" onClick={() => videoInputRef.current?.click()} disabled={busy} title={file?.name}>
          <Upload size={14} /><span className="recognition-video-label">{file ? '更换视频' : '上传视频'}
            {file && <small>{file.name}</small>}
          </span>
        </button>
        <label className="recognition-scramble">初始打乱
          <textarea value={initialScramble} onChange={event => setInitialScramble(event.target.value)}
            placeholder="输入打乱公式，如 R U2 F'" disabled={busy} />
        </label>
        <button className={canStopWaiting ? 'import-cancel-btn' : 'formula-submit-btn'}
          onClick={busy ? () => requestRef.current?.abort() : uploadVideo}
          disabled={busy ? !canStopWaiting : !file || !initialScramble.trim()}>
          {busy ? (isComputing || state === 'processing' ? <><Loader size={14} className="spin" />加载结果…</> : <><X size={14} />停止等待</>) : '开始识别'}
        </button>
        {recognitionProgress && (waiting || state === 'done') && <div className="recognition-progress">
          <div className="recognition-progress-heading">
            <span>{stageLabels[recognitionProgress.stage] || '视频识别'}</span>
            <strong>{stageProgress === undefined ? '等待进度' : `${recognitionProgress.totalFramesEstimated ? '约 ' : ''}${Math.floor(stageProgress * 100)}%`}</strong>
          </div>
          <progress max="1" value={stageProgress} aria-label="当前识别阶段进度" />
          <div className="recognition-progress-detail">
            {recognitionProgress.totalFrames > 0 && <span>{recognitionProgress.processedFrames || 0} / {recognitionProgress.totalFramesEstimated ? '约 ' : ''}{recognitionProgress.totalFrames} 帧</span>}
            <span>已用 {Math.floor(elapsed / 60)}分{elapsed % 60}秒</span>
          </div>
          {waiting && <p className="recognition-progress-freshness" role="status">
            {recognitionProgress.stage === 'upload' ? '正在上传，等待后端接收' : now - recognitionProgress.receivedAt > 10000
              ? '超过10秒未收到后端响应，正在等待连接'
              : `后端在线 · ${unchanged}秒前更新进度`}
          </p>}
        </div>}
        {message && (!waiting || !recognitionProgress) && <p className={`recognition-message ${state}`} role={state === 'error' ? 'alert' : 'status'}>{message}</p>}
        {!message && serviceStatus?.ready === false && <p className="recognition-message error" role="status">后端未就绪；启动后可点击开始识别重试。</p>}
      </div>
    </FeatureCard>
  );
};

/* ═══════════════════════════════════════════════════════════
   Left Card 3: 节点分析 (shows analysis from backend)
   ═══════════════════════════════════════════════════════════ */
const PHASE_LABELS = { C: 'Cross（十字）', F: 'F2L（前两层）', 'O/P': 'OLL/PLL（顶层）', O: 'OLL', P: 'PLL', Solved: '已还原', Init: '初始状态' };
const PHASE_COLORS_MAP = { C: '#47B881', F: '#4A90D9', 'O/P': '#9B59B6', O: '#9B59B6', P: '#E67E22', Solved: '#47B881', Init: '#95A5A6' };

const AnalysisCard = ({ isActive, onActivate }) => {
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
      isActive={isActive}
      onActivate={onActivate}
    />
  );
};

const AISolveCard = ({ isActive, onActivate }) => {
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
      isActive={isActive}
      onActivate={onActivate}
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
  const [activeFeature, setActiveFeature] = useState(null);
  const leftSidebarRef = useRef(null);

  useEffect(() => {
    const clearActiveFeature = (event) => {
      if (!leftSidebarRef.current?.contains(event.target)) {
        setActiveFeature(null);
      }
    };

    document.addEventListener('mousedown', clearActiveFeature);
    document.addEventListener('touchstart', clearActiveFeature);
    return () => {
      document.removeEventListener('mousedown', clearActiveFeature);
      document.removeEventListener('touchstart', clearActiveFeature);
    };
  }, []);

  return (
    <>
      <div className="main-body">
        {/* Left */}
        <aside className="left-sidebar" ref={leftSidebarRef}>
          <ScanCard isActive={activeFeature === 'scan'} onActivate={() => setActiveFeature('scan')} />
          <ReplayCard isActive={activeFeature === 'replay'} onActivate={() => setActiveFeature('replay')} />
          <AnalysisCard isActive={activeFeature === 'analysis'} onActivate={() => setActiveFeature('analysis')} />
          <AISolveCard isActive={activeFeature === 'ai'} onActivate={() => setActiveFeature('ai')} />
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
            <div className="cube-stage-scale">
              <Cube />
            </div>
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
   Training / Formula Library / Records
   ═══════════════════════════════════════════════════════════ */
const phaseTone = {
  Cross: '#47B881',
  F2L: '#4A90D9',
  OLL: '#9B59B6',
  PLL: '#E67E22',
  Review: '#334155',
};

const BOTTOM_COLOR_OPTIONS = [
  { key: 'white', label: '白', color: '#FFFFFF', text: '#334155' },
  { key: 'yellow', label: '黄', color: '#F2EA2E', text: '#334155' },
  { key: 'green', label: '绿', color: '#00C83A', text: '#FFFFFF' },
  { key: 'blue', label: '蓝', color: '#1F73E8', text: '#FFFFFF' },
  { key: 'red', label: '红', color: '#E0252A', text: '#FFFFFF' },
  { key: 'orange', label: '橙', color: '#FF7A1A', text: '#FFFFFF' },
];

const renderMoveTokens = (formula = '') => String(formula)
  .trim()
  .split(/\s+/)
  .filter(Boolean)
  .map((move, index) => (
    <span className="move-token" key={`${move}-${index}`}>{move}</span>
  ));

const FACE_BINDINGS = [
  { move: 'R', label: '红色中心块所在面', color: '#E0252A', text: '#fff' },
  { move: 'U', label: '白色中心块所在面', color: '#FFFFFF', text: '#334155' },
  { move: 'F', label: '绿色中心块所在面', color: '#00C83A', text: '#fff' },
  { move: 'L', label: '橙色中心块所在面', color: '#FF7A1A', text: '#fff' },
  { move: 'D', label: '黄色中心块所在面', color: '#F2EA2E', text: '#334155' },
  { move: 'B', label: '蓝色中心块所在面', color: '#1F73E8', text: '#fff' },
];

const SLICE_BINDINGS = [
  { move: 'M', desc: '红 / 橙两面之间的中层，方向按橙色 L 面转' },
  { move: 'E', desc: '白 / 黄两面之间的中层，方向按黄色 D 面转' },
  { move: 'S', desc: '绿 / 蓝两面之间的中层，方向按绿色 F 面转' },
];

const FormulaHelpMenu = () => {
  const [open, setOpen] = useState(false);
  const menuRef = useRef(null);

  useEffect(() => {
    if (!open) return undefined;

    const handlePointerDown = (event) => {
      if (menuRef.current && !menuRef.current.contains(event.target)) {
        setOpen(false);
      }
    };
    const handleKeyDown = (event) => {
      if (event.key === 'Escape') setOpen(false);
    };

    document.addEventListener('pointerdown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('pointerdown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [open]);

  return (
    <div className="formula-help-wrap" ref={menuRef}>
      <button
        type="button"
        className={`nav-action-btn formula-help-trigger ${open ? 'active' : ''}`}
        onClick={() => setOpen(prev => !prev)}
        aria-haspopup="dialog"
        aria-expanded={open}
      >
        <HelpCircle size={19} />
      </button>

      {open && (
        <div className="formula-help-card" role="dialog" aria-label="公式字符说明">
          <div className="formula-help-head">
            <div>
              <strong>绝对公式颜色绑定</strong>
              <span>字符跟颜色中心固定绑定</span>
            </div>
          </div>

          <div className="face-binding-grid">
            {FACE_BINDINGS.map(face => (
              <div className="face-binding-item" key={face.move}>
                <i
                  className="face-color-chip"
                  style={{ background: face.color, color: face.text }}
                >
                  {face.move}
                </i>
                <div>
                  <span>{face.label}</span>
                </div>
              </div>
            ))}
          </div>

          <div className="notation-help-row">
            <div>
              <b>R</b>
              <span>面对红色中心块所在面，顺时针转 90°</span>
            </div>
            <div>
              <b>R'</b>
              <span>面对红色中心块所在面，逆时针转 90°</span>
            </div>
          </div>

          <div className="slice-help">
            <div className="slice-help-title">绝对中层字符 M / E / S</div>
            {SLICE_BINDINGS.map(slice => (
              <div className="slice-help-item" key={slice.move}>
                <b>{slice.move}</b>
                <span>{slice.desc}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

const ProfileMenu = () => {
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);
  const menuRef = useRef(null);

  useEffect(() => {
    if (!open) return undefined;

    const handlePointerDown = (event) => {
      if (menuRef.current && !menuRef.current.contains(event.target)) {
        setOpen(false);
      }
    };
    const handleKeyDown = (event) => {
      if (event.key === 'Escape') setOpen(false);
    };

    document.addEventListener('pointerdown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('pointerdown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [open]);

  const closeMenu = () => setOpen(false);

  const goTo = (path) => {
    navigate(path);
    closeMenu();
  };

  const showMessage = (message) => {
    window.alert(message);
    closeMenu();
  };

  const configureBackendHost = () => {
    const currentHost = getConfiguredApiHost();
    const nextHost = window.prompt(
      `当前后端地址：\n求解：${getSolverApiBase()}\n识别：${getRecognitionApiBase()}\n\n输入电脑后端 IP 地址\n例如：${DEFAULT_LAN_API_HOST}\n\n保持 Pad 和电脑在同一个 Wi-Fi 下。`,
      currentHost || DEFAULT_LAN_API_HOST
    );
    if (nextHost === null) return;
    const trimmed = nextHost.trim();
    if (!trimmed) {
      showMessage('后端地址没有修改。');
      return;
    }
    setConfiguredApiHost(trimmed);
    showMessage(`后端地址已切换到：${trimmed}\n求解端口：5058\n识别端口：8765`);
  };

  return (
    <div className="profile-menu-wrap" ref={menuRef}>
      <button
        type="button"
        className={`profile-trigger ${open ? 'active' : ''}`}
        onClick={() => setOpen(prev => !prev)}
        aria-haspopup="menu"
        aria-expanded={open}
      >
        <span className="user-avatar">
          <User size={18} />
        </span>
        <span className="user-level">Lv.23</span>
        <ChevronDown size={14} />
      </button>

      {open && (
        <div className="profile-menu" role="menu">
          <div className="profile-card">
            <div className="profile-avatar-large">
              <User size={26} />
            </div>
            <div>
              <div className="profile-name">演示账号</div>
              <div className="profile-subtitle">God's eye · Lv.23</div>
            </div>
          </div>

          <div className="profile-menu-section">
            <button type="button" className="profile-menu-item" onClick={() => showMessage("God's eye v1.0\n魔方复盘、识别与 CFOP 演示工具")}>
              <Info size={17} />
              <span>App 介绍</span>
            </button>
            <button type="button" className="profile-menu-item" onClick={() => showMessage('收藏夹会用于保存你常用的复盘和公式，演示版先保留入口。')}>
              <Star size={17} />
              <span>我的收藏</span>
            </button>
            <button type="button" className="profile-menu-item" onClick={() => goTo('/formulas')}>
              <Heart size={17} />
              <span>喜欢的公式</span>
            </button>
            <button type="button" className="profile-menu-item" onClick={configureBackendHost}>
              <Settings size={17} />
              <span>设置</span>
            </button>
            <button type="button" className="profile-menu-item" onClick={() => showMessage('当前为本机演示模式，暂时不需要登录。')}>
              <LogIn size={17} />
              <span>登录账号</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
};

const TrainingPage = () => {
  const [completed, setCompleted] = useState(() => {
    try {
      return JSON.parse(window.localStorage.getItem('godseye.training.done') || '{}');
    } catch {
      return {};
    }
  });

  const toggleDrill = (id) => {
    setCompleted(prev => {
      const next = { ...prev, [id]: !prev[id] };
      window.localStorage.setItem('godseye.training.done', JSON.stringify(next));
      return next;
    });
  };

  const doneCount = TRAINING_DRILLS.filter(drill => completed[drill.id]).length;

  return (
    <div className="content-page training-page">
      <section className="page-hero training-hero">
        <div>
          <div className="page-kicker">训练</div>
          <h1>固定底面 CFOP 训练板</h1>
          <p>围绕十字追踪、F2L 预判、OLL/PLL 识别和节点复盘安排练习。</p>
        </div>
        <div className="training-score">
          <span>{doneCount}</span>
          <small>/ {TRAINING_DRILLS.length}</small>
        </div>
      </section>

      <section className="training-grid">
        {TRAINING_DRILLS.map(drill => {
          const isDone = Boolean(completed[drill.id]);
          return (
            <article className={`training-card ${isDone ? 'done' : ''}`} key={drill.id}>
              <div className="training-card-head">
                <span className="phase-pill" style={{ background: phaseTone[drill.phase] || '#4A7FE5' }}>{drill.phase}</span>
                <span className="drill-duration"><Clock size={14} />{drill.duration}</span>
              </div>
              <h2>{drill.title}</h2>
              <p>{drill.goal}</p>
              <div className="drill-focus"><Target size={15} />{drill.focus}</div>
              <button className="complete-btn" onClick={() => toggleDrill(drill.id)}>
                <CheckCircle size={16} />
                {isDone ? '已完成' : '标记完成'}
              </button>
            </article>
          );
        })}
      </section>
    </div>
  );
};

const FormulaLibraryPage = () => {
  const navigate = useNavigate();
  const setAbsoluteFormula = useCubeStore(s => s.setAbsoluteFormula);
  const isComputing = useCubeStore(s => s.isComputing);
  const [phase, setPhase] = useState('全部');
  const [query, setQuery] = useState('');
  const [bottomColor, setBottomColor] = useState(() => {
    try {
      return window.localStorage.getItem('godseye.formula.bottomColor') || 'white';
    } catch {
      return 'white';
    }
  });

  const phases = ['全部', 'F2L', 'OLL', 'PLL'];
  const filteredFormulas = useMemo(() => {
    const keyword = query.trim().toLowerCase();
    return CFOP_FORMULAS.filter(item => {
      const phaseMatched = phase === '全部' || item.phase === phase;
      const haystack = [item.name, item.caseName, item.alg, item.tags.join(' '), item.note].join(' ').toLowerCase();
      return phaseMatched && (!keyword || haystack.includes(keyword));
    });
  }, [phase, query]);

  useEffect(() => {
    try {
      window.localStorage.setItem('godseye.formula.bottomColor', bottomColor);
    } catch {
      // Ignore private-mode storage failures.
    }
  }, [bottomColor]);

  const selectedBottom = BOTTOM_COLOR_OPTIONS.find(item => item.key === bottomColor) || BOTTOM_COLOR_OPTIONS[0];
  const getAdaptedFormula = (formula) => translateRelativeFormulaToAbsoluteByBase(formula, bottomColor);

  const loadFormula = async (item) => {
    if (isComputing) return;
    const adaptedFormula = getAdaptedFormula(item.alg);
    await setAbsoluteFormula(adaptedFormula, { baseColor: bottomColor });
    saveReplayRecord({
      type: 'formula',
      title: `公式库：${item.name}`,
      source: item.phase,
      formula: adaptedFormula,
      sourceFormula: item.alg,
      moveCount: adaptedFormula.split(/\s+/).filter(Boolean).length,
      bottomColor,
      summary: `${item.caseName}；底面：${selectedBottom.label}`,
    });
    navigate('/');
  };

  const copyFormula = async (formula) => {
    try {
      await navigator.clipboard.writeText(formula);
    } catch {
      window.prompt('复制公式', formula);
    }
  };

  return (
    <div className="content-page formulas-page">
      <section className="page-hero formulas-hero">
        <div>
          <div className="page-kicker">公式库</div>
          <h1>常用 CFOP 公式</h1>
          <p>内置基础 F2L、2-Look OLL、2-Look PLL 和常用 PLL，可直接载入复盘。</p>
        </div>
        <div className="formula-hero-tools">
          <div className="formula-stat">
            <span>{filteredFormulas.length}</span>
            <small>条公式</small>
          </div>
          <div className="bottom-color-picker" aria-label="选择底面颜色">
            <div className="bottom-picker-head">
              <span>底面朝下</span>
              <strong>{selectedBottom.label}</strong>
            </div>
            <div className="bottom-color-options">
              {BOTTOM_COLOR_OPTIONS.map(item => (
                <button
                  key={item.key}
                  type="button"
                  className={bottomColor === item.key ? 'active' : ''}
                  onClick={() => setBottomColor(item.key)}
                  aria-label={`${item.label}色底面朝下`}
                  style={{ '--swatch': item.color, '--swatchText': item.text }}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>

      <section className="library-toolbar">
        <div className="search-box">
          <Search size={17} />
          <input value={query} onChange={e => setQuery(e.target.value)} placeholder="搜索阶段、名称、公式" />
        </div>
        <div className="phase-filter">
          <Filter size={15} />
          {phases.map(item => (
            <button key={item} className={phase === item ? 'active' : ''} onClick={() => setPhase(item)}>
              {item}
            </button>
          ))}
        </div>
      </section>

      <section className="formula-grid">
        {filteredFormulas.map(item => {
          const adaptedFormula = getAdaptedFormula(item.alg);
          return (
            <article className={`formula-card phase-card-${item.phase}`} key={item.id}>
              <div className="formula-card-head">
                <span className={`formula-phase phase-${item.phase}`}>{item.phase}</span>
                <span className="formula-source">{item.source}</span>
              </div>
              <h2>{item.name}</h2>
              <p>{item.caseName}</p>
              <div className="formula-alg">{renderMoveTokens(adaptedFormula)}</div>
              <div className="formula-tags">
                {item.tags.map(tag => <span key={tag}>{tag}</span>)}
              </div>
              <div className="formula-note">{item.note}</div>
              <div className="formula-actions">
                <button onClick={() => loadFormula(item)} disabled={isComputing}>
                  <Play size={15} />载入复盘
                </button>
                <button onClick={() => copyFormula(adaptedFormula)}>
                  <Copy size={15} />复制
                </button>
              </div>
            </article>
          );
        })}
      </section>

      <section className="source-strip">
        <span>参考来源</span>
        {CFOP_SOURCES.map(source => (
          <a key={source.url} href={source.url} target="_blank" rel="noreferrer">{source.name}</a>
        ))}
      </section>
    </div>
  );
};

const RecordsPage = () => {
  const navigate = useNavigate();
  const setAbsoluteFormula = useCubeStore(s => s.setAbsoluteFormula);
  const setInitialStateFromColors = useCubeStore(s => s.setInitialStateFromColors);
  const [records, setRecords] = useState(() => readReplayRecords());
  const [endpoint, setEndpoint] = useState(getVideoRecognitionEndpoint);
  const [importScramble, setImportScramble] = useState('');
  const [toolMessage, setToolMessage] = useState('');
  const [importing, setImporting] = useState(false);
  const resultInputRef = useRef(null);

  const saveEndpoint = () => {
    try {
      setEndpoint(setVideoRecognitionEndpoint(endpoint));
      setToolMessage('上传接口地址已保存。');
    } catch {
      setToolMessage('请填写完整的 HTTP 或 HTTPS 上传接口地址');
    }
  };

  const importResult = async (event) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    setImporting(true);
    setToolMessage('正在加载识别结果…');
    try {
      await loadRecognizedFormula(parseRecognitionResult(await file.text()), file.name, importScramble);
      navigate('/');
    } catch (error) {
      setToolMessage(error.message);
    } finally {
      setImporting(false);
    }
  };

  useEffect(() => {
    const reload = () => setRecords(readReplayRecords());
    window.addEventListener('godseye-records-updated', reload);
    return () => window.removeEventListener('godseye-records-updated', reload);
  }, []);

  const loadRecord = async (record) => {
    if (record.type === 'scan' && record.hexaState) {
      await setInitialStateFromColors(record.hexaState);
    } else if (record.formula) {
      await setAbsoluteFormula(record.formula, { initialScramble: record.initialScramble || '' });
    }
    navigate('/');
  };

  const removeRecord = (id) => {
    deleteReplayRecord(id);
    setRecords(readReplayRecords());
  };

  const removeAll = () => {
    clearReplayRecords();
    setRecords([]);
  };

  return (
    <div className="content-page records-page">
      <section className="page-hero records-hero">
        <div>
          <div className="page-kicker">复盘记录</div>
          <h1>本机记录</h1>
          <p>保存公式复盘和视频识别结果，方便演示时重复打开同一组状态。</p>
        </div>
        <button className="clear-records-btn" onClick={removeAll} disabled={!records.length}>
          <Trash2 size={16} />清空
        </button>
      </section>

      <details className="recognition-settings recognition-advanced">
        <summary>识别高级工具</summary>
        <label>上传接口地址
          <input type="url" value={endpoint} onChange={event => setEndpoint(event.target.value)} disabled={importing} />
        </label>
        <button className="card-expand-btn" onClick={saveEndpoint} disabled={importing}>保存地址</button>
        <label>结果文件的初始打乱（可选）
          <input value={importScramble} onChange={event => setImportScramble(event.target.value)} placeholder="结果文件未包含打乱时填写" disabled={importing} />
        </label>
        <input type="file" accept=".txt,.json,text/plain,application/json" ref={resultInputRef}
          hidden aria-label="导入识别结果文件" onChange={importResult} disabled={importing} />
        <button className="card-expand-btn" onClick={() => resultInputRef.current?.click()} disabled={importing}>
          {importing ? '加载中…' : '导入识别结果（TXT / JSON）'}
        </button>
        {toolMessage && <p role="status">{toolMessage}</p>}
      </details>

      {records.length ? (
        <section className="records-list">
          {records.map(record => (
            <article className="record-row" key={record.id}>
              <div className="record-icon">
                {record.type === 'scan' ? <ScanLine size={20} /> : <PlayCircle size={20} />}
              </div>
              <div className="record-main">
                <div className="record-title-row">
                  <h2>{record.title}</h2>
                  <span>{formatRecordTime(record.createdAt)}</span>
                </div>
                <p>{record.summary || record.source}</p>
                {record.formula && <div className="record-formula">{renderMoveTokens(record.formula)}</div>}
                {record.fileName && <div className="record-file">{record.fileName}</div>}
              </div>
              <div className="record-actions">
                <button onClick={() => loadRecord(record)}>
                  <Play size={15} />载入
                </button>
                <button onClick={() => removeRecord(record.id)}>
                  <Trash2 size={15} />删除
                </button>
              </div>
            </article>
          ))}
        </section>
      ) : (
        <section className="empty-records">
          <ClipboardList size={36} />
          <h2>还没有复盘记录</h2>
          <p>从首页输入公式复盘，或者上传视频识别，记录会自动出现在这里。</p>
        </section>
      )}
    </div>
  );
};

/* ═══════════════════════════════════════════════════════════
   App Root
   ═══════════════════════════════════════════════════════════ */
const BackendHealthProbe = () => {
  useEffect(() => {
    const endpoints = [
      ['solver', `${getSolverApiBase()}/health`],
      ['recognition', `${getRecognitionApiBase()}/health`],
    ];

    endpoints.forEach(async ([name, url]) => {
      try {
        const response = await fetch(url, { cache: 'no-store' });
        console.info(`[GodsEYE backend] ${name}: ${response.status} ${url}`);
      } catch (error) {
        console.warn(`[GodsEYE backend] ${name} unavailable: ${url}`, error);
      }
    });
  }, []);

  return null;
};

function App() {
  return (
    <Router>
      <BackendHealthProbe />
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
            <NavLink to="/formulas" className={({ isActive }) => `nav-tab ${isActive ? 'active' : ''}`}>
              <BookOpen size={18} />
              <span>公式库</span>
            </NavLink>
            <NavLink to="/records" className={({ isActive }) => `nav-tab ${isActive ? 'active' : ''}`}>
              <ClipboardList size={18} />
              <span>记录</span>
            </NavLink>
          </nav>

          <div className="nav-actions">
            <button className="nav-action-btn"><Bell size={18} /></button>
            <FormulaHelpMenu />
            <button className="nav-action-btn"><Settings size={18} /></button>
            <ProfileMenu />
          </div>
        </header>

        <Routes>
          <Route path="/" element={<ReplayView />} />
          <Route path="/formulas" element={<FormulaLibraryPage />} />
          <Route path="/records" element={<RecordsPage />} />
        </Routes>
      </div>
    </Router>
  );
}

export default App;
