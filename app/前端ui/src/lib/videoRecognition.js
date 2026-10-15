const MOVE_TOKEN = /^(?:[URFDLBurfdlb]w?|[MESxyz])(?:2'?|'2?)?$/;

export const normalizeRecognitionFormula = (value) => {
  const text = Array.isArray(value) ? value.join(' ') : value;
  if (typeof text !== 'string' || !text.trim()) throw new Error('识别结果没有动作公式');
  const tokens = text.trim().replace(/[’‘´`]/g, "'").split(/\s+/);
  const invalid = tokens.find(token => !MOVE_TOKEN.test(token));
  if (invalid) throw new Error(`公式含有不支持的动作：${invalid.slice(0, 40)}`);
  return tokens.join(' ');
};

export const parseRecognitionResult = (payload) => {
  if (typeof payload === 'string') {
    const text = payload.trim();
    if (/^(?:\{|\[|")/.test(text)) {
      try { payload = JSON.parse(text); }
      catch { throw new Error('识别结果不是有效的 JSON'); }
    }
  }
  if (payload?.ok === false || ['error', 'failed', 'canceled'].includes(payload?.status)) {
    throw new Error(payload.message || payload.error || '视频识别失败');
  }
  const result = payload?.result ?? payload;
  // Keep the backend's score-ranked first candidate; never choose a solved candidate instead.
  const candidate = result?.candidates?.[0];
  const formula = normalizeRecognitionFormula(
    typeof result === 'string' || Array.isArray(result)
      ? result : result?.formula ?? result?.moves ?? candidate?.path
  );
  const initialScramble = result?.initial_scramble ?? result?.run_metadata?.arguments?.scramble;
  return {
    formula,
    initialScramble: initialScramble ? normalizeRecognitionFormula(initialScramble) : '',
    // Timing spans are detected for handoff only, not used for animation speed.
    hasTiming: Boolean(result?.timestamps || candidate?.trace?.some(step =>
      step.start_seconds != null || step.end_seconds != null
    )),
  };
};

const readResponse = async (response) => {
  const text = await response.text();
  let payload = text;
  try { payload = JSON.parse(text); } catch { /* Plain-text formulas are supported. */ }
  if (!response.ok) {
    const detail = typeof payload === 'object' && payload ? payload.message || payload.error : '';
    throw new Error(detail || `识别接口请求失败（HTTP ${response.status}）`);
  }
  return payload;
};

const waitForPoll = (signal, intervalMs) => new Promise((resolve, reject) => {
  const aborted = () => {
    clearTimeout(timer);
    signal.removeEventListener('abort', aborted);
    reject(new DOMException('已停止等待', 'AbortError'));
  };
  const timer = setTimeout(() => {
    signal.removeEventListener('abort', aborted);
    resolve();
  }, intervalMs);
  signal.addEventListener('abort', aborted, { once: true });
  if (signal.aborted) aborted();
});

export const recognizeVideo = async ({
  endpoint, file, initialScramble = '', signal, onProgress = () => {},
  fetchImpl = fetch, pollIntervalMs = 1200, timeoutMs = 60 * 60 * 1000,
}) => {
  if (!endpoint) throw new Error('请先填写并保存视频识别上传接口地址');
  const uploadUrl = new URL(endpoint);
  if (!['http:', 'https:'].includes(uploadUrl.protocol) || uploadUrl.username || uploadUrl.password) {
    throw new Error('上传接口必须是完整的 HTTP 或 HTTPS 地址');
  }
  if (!file) throw new Error('请先选择视频');
  const controller = new AbortController();
  const abort = () => controller.abort();
  signal?.addEventListener('abort', abort, { once: true });
  if (signal?.aborted) controller.abort();
  let timedOut = false;
  const timer = setTimeout(() => { timedOut = true; controller.abort(); }, timeoutMs);
  try {
    if (controller.signal.aborted) throw new DOMException('已停止等待', 'AbortError');
    const body = new FormData();
    body.append('video', file, file.name || 'video.mp4');
    if (initialScramble.trim()) body.append('scramble', normalizeRecognitionFormula(initialScramble));
    onProgress({ message: '正在上传视频…', stage: 'upload' });
    let payload = await readResponse(await fetchImpl(uploadUrl.href, {
      method: 'POST', body, signal: controller.signal,
    }));
    let statusUrl = payload?.status_url ? new URL(payload.status_url, uploadUrl).href : '';
    while (payload?.job_id || ['queued', 'pending', 'running', 'processing'].includes(payload?.status)) {
      if (['done', 'completed', 'success', 'error', 'failed', 'canceled'].includes(payload?.status)) break;
      if (!statusUrl) throw new Error('后端已接收任务，但缺少 status_url，无法查询识别结果');
      const pollUrl = new URL(statusUrl);
      if (!['http:', 'https:'].includes(pollUrl.protocol) || pollUrl.username || pollUrl.password) {
        throw new Error('后端返回了无效的任务查询地址');
      }
      onProgress({ message: payload.message || '视频已上传，正在识别…', progress: payload.progress,
        stage: payload.stage, stageProgress: payload.stage_progress,
        processedFrames: payload.processed_frames, totalFrames: payload.total_frames,
        totalFramesEstimated: payload.total_frames_estimated,
        updatedAt: payload.updated_at, startedAt: payload.started_at });
      await waitForPoll(controller.signal, pollIntervalMs);
      payload = await readResponse(await fetchImpl(statusUrl, { signal: controller.signal }));
      if (payload?.status_url) statusUrl = new URL(payload.status_url, uploadUrl).href;
      if (!payload?.status && !payload?.job_id) break;
    }
    if (controller.signal.aborted) throw new DOMException('已停止等待', 'AbortError');
    if (['done', 'completed', 'success'].includes(payload?.status)) {
      onProgress({ message: '动作公式识别完成', stage: 'done', stageProgress: 1 });
    }
    return parseRecognitionResult(payload);
  } catch (error) {
    if (timedOut) throw new Error('识别等待超时，请检查后端任务状态后重试', { cause: error });
    if (error.name === 'TypeError' && !controller.signal.aborted) {
      throw new Error('无法连接视频识别后端，请检查地址、同一局域网及跨域配置', { cause: error });
    }
    throw error;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', abort);
  }
};
