const viteEnv = import.meta.env || {};

export const DEFAULT_LAN_API_HOST = viteEnv.VITE_LAN_API_HOST || viteEnv.VITE_API_HOST || '127.0.0.1';
const API_CONFIG_VERSION = 'lan-mixed-content-v3';

const normalizeHost = (value) => String(value || '')
  .trim()
  .replace(/^https?:\/\//, '')
  .replace(/\/+$/, '')
  .split('/')[0];

const isLoopbackHost = (host) => {
  const normalized = normalizeHost(host).toLowerCase();
  return !normalized || normalized === 'localhost' || normalized === '127.0.0.1' || normalized === '0.0.0.0';
};

const isNativeAppRuntime = () => {
  if (typeof window === 'undefined') return false;
  return Boolean(
    window.Capacitor?.isNativePlatform?.()
    || window.Capacitor?.getPlatform?.() === 'android'
    || window.navigator?.userAgent?.includes('wv')
  );
};

const hostFromBaseUrl = (value) => {
  try {
    return normalizeHost(new URL(String(value)).hostname);
  } catch {
    return normalizeHost(value).split(':')[0];
  }
};

const readStoredValue = (key, fallback = '') => {
  if (typeof window === 'undefined') return fallback;
  try {
    const value = window.localStorage.getItem(key);
    return value && value.trim() ? value.trim() : fallback;
  } catch {
    return fallback;
  }
};

const migrateStoredApiConfig = () => {
  if (typeof window === 'undefined') return;
  try {
    if (window.localStorage.getItem('godseye.apiConfigVersion') === API_CONFIG_VERSION) return;
    window.localStorage.removeItem('godseye.apiHost');
    window.localStorage.removeItem('godseye.solverApiBase');
    window.localStorage.removeItem('godseye.recognitionApiBase');
    window.localStorage.setItem('godseye.apiConfigVersion', API_CONFIG_VERSION);
  } catch {
    // The default LAN host remains available when storage is unavailable.
  }
};

export const getConfiguredApiHost = () => {
  migrateStoredApiConfig();
  const storedHost = normalizeHost(readStoredValue('godseye.apiHost'));
  if (storedHost) return storedHost;
  if (typeof window === 'undefined') return DEFAULT_LAN_API_HOST;
  const pageHost = normalizeHost(window.location.hostname || '');
  if (!isLoopbackHost(pageHost)) return pageHost;
  return isNativeAppRuntime() ? DEFAULT_LAN_API_HOST : '127.0.0.1';
};

export const setConfiguredApiHost = (host) => {
  if (typeof window === 'undefined') return;
  const normalized = normalizeHost(host);
  try {
    if (normalized) {
      window.localStorage.setItem('godseye.apiHost', normalized);
      window.localStorage.removeItem('godseye.solverApiBase');
      window.localStorage.removeItem('godseye.recognitionApiBase');
    } else {
      window.localStorage.removeItem('godseye.apiHost');
    }
  } catch {
    // Storage can fail in private mode; callers still use the default host.
  }
};

const apiBaseForPort = (port) => `http://${getConfiguredApiHost()}:${port}`;

const readStoredBase = (key, fallback) => {
  if (typeof window === 'undefined') return fallback;
  try {
    const value = window.localStorage.getItem(key);
    if (!value || !value.trim()) return fallback;
    const normalized = value.trim().replace(/\/+$/, '');
    if (isNativeAppRuntime() && isLoopbackHost(hostFromBaseUrl(normalized))) {
      window.localStorage.removeItem(key);
      return fallback;
    }
    return normalized;
  } catch {
    return fallback;
  }
};

export const getSolverApiBase = () => readStoredBase(
  'godseye.solverApiBase',
  viteEnv.VITE_SOLVER_API_BASE || apiBaseForPort(5058)
);

export const getRecognitionApiBase = () => readStoredBase(
  'godseye.recognitionApiBase',
  viteEnv.VITE_RECOGNITION_API_BASE || apiBaseForPort(8765)
);

// Video-to-formula recognition is a separate service from initial-state scanning.
export const getVideoRecognitionEndpoint = () => readStoredValue(
  'godseye.videoRecognitionEndpoint',
  viteEnv.VITE_VIDEO_RECOGNITION_URL || `${apiBaseForPort(8766)}/api/video-recognition`
);

export const setVideoRecognitionEndpoint = (value) => {
  const endpoint = String(value || '').trim();
  if (endpoint) {
    let url;
    try { url = new URL(endpoint); }
    catch (error) { throw new Error('请填写完整的 HTTP 或 HTTPS 上传接口地址', { cause: error }); }
    if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password) {
      throw new Error('请填写完整的 HTTP 或 HTTPS 上传接口地址');
    }
  }
  if (typeof window !== 'undefined') {
    if (endpoint) window.localStorage.setItem('godseye.videoRecognitionEndpoint', endpoint);
    else window.localStorage.removeItem('godseye.videoRecognitionEndpoint');
  }
  return endpoint;
};
