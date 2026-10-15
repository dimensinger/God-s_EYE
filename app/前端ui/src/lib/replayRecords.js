const RECORD_KEY = 'godseye.replayRecords.v1';
const MAX_RECORDS = 80;

const safeParse = (value, fallback) => {
  try {
    return JSON.parse(value);
  } catch {
    return fallback;
  }
};

export const readReplayRecords = () => {
  if (typeof window === 'undefined') return [];
  const records = safeParse(window.localStorage.getItem(RECORD_KEY) || '[]', []);
  return Array.isArray(records) ? records : [];
};

export const saveReplayRecord = (record) => {
  if (typeof window === 'undefined') return null;
  const records = readReplayRecords();
  const nextRecord = {
    id: `${Date.now()}-${Math.random().toString(16).slice(2)}`,
    createdAt: new Date().toISOString(),
    ...record,
  };
  const nextRecords = [nextRecord, ...records].slice(0, MAX_RECORDS);
  window.localStorage.setItem(RECORD_KEY, JSON.stringify(nextRecords));
  window.dispatchEvent(new CustomEvent('godseye-records-updated', { detail: nextRecord }));
  return nextRecord;
};

export const deleteReplayRecord = (id) => {
  if (typeof window === 'undefined') return;
  const nextRecords = readReplayRecords().filter(record => record.id !== id);
  window.localStorage.setItem(RECORD_KEY, JSON.stringify(nextRecords));
  window.dispatchEvent(new Event('godseye-records-updated'));
};

export const clearReplayRecords = () => {
  if (typeof window === 'undefined') return;
  window.localStorage.removeItem(RECORD_KEY);
  window.dispatchEvent(new Event('godseye-records-updated'));
};

export const formatRecordTime = (isoString) => {
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return '未知时间';
  return date.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  });
};
