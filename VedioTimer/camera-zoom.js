/** 读取当前相机暴露的变焦范围；不支持时返回 null。 */
export function getZoomRange(track) {
  const range = track?.getCapabilities?.().zoom;
  if (!range || !Number.isFinite(range.min) || !Number.isFinite(range.max) || range.max <= range.min) return null;
  return {min:range.min, max:range.max, step:range.step > 0 ? range.step : 0.01};
}
/** 设置相机变焦，并读取实际结果；不使用画面裁切冒充设备变焦。 */
export async function setCameraZoom(track, requested) {
  const range = getZoomRange(track);
  if (!range) throw new Error('当前相机未开放变焦控制');
  if (!Number.isFinite(requested)) throw new Error('无效的变焦值');
  const value = Math.min(range.max, Math.max(range.min, range.min + Math.round((requested-range.min)/range.step)*range.step));
  await track.applyConstraints({...track.getConstraints(), zoom:{exact:value}});
  const actual = track.getSettings().zoom;
  if (!Number.isFinite(actual)) throw new Error('相机未返回实际变焦值，无法确认设置');
  if (Math.abs(actual-value) > Math.max(range.step/2, 0.001)) throw new Error('相机未应用所请求的变焦值');
  return actual;
}
