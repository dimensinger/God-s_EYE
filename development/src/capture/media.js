export function cameraReason(e){
  return {NotAllowedError:'没有相机权限，请允许浏览器使用摄像头后重试',
    NotFoundError:'没有找到可用的摄像头，请检查相机权限，或刷新设备列表重新选择',
    NotReadableError:'相机可能被其他应用占用，请关闭后重试',
    OverconstrainedError:'相机不支持这个规格，请换一个分辨率或帧率',
    NotSupportedError:'浏览器不支持这个录像格式'}[e.name]||e.message||String(e)
}
