import {zh} from './stored-text.js'
import builtins from '../generated/platforms.js'

export function selectPlatform(env=globalThis,profiles=builtins){
  const nav=env.navigator||{}
  const caps=Object.freeze({
    platform:nav.userAgentData?.platform||nav.platform||nav.userAgent||'',
    cores:nav.hardwareConcurrency||0,memoryGB:nav.deviceMemory||0,
    webgpu:!!nav.gpu,videoEncoder:!!env.VideoEncoder,videoFrame:!!env.VideoFrame,
    mediaRecorder:!!env.MediaRecorder,offscreenCanvas:!!env.OffscreenCanvas
  })
  const base=profiles.find(p=>p.meta.id==='generic')
  const profile=profiles.find(p=>p.impl.matches(caps))||base
  const settings={...base.impl,...profile.impl,...profile.impl.tune?.(caps)}
  for(const key of ['bufferMiB','bufferSeconds','maxPending','inferenceQueue','previewMs']){
    if(!Number.isFinite(settings[key])||settings[key]<=0)throw Error(zh('platform.invalid',{key}))
  }
  return Object.freeze({...settings,id:profile.meta.id,label:profile.meta.label,caps})
}
export const platform=selectPlatform()
export function queueLimit(w,h,hz,profile=platform){
  return Math.max(2,Math.min(profile.maxPending,Math.ceil(hz*profile.bufferSeconds),
    Math.floor(profile.bufferMiB*1024*1024/(w*h*4))))
}

// 显式白名单，不导出设备标签、硬件标识、用户代理、打乱、图像或训练记录。
export function compatibility(camera,engine,profile=platform){
  const c=profile.caps
  const format=camera?.format?.formats?.[camera.format.active]
  const num=x=>Number.isFinite(x)?Math.round(x*100)/100:null
  return {
    schema:1,platform:profile.id,compute:engine?.provider||null,classic:!!globalThis.GE_BUILD?.classic,
    features:{webgpu:c.webgpu,videoEncoder:c.videoEncoder,videoFrame:c.videoFrame,
      mediaRecorder:c.mediaRecorder,offscreenCanvas:c.offscreenCanvas},
    input:camera?.connected?{driver:camera.driver,requested:camera.requested,attempts:camera.attempts,
      width:num(camera.video.videoWidth),height:num(camera.video.videoHeight),
      trackFPS:num(camera.hz),previewFPS:num(camera.measured||null),
      codec:format?.codec??'media',preference:format?.hardwareAcceleration??null}:null
  }
}
