// 按模型时间逐帧渲染，无需播放原片或使用录屏接口。编码速度不影响视频里的转速。
import {zh} from '../../../../core/stored-text.js'
import {BufferTarget,Mp4OutputFormat,Output,VideoSample,VideoSampleSource,canEncodeVideo} from 'mediabunny'
import {exportRenderer} from './model-renderer.js'
import {sampleColors,gifStream} from './model-gif.js'

export const formats={
  mp4:{size:720,fps:60,mime:'video/mp4'},
  gif:{size:480,fps:25,mime:'image/gif'}
}
const delay=()=>new Promise(done=>setTimeout(done,0))
const bitRate=6_000_000
async function encoder(size){
  if(!globalThis.VideoFrame||!globalThis.VideoEncoder)return null
  for(const hardwareAcceleration of ['prefer-software','no-preference']){
    const cfg={width:size,height:size,bitrate:bitRate,hardwareAcceleration,latencyMode:'quality'}
    try{if(await canEncodeVideo('avc',cfg))return hardwareAcceleration}catch{}
  }
  return null
}
let support
export const mp4Support=()=>support??=encoder(formats.mp4.size)

export function frameSchedule(duration,fps){
  const active=Math.max(1,Math.round((duration-2)*fps)),count=2*fps+active
  if(!Number.isSafeInteger(count)||duration<2)throw Error(zh('export.badLength'))
  // 动画区间仅在首尾不足一帧处取整，首尾静帧分别严格占一秒。
  return {count,time:i=>i<fps?0:i>=fps+active?duration:1+(i-fps+.5)*(duration-2)/active}
}

async function mp4Writer(signal,fps){
  const hardwareAcceleration=await mp4Support()
  if(!hardwareAcceleration)throw Error(zh('export.noH264'))
  signal.throwIfAborted()
  const target=new BufferTarget()
  const output=new Output({target,format:new Mp4OutputFormat({fastStart:'in-memory'})})
  let encoded=0
  const stream=new VideoSampleSource({codec:'avc',bitrate:bitRate,hardwareAcceleration,latencyMode:'quality',
    keyFrameInterval:1,onEncodedPacket:()=>encoded++})
  output.addVideoTrack(stream,{frameRate:fps})
  const cancel=()=>{
    if(output.state==='started'||output.state==='pending')output.cancel().catch(()=>{})
  }
  // 个别编码器虽能通过探测，实际提交时会停住。不继续排队，也不下载缺首尾的文件。
  const checked=async operation=>{
    let timer
    const stalled=new Promise((_,reject)=>{
      timer=setTimeout(()=>reject(Error(zh('export.stalled'))),20000)
    })
    try{return await Promise.race([operation,stalled])}
    finally{clearTimeout(timer)}
  }
  signal.addEventListener('abort',cancel,{once:true})
  const detach=()=>signal.removeEventListener('abort',cancel)
  try{await checked(output.start())}catch(e){detach();cancel();throw e}
  return {
    async frame(image,i){
      const sample=new VideoSample(image,{timestamp:i/fps,duration:1/fps})
      try{await checked(stream.add(sample))}finally{sample.close()}
    },
    async finish(count){
      await checked(output.finalize())
      detach()
      if(!target.buffer?.byteLength||encoded!==count)throw Error(zh('export.missing'))
      return new Blob([target.buffer],{type:formats.mp4.mime})
    },
    close(){detach();if(output.state==='started')cancel()}
  }
}

export async function encodeModel(plan,{format,shadow,signal,progress}){
  const {size,fps}=formats[format],gif=format==='gif'
  const schedule=frameSchedule(plan.duration,fps)
  signal.throwIfAborted()
  const scene=exportRenderer(size,gif)
  const pixels=()=>scene.ctx.getImageData(0,0,size,size).data
  let writer,stream,last
  let update=performance.now()
  async function yieldIfNeeded(i){
    if(performance.now()-update<38)return
    progress?.(i/schedule.count,scene.image)
    await delay()
    signal.throwIfAborted()
    update=performance.now()
  }
  try{
    if(gif){
      const colors=new Map()
      for(let i=0;i<=14;i++){
        scene.draw(plan.frame(i===0?0:i===14?plan.duration:1+(plan.duration-2)*i/14,shadow))
        sampleColors(colors,pixels())
        await yieldIfNeeded(0)
      }
      stream=gifStream(size,colors)
    }else writer=await mp4Writer(signal,fps)
    for(let i=0;i<schedule.count;i++){
      signal.throwIfAborted()
      const current=plan.frame(schedule.time(i),shadow)
      const same=last&&last.index===current.index&&last.amount===current.amount
      if(!same)scene.draw(current)
      if(gif){
        if(!same||!stream.extend(100/fps))stream.frame(pixels(),100/fps)
      }else await writer.frame(scene.image,i)
      last=current
      await yieldIfNeeded(i+1)
    }
    const blob=gif?stream.finish():await writer.finish(schedule.count)
    signal.throwIfAborted()
    progress?.(1,scene.image)
    return blob
  }finally{writer?.close();scene.close()}
}
