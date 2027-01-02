import {zh} from '../core/stored-text.js'
import {Input,BlobSource,ALL_FORMATS,EncodedPacketSink} from 'mediabunny'

// 读取封装内的真实时间戳。标称 FPS 和容器时长都无法发现只有首尾几帧的 MP4。
export async function trackHealth(track,expected=0){
  const times=[]
  const sink=new EncodedPacketSink(track)
  for await(const packet of sink.packets(undefined,undefined,{metadataOnly:true})){
    if(Number.isFinite(packet.timestamp))times.push(packet.timestamp)
  }
  times.sort((a,b)=>a-b) // 含 B 帧时解码顺序与显示顺序不同
  const frames=times.length,seconds=frames?times.at(-1)-times[0]:0
  const hz=seconds>0?(frames-1)/seconds:0
  let gap=0
  for(let i=1;i<frames;i++)gap=Math.max(gap,times[i]-times[i-1])
  let issue=''
  if(gap>.35)issue=zh('health.gap',{sec:gap.toFixed(2)})
  else if(expected-seconds>.65)issue=zh('health.short',{sec:seconds.toFixed(2),expected:expected.toFixed(2)})
  else if(frames<4||seconds<.15)issue=zh('health.few')
  else if(hz<5)issue=zh('health.slow',{fps:hz.toFixed(1)})
  if(issue)issue=zh('health.incomplete',{detail:zh('health.summary',{frames,issue})})
  // 局部停顿需要提示，但只要有效帧足够，仍允许离线尝试。
  return {frames,seconds,hz,gap,issue,usable:frames>=4&&seconds>=.15&&hz>=5}
}

// 录像和实时感知从同一回调分流。这里仅比对录像输入、编码包和文件，保留实际 PTS 告警。
export function compareCapture(result,capture){
  if(!capture)return result
  const health={...result,capture:{...capture}}
  if(!Number.isFinite(result.frames))return health
  const missing=Math.max(0,capture.received-result.frames)
  if(missing>=3&&missing>=capture.received*.05&&!health.issue)
    health.issue=zh('health.incomplete',{detail:zh('health.saved',{received:capture.received,saved:result.frames})})
  if(health.issue&&capture.drops)health.issue=zh('health.queue',{detail:health.issue,n:capture.drops})
  if(health.issue&&capture.switched)health.issue=zh('health.fallback',{detail:health.issue})
  return health
}
export async function videoHealth(blob,expected,capture){
  let input
  try{
    input=new Input({source:new BlobSource(blob),formats:ALL_FORMATS})
    const track=await input.getPrimaryVideoTrack()
    return compareCapture(await trackHealth(track,expected),capture)
  }catch{
    return compareCapture({issue:zh('health.unknown')},capture)
  }finally{input?.dispose()}
}
