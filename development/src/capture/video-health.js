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
  if(gap>.35)issue='最长有 '+gap.toFixed(2)+' 秒没有新画面'
  else if(expected-seconds>.65)issue='画面仅覆盖 '+seconds.toFixed(2)+' 秒，观察和计时共 '+expected.toFixed(2)+' 秒'
  else if(frames<4||seconds<.15)issue='有效画面太少'
  else if(hz<5)issue='实际仅 '+hz.toFixed(1)+' FPS，解算至少需要 5 FPS'
  if(issue)issue='录像不完整 · 共 '+frames+' 帧，'+issue+'。'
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
    health.issue='录像不完整 · 采集 '+capture.received+' 帧，文件仅保存 '+result.frames+' 帧。'
  if(health.issue&&capture.drops)health.issue+=' 录像队列积压，跳过 '+capture.drops+' 帧。'
  if(health.issue&&capture.switched)health.issue+=' 下一把将尝试备用编码。'
  return health
}
export async function videoHealth(blob,expected,capture){
  let input
  try{
    input=new Input({source:new BlobSource(blob),formats:ALL_FORMATS})
    const track=await input.getPrimaryVideoTrack()
    return compareCapture(await trackHealth(track,expected),capture)
  }catch{
    return compareCapture({issue:'无法核验录像的帧数和时长，请检查原片。'},capture)
  }finally{input?.dispose()}
}
