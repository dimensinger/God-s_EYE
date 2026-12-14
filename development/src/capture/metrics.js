// 分辨率以视频轨道为准。录像与摄像头共用 URFDLB，导出时沿用原采集台的白黄绿蓝红橙顺序。
export function snapshot(row,width,height,model){
  const {roi}=row, side=roi.size*Math.min(width,height)
  const px=(f,c,n)=>Math.max(0,Math.min(n-1,Math.round(f*n+(c-.5)*side-.5)))
  return {columns:['x','y','color','score'],palette:['白','黄','绿','蓝','红','橙'],size:[width,height],
    model,roi,stamp:row.stamp,points:row.points.map(([u,v,c,q])=>[
      px(roi.x,u,width),px(roi.y,v,height),[0,4,2,1,5,3][c],+q.toFixed(4)])}
}

export const mean=a=>a.length?a.reduce((x,y)=>x+y,0)/a.length:null
export function quantile(a,p=.5){
  if(!a.length)return null
  const values=[...a].sort((x,y)=>x-y)
  const index=(a.length-1)*p,i=Math.floor(index)
  return values[i]+(values[i+1]-values[i]||0)*(index-i)
}
export function summarize(sample,seconds){
  const {frames,gaps,latencies,times,confidence,empty,optical=[],stats}=sample
  const readings=key=>stats.map(s=>s[key]).filter(Number.isFinite)
  const diff=key=>{
    const values=readings(key)
    return values.length>=2?Math.max(0,values.at(-1)-values[0]):null
  }
  const rate=key=>diff(key)===null?null:diff(key)/seconds
  const pct=(x,y)=>x!=null&&y>0?100*x/y:null
  const loss=(x,y)=>x!=null&&y!=null?pct(x,x+y):null
  return {seconds,display:frames/seconds,infer:times.length/seconds,
    computeP50:quantile(times),computeP95:quantile(times,.95),interval95:quantile(gaps,.95),
    meanPoints:times.length?confidence.length/times.length:null,meanConfidence:mean(confidence),
    emptyPct:pct(empty,times.length),lag50:quantile(latencies),lag95:quantile(latencies,.95),
    lagSamples:latencies.length,optical:quantile(optical),opticalSamples:optical,
    preview:rate('phoneFrames'),send:rate('sent'),decode:rate('decoded'),rtt50:quantile(readings('rtt')),
    playbackDropPct:pct(diff('playDropped'),diff('playTotal')),
    droppedPct:loss(diff('dropped'),diff('decoded')),lostPct:loss(diff('lost'),diff('received'))}
}
