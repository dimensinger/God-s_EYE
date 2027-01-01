import {matchOrientation,startingView} from './turn-tracker.js'
import {turnSample} from './turn-sample.js'

// 白顶绿前的起止停留段用同一组几何格心计数。无可靠投影时返回空，不拿模型输出充当真值。
export function compareColors(before,after,times,engine,home){
  const stats={frames:0,total:0,before:0,after:0,gained:0,lost:0,changed:0}
  const top=(m,k)=>{
    const base=k*22+3
    let best=0
    for(let c=1;c<6;c++)if(m[base+c]>m[base+best])best=c
    return best
  }
  let last=-Infinity
  for(let i=0;i<times.length;i++){
    const time=times[i]
    if(time-times[0]>.62&&times.at(-1)-time>.62||time-last<.065)continue
    last=time
    const obs=turnSample(before[i],engine.calibrationCamera(before[i]))
    if(!obs)continue
    const match=matchOrientation(obs,home||startingView)
    if(!match||match.delta>25||match.faces.length<2)continue
    stats.frames++
    for(const face of match.faces){
      const c=match.labels[face.i]
      for(const [,k] of face.clean){
        const a=top(before[i].matrix,k),b=top(after[i].matrix,k)
        stats.total++
        if(a===c)stats.before++
        if(b===c)stats.after++
        if(a!==b)stats.changed++
        if(a!==c&&b===c)stats.gained++
        if(a===c&&b!==c)stats.lost++
      }
    }
  }
  return stats
}
