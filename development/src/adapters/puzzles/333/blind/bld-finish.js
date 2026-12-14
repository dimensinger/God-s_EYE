import {stopVerdict} from '../vision/stop-rule.js'
import {trustedPrefix,analyzeBlind} from './bld-groups.js'
import {validScheme} from './bld-cube.js'
export function finishBlind(row,answer){
  const {info,method,mirror,attempts,fallback,liveInfo,track}=answer
  const scheme=validScheme(row.scheme)
  const stopCheck=stopVerdict(answer.stopCheck,row.manualStop)
  const dnf=stopCheck.status==='unsolved'
  const output={ok:false,method,info,mirror,attempts,fallback,liveInfo,track,reason:answer.reason}
  const update={result:output,stopCheck,videoSeconds:info.videoSeconds,analysis:'failed',dnf,prestart:null,tps:null}
  const start=row.estimated?0:row.sync?.start??0
  const duration=row.estimated?info.videoSeconds*1000:row.duration_ms
  if(row.estimated){update.duration_ms=duration;update.sync={estimated:true,start:0}}
  const seq=[]
  for(const e of answer.events||[]){
    const prev=seq.at(-1)
    // 两个同方向、同轴、紧邻的四分之一转按一个半转显示，同时保留中间帧以供回放。
    if(prev&&e.move===prev.move&&e.move[1]!=='2'&&e.sec-prev.sec>0&&e.sec-prev.sec<=.126){
      seq.pop()
      seq.push({...e,move:e.move[0]+'2',ms:(e.sec-start)*1000,halfStart:prev.sec,quarterGap:e.sec-prev.sec,quarter:prev.move,midFrame:prev.frame})
    }else seq.push({...e,ms:(e.sec-start)*1000})
  }
  const complete=!dnf&&answer.ok
  if(!seq.length)return update
  if(seq.some((e,i)=>!Number.isFinite(e.ms)||e.ms<(seq[i-1]?.ms??-Infinity)))throw Error('手序时间顺序错误')
  if(!complete&&!dnf){
    output.reason='成绩按复原计，未能确认完整手序。'
    return update
  }
  const trust=trustedPrefix(answer.proof,answer.times,track?.start)
  if(complete&&trust.issue)output.reason='已校验完整手序，但部分区间画面不连续，请对照原片。'
  const last=complete?Infinity:Math.min(trust.last,
    answer.times?.findLastIndex(t=>(t-start)*1000<=duration+(stopCheck.slack||0)+.01)??-1)
  const report=analyzeBlind(row.initial,seq,scheme,{complete,last})
  Object.assign(output,report)
  if(report.events.length&&answer.viewTrace)output.viewTrace=answer.viewTrace
  if(!complete){
    output.reason=(trust.issue?trust.issue+'。':'')+(report.events.length?'只回放到最后一组归位，后续动作不计。':'未找到可确认归位的完整块组。')
    update.analysis=report.events.length?'partial':'failed'
  }else{
    const count=seq.filter(e=>e.ms<0).length
    if(count){update.dnf=true;update.prestart={count}}
    update.analysis='ready'
    update.tps=duration>0?seq.length*1000/duration:null
  }
  return update
}
