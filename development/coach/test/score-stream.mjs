// Offline statistics only. This file is never imported by the capture,
// inference or application entry points. Compare publication times, not
// the earlier frames at which the first hypothesis happened to be formed.
import {normalizeEvents} from './normalize.mjs'
import {play} from '../cube.mjs'

export function align(ref,pred,lo=-.15,hi=.65){
  const C=pred.length+1,n=(ref.length+1)*C
  const count=new Uint32Array(n),cost=new Float64Array(n)
  const step=new Uint8Array(n)
  for(let i=1;i<=ref.length;i++){
    const a=ref[i-1]
    for(let j=1;j<C;j++){
      const b=pred[j-1],k=i*C+j,up=k-C
      let best=count[up],err=cost[up],dir=1
      if(count[k-1]>best||count[k-1]===best&&cost[k-1]<err){
        best=count[k-1];err=cost[k-1];dir=2
      }
      const dt=b.t-a.t
      if(a.move===b.move&&dt>=lo-1e-8&&dt<=hi+1e-8){
        const v=count[up-1]+1,loss=cost[up-1]+Math.abs(dt)
        if(v>best||v===best&&loss<err){best=v;err=loss;dir=3}
      }
      count[k]=best;cost[k]=err;step[k]=dir
    }
  }
  const matches=[]
  let i=ref.length,j=pred.length
  while(i&&j){
    const dir=step[i*C+j]
    if(dir===3){
      --i;--j
      matches.push([i,j,Math.round((pred[j].t-ref[i].t)*1e3)])
    }else if(dir===2)j--
    else i--
  }
  return matches.reverse()
}
export function distance(a,b){
  let u=Int32Array.from({length:b.length+1},(_,i)=>i)
  let v=new Int32Array(u.length)
  for(let i=1;i<=a.length;i++){
    v[0]=i
    for(let j=1;j<=b.length;j++)
      v[j]=Math.min(v[j-1]+1,u[j]+1,u[j-1]+(a[i-1].move===b[j-1].move?0:1))
    const t=u;u=v;v=t
  }
  return u[b.length]
}
// A long pause without a turn is never a miss. A screen can also look
// "steady" despite dropping many real actions; keep this measure independent.
export function outages(ref,matches){
  const hits=new Set(matches.map(q=>q[0])),intervals=[]
  let start=-1,maxMissed=0
  const end=i=>{
    if(start<0)return
    maxMissed=Math.max(maxMissed,i-start)
    if(i-start>=3&&ref[i-1].t-ref[start].t>=2-1e-8)
      intervals.push([ref[start].t,ref[i-1].t,i-start])
    start=-1
  }
  for(let i=0;i<ref.length;i++){
    if(hits.has(i)){end(i);continue}
    if(i>0&&ref[i].t-ref[i-1].t>2)end(i)
    if(start===-1)start=i
  }
  end(ref.length)
  return {maxMissed,intervals}
}
export function waits(frames,status,classes){
  let waiting,advised=false,longest=0,duration=0,episodes=0,weak=0
  for(let k=0;k<frames.length;k++){
    const t=frames[k][0],state=classes[Number(status[k])]
    if(state==='commit'||state==='steady'){waiting=null;advised=false;continue}
    if(state==='lost'||state==='limited'){weak++;continue}
    waiting??=t
    const span=t-waiting
    longest=Math.max(longest,span)
    if(span>8&&!advised){advised=true;episodes++}
    if(state==='unsure'||span>1.45)duration+=(frames[k+1]?.[0]??t)-t
  }
  return {episodes,weak,longest,duration}
}
export function performanceOf(initial,events,input){
  const ref=normalizeEvents(events),pred=normalizeEvents(input)
  const matches=align(ref,pred),tight=align(ref,pred,-.08,.35)
  const out=outages(ref,matches)
  const edits=distance(ref,pred)
  let prefix=0
  while(prefix<ref.length&&ref[prefix].move===pred[prefix]?.move)prefix++
  const equal=events.length===input.length&&events.every((x,i)=>input[i].move===x.move)
  const states=stream=>{
    const data=[initial]
    for(const x of stream)data.push(play(data.at(-1),[x.move]))
    return data
  }
  const a=states(ref),b=states(pred)
  const recovered=matches.filter(([i,j])=>a[i]===b[j]&&a[i+1]===b[j+1]).length
  const timely=matches.filter(([i,j])=>i===j&&i<prefix).length
  const first=matches.some(([i,j])=>!i&&!j)
  let start=0
  while(start<prefix&&matches[start]?.[0]===start&&matches[start][1]===start)start++
  return {
    raw:input.length,rawTarget:events.length,ref:ref.length,pred:pred.length,
    exact:edits===0,same:equal,end:a.at(-1)===b.at(-1),prefix,start,first,
    timePrefix:timely,fullState:recovered,edits,matches,tight:tight.length,...out
  }
}
