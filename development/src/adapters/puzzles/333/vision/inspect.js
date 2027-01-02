// 持法只取中心色和同一观察期内已看见的格，不用给定的目标去填补遮挡位置。
import {faces} from '../review/phases.js'
import {MistakeWatch} from './misscramble.js'
import {ScrambleGate} from './state-match.js'
const cells=Array.from({length:54},(_,i)=>i).filter(i=>i%9!==4)
const centers=[4,13,22,31,40,49]
const labels=state=>Array.from(state,x=>faces.indexOf(x))
function summary(data){
  return Array.from({length:54},(_,i)=>{
    let best=0,max=0,total=0
    for(let c=0;c<6;c++){
      const v=data[i*6+c]
      total+=v
      if(v>max){best=c;max=v}
    }
    return {best,max,total}
  })
}
function compare(raw,evidence,factor,rot=null){
  let total=0,hit=0
  for(const i of cells){
    const ref=evidence[rot?rot[i]:i]
    if(ref.max<1.7||ref.max<factor*ref.total)continue
    for(let c=0;c<6;c++)total+=raw[6*i+c]
    hit+=raw[6*i+ref.best]
  }
  return {total,hit,rank:2*hit-total}
}
export function orient(local,prior,rotations=globalThis.GE_PHASES.rotations){
  if(!local)return null
  const obs=summary(local),seen=centers.filter(i=>obs[i].max>.52)
  if(!seen.length)return null
  let maps=rotations.filter(rot=>seen.every(i=>Math.floor(rot[i]/9)===obs[i].best))
  if(seen.length===1&&prior&&maps.length>1){
    const candidates=maps.map(rot=>({...compare(local,prior,.72,rot),rot})).sort((a,b)=>b.rank-a.rank)
    const first=candidates[0]
    if(first.hit<4||first.total-first.hit>1.3||first.rank-candidates[1].rank<2)return null
    maps=[first.rot]
  }
  if(maps.length!==1)return null
  const out=new Float32Array(324)
  for(let i=0;i<54;i++)out.set(local.subarray(6*i,6*i+6),maps[0][i]*6)
  return out
}
function tally(frames){
  let rows=frames
  for(let i=0;i<3;i++){
    const vote=new Float32Array(324)
    for(const {grid} of rows)for(let c=0;c<324;c++)vote[c]+=grid[c]
    const ref=summary(vote)
    if(i===2)return ref
    const keep=rows.filter(({grid})=>{
      const {hit,total}=compare(grid,ref,.61)
      return total<3.5||hit>=total*.62
    })
    if(keep.length===rows.length)return ref
    rows=keep
  }
}
export function decision(evidence,target){
  const conflicts=[],types=new Set()
  let seen=0,other=0,firm=0
  for(const i of cells){
    const {max,total,best}=evidence[i]
    if(max<=1.8||max<total*.70)continue
    seen++
    if(best===target[i])continue
    conflicts.push(i)
    if(max<2.45||max<total*.73)continue
    firm++
    types.add(best*6+target[i])
    if(!((best===1&&target[i]===4)||(best===4&&target[i]===1)))other++
  }
  const matched=seen-conflicts.length
  let status='pending'
  if(seen>=9&&firm>=3&&types.size>=3&&other>=2)status='wrong'
  else if(seen>=9&&other<=1&&matched>=.79*seen)status='match'
  return {status,seen,matched,conflicts}
}
export class Inspection {
  // 对不对由 gate 判，只露一面、中心有标志也能判。这里累计的格数用来显示进度。
  constructor(initial,gate=new ScrambleGate(initial)) {
    this.gate=gate
    this.target=labels(initial)
    this.frames=[];this.pending=[]
    this.last=-Infinity
    this.result={status:'pending'}
  }
  add(local,stamp){
    this.gate.add(local,stamp)
    const grid=orient(local,this.ref)
    this.frames=this.frames.filter(f=>stamp-f.stamp<=10)
    this.pending=this.pending.filter(f=>stamp-f.stamp<.65)
    if(grid&&grid.reduce((a,b)=>a+b,0)>=6){
      const test=this.ref&&compare(grid,this.ref,.74)
      if(test&&test.total>=4&&test.total-test.hit>=2.5&&test.hit<test.total*.67){
        this.pending.push({grid,stamp})
        if(this.pending.length>=3){
          this.frames=this.pending;this.pending=[];this.last=stamp
        }
      }else{
        this.pending=[];this.frames.push({grid,stamp});this.last=stamp
      }
    }
    this.ref=tally(this.frames)
    this.result=decision(this.ref,this.target)
    return this.status(stamp)
  }
  status(stamp){
    const verdict=this.gate.status(stamp),{cells:seen,conflicts}=this.gate
    if(verdict==='wrong')return {status:'wrong',seen,matched:seen-conflicts.length,conflicts}
    const own=this.gathered(stamp)
    if(verdict==='match'&&own.status!=='match')return {status:'match',seen,matched:seen-conflicts.length,conflicts}
    return own.status==='wrong'?{status:'pending'}:own
  }
  gathered(stamp){
    if(stamp-this.last>1.35||this.pending.length>=2)return {status:'pending',moving:this.pending.length>=2}
    return this.result
  }
}
export class ScrambleProgress {
  constructor(text){
    this.moves=text.split(' ')
    this.watch=new MistakeWatch(this.moves)
    this.at=-Infinity
  }
  add(local,stamp){
    const {wrong,fault,step:now}=this.watch.add(local,stamp)
    if(now!=null){
      if(this.previous?.step===now&&stamp-this.previous.stamp<.6){this.confirmed=now;this.at=stamp}
      this.previous={step:now,stamp}
    }
    const total=this.moves.length
    if(wrong){
      const evidenceAt=this.watch.last?.stamp??-Infinity
      if(stamp-evidenceAt<=this.watch.rule.hold)return {status:'misscramble',step:null,total,fault,evidenceAt}
    }
    const step=stamp-this.at<=1.6?this.confirmed:null
    return {status:'tracking',step,total,next:step==null?null:this.moves[step]}
  }
}
