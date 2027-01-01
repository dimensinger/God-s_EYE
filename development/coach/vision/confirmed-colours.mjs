// A second, independent coordinate system for a confirmed physical cube.
// Anonymous pose axes can be relabelled by the camera at any instant.
// previousSlot = permutation(move)[currentSlot], including during recovery.
import {FACES} from '../cube.mjs'
import {frames,warmHue} from './evidence.mjs'
import {permutation} from '../../src/adapters/puzzles/333/review/view-math.js'
import {moves} from './recovery.mjs'

const identity=()=>Uint8Array.from({length:54},(_,i)=>i)
const sources=[identity(),...moves.map(permutation)]
const folded=c=>c===4?1:c
const colour=c=>FACES.indexOf(c)
const warm=c=>c===1||c===4
const sharp=p=>p.indexOf(Math.max(...p))
const family=q=>{
  if(q.w<.31||q.d>.18||q.borrowed)return -1
  if(q.p[1]+q.p[4]>.76)return 1
  const k=sharp(q.p)
  return q.p[k]>=.70?folded(k):-1
}
// Register without seeing a red-versus-orange decision (even on centres).
// Accept an unchanged slot only if no close competing turn could have
// supplied a different sticker there. A regrip never permutes physical IDs.
function register(frame,labels){
  const values=[],anchors=[]
  let other=0
  for(const q of frame.points){
    const k=family(q)
    if(k===-1)continue
    if(k!==1){
      other++
      if(q.i%9===4)anchors.push([q.i,k])
    }
    values.push([q.i,k])
  }
  const direct=anchors.length<2?null:frames.filter(v=>anchors.every(([i,k])=>v.ids[i]===k*9+4))
  const central=direct?.length===1?direct[0].ids:null
  if(values.length<8||other<5)return {central}
  let err=Infinity,second=Infinity,view
  for(const {ids} of frames){
    let loss=0
    for(const [i,k] of values)if(folded(labels[ids[i]])!==k)loss+=i%9===4?2:1
    if(loss<err){second=err;err=loss;view=ids}
    else if(loss<second)second=loss
  }
  if(err>(values.length>=12?1:0)||second<err+2||central&&central!==view)return {central}
  // No target colour is allowed in the orientation/turn check. The family
  // supplies at most a weak constraint. Reject alternative poses as well.
  const safe=new Uint8Array(54).fill(1)
  for(const {ids} of frames){
    let centerLoss=0
    for(const [i,k] of values)if(i%9===4&&folded(labels[ids[i]])!==k)centerLoss+=2
    if(centerLoss>=err+2)continue
    for(let j=1;j<sources.length;j++){
      const map=sources[j]
      let misses=0
      for(let a=0;a<values.length;a++){
        const [i,k]=values[a]
        if(folded(labels[map[ids[i]]])!==k)misses+=i%9===4?2:1
        if(misses>=err+2)break
      }
      if(misses>=err+2)continue
      if(misses<err)return {central}
      for(const [i,k] of values)if(k===1&&map[ids[i]]!==view[i])safe[i]=0
    }
  }
  return {view,safe,central,strong:err===0&&values.length>=10&&second>=3}
}
function change(q,side,strength){
  const p=q.p.slice(),mass=p[1]+p[4]
  p[side]=mass*strength;p[5-side]=mass-p[side]
  return {...q,p}
}
function sample(cell){
  if(!cell.rgb||cell.w<.31||cell.d>.18||cell.borrowed||cell.p[1]+cell.p[4]<.79)return
  const [r,g,b]=cell.rgb,h=warmHue(cell.rgb)
  if(h==null||h<-.46||h>.78||r<60||b>.62*r)return
  return {h,l:Math.log(r+.32*g)}
}
const middle=a=>a.sort((x,y)=>x-y)[a.length>>1]
// Estimate a local boundary from independent, previously confirmed RGB
// readings. A stationary sticker is capped. The brighter class alone cannot
// split a distribution. No adjusted probability is added to this bank.
function models(samples,t){
  const warmSets=[[],[]]
  for(const rows of samples){
    if(!rows)continue
    for(const q of rows)if(t-q.t<36)warmSets[+(q.side===4)].push(q)
  }
  function fit(groups){
    if(groups.some(g=>g.length<5||new Set(g.map(x=>x.t)).size<3))return
    const [a,b]=groups.map(g=>middle(g.map(x=>x.h)))
    const noise=Math.max(...groups.map((g,i)=>middle(g.map(x=>Math.abs(x.h-(i?b:a))))))
    if(b-a<Math.max(.105,3.5*noise))return
    return {center:(a+b)/2,gap:b-a}
  }
  const global=fit(warmSets),local=new Map()
  return q=>{
    const bin=Math.round(q.l*8)
    if(!local.has(bin))local.set(bin,fit(warmSets.map(g=>g.filter(x=>Math.abs(x.l-bin/8)<.18))))
    const model=local.get(bin)||global
    if(!model)return
    const z=(q.h-model.center)/model.gap
    if(Math.abs(z)<.22||Math.abs(z)>1.05)return
    return {side:z>0?4:1,confidence:Math.min(.89,.56+.5*Math.abs(z)),z:Math.abs(z)}
  }
}

export class ConfirmedColours{
  constructor(initial,level=1){
    this.level=level
    this.origin=identity()
    this.initial=Uint8Array.from(initial,colour)
    this.labels=this.initial.slice()
    this.clear()
  }
  clear(){
    this.last=-Infinity
    this.cache=null;this.updated=-Infinity
    this.readings=Array(54)
    this.history=Array(54)
    this.lock=-Infinity
  }
  commit(path){
    for(const word of path){
      const old=this.origin,map=permutation(word)
      this.origin=map.map(i=>old[i])
    }
    this.labels=this.origin.map(i=>this.initial[i])
    this.lock=-Infinity
  }
  apply(frame,ref,points){
    const t=frame.t
    if(t<=this.last||t-this.last>1.2)this.clear()
    if(ref?.relative?.light&&ref.relative.hue===false){
      if(this.last!==-Infinity)this.clear()
      return points
    }
    if(!frame.r||!frame.points?.length||!Number.isFinite(t))return points
    this.last=t
    const {view,safe,strong,central}=register(frame,this.labels)
    const stable=strong&&t-this.lock<=.22
    this.lock=strong?t:-Infinity
    if(this.level>1&&t-this.updated>=.26){
      this.cache=models(this.readings,t)
      this.updated=t
    }
    let out=points
    for(let j=0;j<points.length;j++){
      const raw=frame.points[j],q=points[j],i=q.i
      const p=q.p,m=p[1]+p[4]
      if(m<.83||Math.max(p[1],p[4])<=.425)continue
      const rgb=sample(raw)
      if(!rgb)continue
      const center=i%9===4&&central
      const slot=center?central[i]:view&&safe[i]?view[i]:null
      const id=slot==null?-1:this.origin[slot]
      const side=this.initial[id],seen=p[1]>p[4]?1:4,ratio=p[seen]/m
      const votes=this.history[id]
      const witnessed=votes&&t-votes.last<=8&&t-votes.first<=10&&votes.n>=2
      const advice=this.cache?.(rgb)
      let choice
      if(warm(side)&&side!==seen){
        // V1 requires two strong *camera* readings at this very sticker,
        // mapped through confirmed actions only. No hypothetical transition.
        if(witnessed&&(ratio<.87||raw.p[side]>.48||advice?.side===side))
          choice=change(q,side,.78)
        // V2 can additionally use the reviewed state if warm-blind evidence
        // agrees on this physical ID. Do not let a proposal certify itself.
        if(this.level>1&&(center||stable)&&(!advice||advice.side===side)&&
           (center||witnessed||ratio<.87||raw.p[side]>.2||advice?.side===side))
          choice=change(q,side,.83)
      }
      if(advice&&advice.side!==seen&&(!warm(side)||advice.side===side)&&
         (ratio<.83||raw.p[advice.side]>.48||advice.z>.4&&ratio<.975))
        choice=change(q,advice.side,advice.confidence)
      if(choice){
        if(out===points)out=points.slice()
        out[j]=choice
      }
      if(!warm(side)||raw.w<.4||raw.d>.14)continue
      // Only direct, clear, uncorrected observations enter the identity bank.
      if(raw.p[side]>.83){
        if(!votes||t-votes.last>8||t-votes.first>10)this.history[id]={n:1,first:t,last:t}
        else if(t-votes.last>=.066){votes.n++;votes.last=t}
      }
      if(this.level>1&&(center||stable)){
        const rows=this.readings[id]??=[]
        if(!rows.length||t-rows.at(-1).t>=.14){
          rows.push({...rgb,side,t})
          if(rows.length>12)rows.shift()
        }
      }
    }
    return out
  }
}
