// A short estimate of physical sticker identity in an arbitrary cube frame.
// Inputs are raw camera observations and the *independent* current readings.
// The colour under dispute is deliberately invisible to motion estimation.
import {closest,transpose,mul,corr,permutation} from '../../src/adapters/puzzles/333/review/view-math.js'
import {FACELETS} from '../../src/adapters/puzzles/333/review/model-state.js'

const identity=Uint8Array.from({length:54},(_,i)=>i)
const turns=[identity,...Array.from('URFDLB',f=>[permutation(f),permutation(f+"'"),permutation(f+'2')]).flat()]
const faceMask=FACELETS.map(({pos})=>{
  let mask=0
  for(let k=0;k<3;k++)if(pos[k])mask|=1<<([1,0,2][k]+(pos[k]<0?3:0))
  return mask
})
const maxAge=3
const enough=.90
function family(q){
  if(q.w<.30||q.d>.18)return -1
  const p=q.p
  if(p[1]+p[4]>.78)return 1
  for(let i=0;i<6;i++)if(p[i]>.72)return i
  return -1
}

// A candidate describes the source of each NEW cell, exactly as permutation()
// does for cube replay. A missing observation supplies no evidence for a turn.
function motion(previous,positions,kinds,t){
  let idle=0,seen=0,wrong=0,suspect=0
  for(let j=0;j<kinds.length;j++){
    const k=positions[j],s=previous[k]
    if(kinds[j]<0||!s||t-s.time>.55)continue
    if(s.kind===kinds[j]){idle++;seen++;continue}
    if(k%9===4)return null
    idle-=2;wrong++;seen++;suspect|=faceMask[k]
  }
  if(seen<4)return null
  if(!wrong)return {map:identity,suspect:0,stable:seen>=6}
  let top=idle,second=-Infinity,win=0,support=0,misses=wrong
  for(let a=1;a<turns.length;a++){
    const p=turns[a]
    if(!(suspect&(1<<Math.floor((a-1)/3))))continue
    let score=0,gain=0,bad=0
    for(let j=0;j<kinds.length;j++){
      const at=positions[j],old=previous[p[at]]
      if(kinds[j]<0||!old||t-old.time>.55)continue
      if(old.kind!==kinds[j]){score-=2;bad++;continue}
      score++
      if(p[at]!==at&&previous[at]&&t-previous[at].time<=.55&&previous[at].kind!==kinds[j])gain++
    }
    if(score>top){
      second=top;win=a;top=score;support=gain;misses=bad
    }else if(score>second)second=score
  }
  if(win&&support>=2&&top>=idle+4&&top-second>=2&&misses<=1&&top>=5)
    return {map:turns[win],suspect:0,stable:misses===0}
  // At a partly obscured crossing we can retain evidence off the involved
  // strips. Never translate a single changed colour into a layer permutation.
  if(wrong>=3)return null
  return {map:identity,suspect,stable:seen-wrong>=7}
}
function warm(c){
  return c.rgb&&!c.borrowed&&c.w>=.30&&(c.d??0)<=.18&&c.p[1]+c.p[4]>=.80
}
const hue=([r,g,b])=>(g-b)/Math.max(1,r-Math.min(g,b))
function suggest(s,raw,q,t){
  if(!s.a||!s.b||t-s.a.t>maxAge||t-s.b.t>maxAge||s.b.t-s.a.t<.065)return
  const p=q.p,side=p[4]>p[1]?4:1,other=5-side,mass=p[1]+p[4]
  if(s.a.side!==other||s.b.side!==other||mass<.8||p[side]<=.425)return
  // A darker orange very often loses its green component. A new, more
  // chromatic orange is *not* evidence of a wrong colour simply because two
  // earlier observations in shadow agreed on red.
  const [r,g]=raw.rgb,h=hue(raw.rgb)
  const r0=(s.a.r+s.b.r)*.5,g0=(s.a.g+s.b.g)*.5,h0=(s.a.h+s.b.h)*.5
  if(r<60||Math.abs(h-h0)>.48||r/r0<.53||r/r0>1.58)return
  const weak=p[side]<.82*mass||raw.p[other]>raw.p[side]
  const dimmer=r<r0*.89||g+18<g0&&h<h0-.06
  if(other===4){
    if(!weak&&!dimmer)return
    if(r>r0*1.09&&h<h0-.17)return
  }else if(!weak||dimmer||h>h0+.095||r>r0*1.11)return
  const a=p.slice()
  a[other]=mass*(weak?.76:.68);a[side]=mass-a[other]
  return {...q,p:a}
}

export class StickerMemory{
  constructor(){this.clear()}
  clear(){
    this.last=-Infinity;this.r=null
    this.grid=Array(54)
  }
  apply(frame,points){
    const {t,r,points:raw}=frame
    if(!r||!Number.isFinite(t)||!raw?.length){this.clear();return points}
    if(t<=this.last||t-this.last>.32)this.clear()
    let ids=identity,orientation=r
    if(this.r){
      const nearest=closest(mul(transpose(r),this.r))
      orientation=mul(r,nearest.rows);ids=nearest.indices
      if(corr(orientation,this.r)<2.62){this.clear();orientation=r;ids=identity}
    }
    const positions=raw.map(c=>ids[c.i]),kinds=raw.map(family)
    const step=this.r&&motion(this.grid,positions,kinds,t)
    if(!step)this.grid=Array(54)
    else{
      if(step.map!==identity)this.grid=Array.from(step.map,k=>this.grid[k])
      if(step.suspect)for(let k=0;k<54;k++)if(faceMask[k]&step.suspect)this.grid[k]=undefined
    }
    this.last=t;this.r=orientation
    // Check the other face of the cubie against the *previous* table. A
    // detection earlier in this frame must not count as its own witness.
    for(let j=0;j<positions.length;j++){
      const k=positions[j],s=this.grid[k]
      if(kinds[j]!==1||k%9===4||!s||t-s.time<=.32)continue
      const pos=FACELETS[k].pos
      const paired=positions.some((a,u)=>a!==k&&kinds[u]>=0&&
        FACELETS[a].pos.every((x,i)=>x===pos[i])&&this.grid[a]?.kind===kinds[u]&&t-this.grid[a].time<=maxAge)
      if(!paired){s.a=null;s.b=null}
    }
    let result=points
    for(let j=0;j<positions.length;j++){
      const k=positions[j],kind=kinds[j],rawCell=raw[j],q=points[j]
      if(kind<0)continue
      let s=this.grid[k]
      if(!s||t-s.time>maxAge||s.kind!==kind)this.grid[k]=s={kind}
      s.time=t
      if(kind!==1||!warm(rawCell))continue
      if(step?.stable&&s.a&&s.b){
        const use=suggest(s,rawCell,q,t)
        if(use){
          if(result===points)result=points.slice()
          result[j]=use
        }
      }
      // Only save unmodified high-quality readings. Current output must
      // never vote for itself or make its own correction last indefinitely.
      const p=q.p,side=p[4]>p[1]?4:1
      if(q.w<.38||q.d>.155||p[side]<enough||rawCell.rgb[0]<65)continue
      if(s.b&&t-s.b.t<.07)continue
      if(s.b&&s.b.side!==side)s.a=null
      else s.a=s.b
      s.b={side,t,r:rawCell.rgb[0],g:rawCell.rgb[1],h:hue(rawCell.rgb)}
    }
    return result
  }
}
