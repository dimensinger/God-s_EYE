// The red channel can be clipped on a bright sticker. The same orange often
// has a much smaller (G - B) / chroma in shade. Learn both lobes at comparable
// brightness on this cube. No turn, current cube state or replay input here.
import {warmHue} from './evidence.mjs'

function median(list){
  list.sort((a,b)=>a-b)
  const n=list.length
  return (list[n>>1]+list[(n-1)>>1])*.5
}
function stats(group){
  if(group.length<6||new Set(group.map(s=>s.time)).size<4)return
  const hue=median(group.map(s=>s.h))
  const spread=median(group.map(s=>Math.abs(s.h-hue)))
  return {hue,spread,vote:group.reduce((sum,s)=>sum+s.orange,0)/group.length}
}
function cluster(rows,level,palette){
  const local=rows.filter(r=>Math.abs(r.level-level)<=36)
  if(local.length<12)return
  const pair=palette?.relative?.hue?[palette.relative.red.h,palette.relative.orange.h]:palette?.warm
  let red=pair?.[0],orange=pair?.[1]
  if(!pair){
    // On a recording with no six-face review a single colour must never
    // be split into two. Require agreement from the raw network as well.
    const r=local.filter(s=>s.orange<.2),o=local.filter(s=>s.orange>.8)
    if(r.length<6||o.length<6)return
    red=median(r.map(s=>s.h));orange=median(o.map(s=>s.h))
  }
  if(orange-red<.12)return
  const anchor=(red+orange)*.5
  let boundary=anchor
  for(let j=0;j<3;j++){
    const a=local.filter(s=>s.h<=boundary),b=local.filter(s=>s.h>boundary)
    if(Math.min(a.length,b.length)<5)return
    boundary=(median(a.map(s=>s.h))+median(b.map(s=>s.h)))*.5
  }
  const r=stats(local.filter(s=>s.h<=boundary)),o=stats(local.filter(s=>s.h>boundary))
  if(!r||!o)return
  const gap=o.hue-r.hue
  if(gap<Math.max(.125,4*Math.max(r.spread,o.spread)))return
  if(r.hue>anchor-.035||o.hue<anchor-.035||Math.abs(anchor-boundary)>.45*(orange-red))return
  if(r.vote>.42||o.vote<.42||o.vote-r.vote<.33)return
  if(!pair&&(r.vote>.22||o.vote<.78))return
  return {boundary,gap}
}
const hueOf=c=>{
  if(!c.rgb||c.rgb[0]<68||c.p[1]+c.p[4]<.78||c.borrowed)return
  const h=warmHue(c.rgb)
  if(h!=null&&h>-.48&&h<.69&&c.rgb[0]-Math.min(c.rgb[1],c.rgb[2])>.52*c.rgb[0])return h
}

// This object belongs to one TurnTracker, not to the camera or six-face scan.
// Forget old lighting and never train a later frame on a corrected decision.
export class LiveTint{
  constructor(){this.clear()}
  clear(){this.rows=[];this.last=-Infinity;this.cache=new Map();this.updated=-Infinity}
  apply(frame,palette,points){
    // Six faces can separate red and orange by brightness alone. In that case
    // two hue clusters can be the same sticker under different illumination.
    // Keep the exposure-corrected vote, even if the centres suggest a hue pair.
    const ref=palette?.relative
    if(ref?.light && ref.hue===false){
      if(this.last!==-Infinity)this.clear()
      return points
    }
    const t=frame.t
    if(!Number.isFinite(t))return points
    if(t<=this.last||t-this.last>1.2)this.clear()
    this.last=t
    if(t-this.updated>.25){
      this.updated=t;this.cache.clear()
      this.rows=this.rows.filter(s=>t-s.time<12)
    }
    const pending=[]
    for(let i=0;i<points.length;i++){
      const raw=frame.points[i],p=points[i].p
      const h=hueOf(raw)
      if(h==null)continue
      const level=raw.rgb[0],mass=p[1]+p[4]
      // Do not use the number of red or orange tiles on the face as a prior.
      if(raw.w>=.4&&raw.d<=.16&&raw.p[1]+raw.p[4]>.90){
        pending.push({h,level,orange:raw.p[4]/(raw.p[1]+raw.p[4]),time:t})
      }
      const best=p[4]>p[1]?4:1
      if(raw.w<.19||raw.d>.24||mass<.8||p[best]<=.425||
         p[best]>.9*mass||this.rows.length<12)continue
      // History can settle a tie, but a strong network reading confirmed
      // by the per-cube calibration takes precedence over a room average.
      if(raw.p[best]>.9&&p[best]>.65*mass)continue
      const bin=8+16*Math.floor(level/16)
      if(!this.cache.has(bin))this.cache.set(bin,cluster(this.rows,bin,palette))
      const q=this.cache.get(bin)
      if(!q)continue
      const d=(h-q.boundary)/q.gap
      if(Math.abs(d)<.13||Math.abs(d)>.9||(d>0)===(p[4]>p[1]))continue
      // Preserve all four non-warm probabilities and total red+orange mass.
      const out=p.slice(),vote=1/(1+Math.exp(-10*d))
      out[4]=.76*mass*vote+.24*p[4];out[1]=mass-out[4]
      if((out[4]>out[1])===(d>0)&&Math.max(out[4],out[1])>.425)points[i]={...points[i],p:out}
    }
    this.rows.push(...pending)
    if(this.rows.length>768)this.rows.splice(0,this.rows.length-768)
    return points
  }
}
