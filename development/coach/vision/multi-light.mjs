// Distributions for the current physical cube. No model parameters, device
// identifiers, photographs or colour history survive a camera session.
import {closest,transpose,mul,corr} from '../../src/adapters/puzzles/333/review/view-math.js'
import {frames,warmHue} from './evidence.mjs'
import {exposure} from './relative.mjs'

const cap=(v,a,b)=>Math.max(a,Math.min(b,v))
const median=a=>{
  a.sort((x,y)=>x-y)
  return (a[a.length>>1]+a[(a.length-1)>>1])/2
}
const same=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
const front=[0,0,1]
function normal(r,f){
  if(!r)return front
  const i=[1,0,2][f%3],s=f<3?1:-1
  return [s*r[i],-s*r[3+i],s*r[6+i]]
}
function sample(q,n,shift=0){
  if(!q.rgb||q.w<.25||q.d>.18||q.borrowed||q.glare>.16||q.keep<.55)return
  const [r,g,b]=q.rgb
  if(r<55||g>.82*r||b>.63*r||q.p[1]+q.p[4]<.65)return
  const h=warmHue(q.rgb)
  if(h==null||h<-.48||h>.79)return
  return {h,l:Math.log(r+.35*g)-shift,n}
}

// Bound the number of votes per sticker. Preserve the extremes of each
// trajectory. Holding a face still longer must not give it more weight.
function spread(a,n){
  if(a.length<=n)return a
  a.sort((x,y)=>x.l-y.l||x.h-y.h)
  return Array.from({length:n},(_,i)=>a[Math.round((a.length-1)*i/(n-1))])
}
export function reviewedLights(shots,relative){
  if(shots.length!==6||!shots.every(s=>s.confirmed&&s.cells?.length===9))return
  const bank=[[],[]],counts=[0,0]
  for(const shot of shots){
    const rows=shot.lightingRows||[]
    const offsets=rows.map(row=>relative?exposure(row.cells,relative.levels):0)
    const mean=relative?exposure(shot.cells,relative.levels):0
    for(let i=0;i<9;i++){
      const k='RL'.indexOf(shot.colors[i])
      if(k<0)continue
      const c=shot.cells[i],group=[]
      for(const [j,row] of rows.entries()){
        const v=sample(row.cells[i],row.normal||front,offsets[j])
        if(v)group.push(v)
      }
      if(!group.length)for(const r of c.samples?.length?c.samples:[c]){
        const v=sample(r,r.n||front,mean)
        if(v)group.push(v)
      }
      if(group.length){bank[k].push(...spread(group,8));counts[k]++}
    }
  }
  if(Math.min(...counts)<3)return
  return bank
}

// Only the other four colours may establish an absolute orientation. A
// single non-warm centre cannot decide which of red and orange is showing.
function aligned(frame,prior){
  const at=[]
  for(const c of frame.points){
    if(c.i%9!==4||c.w<.35||c.d>.15||c.p[1]+c.p[4]>.12)continue
    const k=c.p.indexOf(Math.max(...c.p))
    if(k>=0&&c.p[k]>.86)at.push([c.i,k*9+4])
  }
  const valid=v=>at.every(([i,k])=>v[i]===k)
  if(at.length>=2){
    const match=frames.find(f=>valid(f.ids))
    if(match)return {ids:match.ids,r:mul(frame.r,match.rows),t:frame.t,anchor:frame.t}
    return
  }
  if(!prior||frame.t<=prior.t||frame.t-prior.t>.21||frame.t-prior.anchor>.65)return
  const v=closest(mul(transpose(frame.r),prior.r)),r=mul(frame.r,v.rows)
  if(corr(r,prior.r)>2.72&&valid(v.indices))return {ids:v.indices,r,t:frame.t,anchor:prior.anchor}
}
function stats(rows,key){
  const values=rows.map(q=>q[key]),m=median(values)
  return [m,median(values.map(v=>Math.abs(v-m)))]
}
function axis(groups,key,minimum){
  const [[a,da],[b,db]]=groups.map(g=>stats(g,key))
  const gap=b-a,w=Math.max(da,db)
  if(gap<Math.max(minimum,3.3*w))return
  return {a,b,gap,center:(a+b)/2,noise:w}
}
function distribution(bank,live,n){
  const base=bank||[[],[]]
  const groups=base.map((q,k)=>q.concat(live[k]))
  if(groups.some(a=>a.length<5))return
  // Use matched views only if both colours occur in this direction.
  const around=groups.map(a=>a.filter(v=>same(n,v.n)>.90))
  const local=around.every(a=>a.length>=5)
  const use=local?around:groups
  const h=axis(use,'h',.105),l=axis(use,'l',.175)
  if(!h&&!l)return
  if(!h&&stats(use[1],'h')[0]<stats(use[0],'h')[0]-.05)return
  return {h,l,local}
}
const signed=(v,a)=>cap((v-a.center)/a.gap,-.85,.85)
function assess(out,raw,q,m){
  const p=out.p,mass=p[1]+p[4]
  if(mass<.82||Math.max(p[1],p[4])<=.425)return
  const {h,l}=m
  if(h&&(q.h<h.a-.19||q.h>h.b+.23))return
  if(l&&!h&&(q.l<l.a-.11||q.l>l.b+.11))return
  const u=h?signed(q.h,h):0,v=l?signed(q.l,l):0
  // A bright face alone is not evidence against clearly separated hues.
  if(h&&l&&u*v<0&&Math.abs(u)>.25&&Math.abs(v)>.32)return
  const z=h?u+(l ? .30*v : 0):v
  const side=z>0?4:1,other=5-side
  if(p[side]>=p[other])return
  const corroborated=raw.p[side]>.77
  if(Math.abs(z)<(corroborated ? .16 : p[other]>.9*mass ? .32 : .22))return
  if(!h&&Math.abs(v)<.27)return
  const a=p.slice()
  const strength=cap(.57+.48*Math.abs(z),.62,.94)
  a[side]=mass*strength;a[other]=mass-a[side]
  return {...out,p:a}
}

export class MultiLight{
  constructor(){this.clear()}
  clear(){
    this.recent=[[],[]];this.at=[-Infinity,-Infinity]
    this.cache=new Map();this.refresh=-Infinity
    this.last=-Infinity;this.view=null;this.bank=null
  }
  apply(frame,palette,points){
    const {r,t}=frame
    if(!r||!Number.isFinite(t))return points
    const bank=palette?.lighting
    if(this.bank!==bank||t<=this.last||t-this.last>1.2)this.clear()
    this.last=t;this.bank=bank
    const view=this.view=aligned(frame,this.view)
    const normals=[],sides=[[],[],[],[],[],[]],updates=[]
    const ready=!!bank||this.recent.every(a=>a.length>=5)
    const levels=palette?.relative?.levels
    if(levels)for(const c of frame.points)sides[Math.floor(c.i/9)].push(c)
    if(t-this.refresh>.45){
      this.cache.clear();this.refresh=t
      for(const group of this.recent)while(group.length&&t-group[0].t>45)group.shift()
    }
    let result=points
    const shifts=[]
    for(let j=0;j<frame.points.length;j++){
      const c=frame.points[j],middle=c.i%9===4
      if(!ready&&!(view&&middle))continue
      if(c.p[1]+c.p[4]<.70)continue
      const f=Math.floor(c.i/9),n=normals[f]??=normal(r,f)
      if(n[2]<.43)continue
      const shift=shifts[f]??=(levels?exposure(sides[f],levels):0)
      const q=sample(c,n,shift)
      if(!q)continue
      if(view&&middle&&c.w>=.43&&c.d<=.14&&n[2]>.52){
        const index=view.ids[c.i],k=index===13?0:index===40?1:-1
        if(k>=0&&t-this.at[k]>=.12)updates.push([k,q])
      }
      if(!ready||c.w<.32)continue
      const key=Math.round(n[0]*3)*100+Math.round(n[1]*3)*10+Math.round(n[2]*3)
      if(!this.cache.has(key))this.cache.set(key,distribution(bank,this.recent,n))
      const d=this.cache.get(key)
      if(!d)continue
      const vote=assess(points[j],c,q,d)
      if(vote){
        if(result===points)result=points.slice()
        result[j]=vote
      }
    }
    // These are uncorrected samples, labelled from adjacent centres only.
    // Commit after this frame so the target can never serve as its own proof.
    for(const [k,q] of updates){
      this.at[k]=t
      const list=this.recent[k]
      list.push({...q,t})
      if(list.length>64)list.shift()
    }
    return result
  }
}
