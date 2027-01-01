// 普通复盘未通过且格心观测不足时，寻找颜色正在变化的魔方。
// 运动图只负责提出候选，模型始终读取原片中的 RGB。
import {canvas} from './track.js'
import {ReviewTracker,globalPath} from './review-track.js'
import {geometryPath} from './geometry-track.js'

export function colourActivity(raw,prev,out){
  if(!out||out.length!==raw.length/4*3)out=new Uint8Array(raw.length/4*3)
  out.fill(0)
  if(!prev||prev.length!==raw.length)return out
  for(let i=0,j=0;i<raw.length;i+=4,j+=3){
    const r=raw[i],g=raw[i+1],b=raw[i+2]
    const hi=Math.max(r,g,b),lo=Math.min(r,g,b),chroma=hi-lo
    if(hi<55||chroma<35||chroma<.3*hi)continue
    const dr=r-prev[i],dg=g-prev[i+1],db=b-prev[i+2]
    const change=Math.max(dr,dg,db)-Math.min(dr,dg,db)
    if(change<24)continue
    const warm=r>g&&g>b&&g>.48*r&&b>.2*r
    if(warm&&chroma<.62*hi)continue
    const k=Math.min(1,(change-20)/55),boost=k*hi/chroma
    out[j]=(b-lo)*boost;out[j+1]=(g-lo)*boost;out[j+2]=(r-lo)*boost
  }
  return out
}

export class ActiveTracker extends ReviewTracker{
  constructor(engine,hz){
    super(engine,hz)
    this.scale={width:720,pad:1.08}
    this.active=true
  }
  inspect(image,stamp){
    if(this.times.length>=7200)throw Error('一次最多分析 7200 帧')
    this.checkSize(image)
    if(!this.small){
      const scale=Math.min(1,this.scale.width/Math.max(this.w,this.h))
      this.tw=Math.max(4,4*Math.round(this.w*scale/4))
      this.th=Math.max(4,4*Math.round(this.h*scale/4))
      this.small=canvas(this.tw,this.th)
    }
    const {small,tw,th}=this
    image.draw(small,0,0,tw,th)
    const rgba=small.getImageData(0,0,tw,th).data
    this.activity=colourActivity(rgba,this.old[0],this.activity)
    this.rows.push(this.old.length?this.engine.locations(this.activity,null,tw,th,true):[])
    this.times.push(stamp)
    this.old.push(rgba)
    if(this.old.length>this.delay)this.old.shift()
  }
  seal(){
    const seen=this.rows.filter(v=>v.length).length
    this.boxes=seen>=Math.max(4,.2*this.rows.length)?globalPath(this.rows,this.hz):null
    this.old=[];this.rows=[];this.small=null;this.activity=null
    return !!this.boxes
  }
  // 在均匀分布的时刻取三个不同大小的原图小窗。不保留全分辨率视频。
  samples(index,image,stamp){
    this.checkSize(image)
    if(!this.boxes?.[index]||Math.abs(this.times[index]-stamp)>.001)throw Error('取景抽查时间轴不一致')
    const prev=this.i,pad=this.scale.pad,out=[]
    try{
      for(const scale of pads){
        this.i=index;this.scale.pad=scale;this.add(image,stamp)
        out.push(this.frames.pop())
      }
      return out
    }finally{this.i=prev;this.scale.pad=pad}
  }
}
const pads=[1.08,1.44,1.92]
export function probeFrames(n){
  const count=Math.min(8,n)
  return new Set(Array.from({length:count},(_,i)=>Math.floor((i+.5)*n/count)))
}
export function choosePadding(engine,rows){
  if(!rows.length||rows.length%pads.length)throw Error('缺少取景抽查结果')
  const scores=pads.map(()=>0)
  rows.forEach((row,i)=>{
    const m=row.matrix
    let points=0,centers=0,mass=0
    for(let j=0;j<m.length;j+=22)if(m[j]>.38){
      points+=m[j];centers+=+(m[j+21]>.55)
    }
    // 用真实检测可以投回格网的证据挑选尺度，不读打乱和动作。
    const grid=engine.grid(row)
    if(grid)for(let j=0;j<grid.length;j+=6)
      mass+=Math.max(...grid.subarray(j,j+6))
    scores[i%pads.length]+=Math.min(20,mass)+Math.min(3,centers)+.25*Math.min(20,points)
  })
  const best=Math.max(...scores)
  return {pad:pads[scores.indexOf(best)],scores,frames:rows.length/pads.length,viable:best>=rows.length/pads.length}
}
export function needsActive(passes){
  if(passes.some(q=>q.ok||q.stopCheck?.status==='unsolved'))return false
  // 正常搜索所用的观测强度与缺帧指标。已可靠看见魔方时无需为取景重复解码。
  return !passes.some(p=>p.summary?.[1]>=10&&p.summary?.[2]<.15)
}
export function activeRefine(tracker,rows){
  const path=geometryPath(tracker.boxes,rows,tracker.hz,tracker.scale.pad)
  if(!path)return null
  // 若格心已经基本居中，避免重复同一遍推理。
  const changed=path.filter(([x,y,w],i)=>{
    const [cx,cy,s]=tracker.boxes[i]
    return Math.hypot(x-cx,y-cy)>.08*s||Math.abs(Math.log(w/s))>.1
  }).length
  return changed>.25*path.length?path:null
}
