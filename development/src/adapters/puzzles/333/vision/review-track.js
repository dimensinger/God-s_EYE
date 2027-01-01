// 离线复查只保留原片中每帧的少量候选框。沿完整轨迹第二次解码，直接从原始像素取景。
import {canvas,trajectory} from './track.js'

function findAnchor(rows){
  const n=rows.length,k=Math.min(54,n),sample=[]
  for(let i=0;i<k;i++)sample.push(rows[Math.floor(n*(.07+.86*i/k))])
  let high=.094,anchor
  for(const [x,y,w,c] of sample.flat()){
    if(c<.02*2.6)continue
    let sum=0
    for(const row of sample){
      let best=0
      for(const [u,v,size,score] of row){
        const d=((u-x)**2+(v-y)**2)/(size*w)
        const match=Math.exp(-.44*d-1.51*Math.log(w/size)**2)
        best=Math.max(best,match*Math.min(1.3,(Math.max(0,score)*4.8/2.6)**.73))
      }
      sum+=best
    }
    const rate=sum/k
    if(rate>high){anchor={x,y,w,rate};high=rate}
  }
  return anchor
}

export function globalPath(rows,hz){
  const anchor=findAnchor(rows)
  if(!anchor)return trajectory(rows,hz)
  const {x,y,w,rate}=anchor
  const filtered=rows.map(row=>row.flatMap(([u,v,s,score,m,a])=>{
    const loss=.28*((u-x)**2+(v-y)**2)/(s*w)+1.85*Math.log(s/w)**2
    if(loss>=(rate>.19?2.35:3.5))return []
    const weight=score*(.4+Math.exp(-.86*loss))+.095*2.6*Math.exp(-loss)
    return [[u,v,Math.max(.62*w,Math.min(s,1.62*w)),weight,m,a]]
  }))
  const path=trajectory(filtered,hz)
  if(!path)return trajectory(rows,hz)
  for(const b of path)b[2]=Math.max(1.2*w,Math.min(2.42*w,.81*b[2]+.19*1.75*w))
  return path
}
// 低帧率采集在相邻帧间位移更大。抑制部分暖色干扰只作用于选框，推理仍使用原图。
export function reviewScale(hz){
  return hz>44?{width:704,pad:1}:{width:512,pad:1.05}
}

export function reviewBgr(raw,attenuate,buffer){
  const length=3*raw.length/4
  const bgr=buffer?.length===length?buffer:new Uint8Array(length)
  for(let j=0,i=0;j<raw.length;j+=4){
    const r=raw[j],g=raw[j+1],b=raw[j+2]
    if(attenuate&&r>g&&g>b&&g*10>r*5&&b*10>r*3){
      bgr[i++]=g;bgr[i++]=g;bgr[i++]=g
    }else{
      bgr[i++]=b;bgr[i++]=g;bgr[i++]=r
    }
  }
  return bgr
}

export class ReviewTracker{
  constructor(engine,hz){
    this.engine=engine;this.hz=hz
    this.old=[];this.rows=[];this.times=[];this.frames=[];this.lag=0
    this.ctx=canvas(192,192)
    this.scale=reviewScale(hz)
    this.delay=Math.max(1,Math.round(hz*.072))
    this.i=0
  }
  checkSize(image){
    const w=image.displayWidth,h=image.displayHeight
    if(!w||!h||w*h>50_000_000)throw Error('视频尺寸不支持')
    if(this.w&&(this.w!==w||this.h!==h))throw Error('原片分辨率发生变化')
    this.w=w;this.h=h
  }
  inspect(image,stamp){
    if(this.times.length>=7200)throw Error('一次最多分析 7200 帧，请截取单把录像')
    this.checkSize(image)
    if(!this.small){
      const ratio=Math.min(1,this.scale.width/Math.max(this.w,this.h))
      this.tw=Math.max(4,Math.round(this.w*ratio/4)*4)
      this.th=Math.max(4,Math.round(this.h*ratio/4)*4)
      this.small=canvas(this.tw,this.th)
    }
    const {small,tw,th}=this
    image.draw(small,0,0,tw,th)
    const bgr=reviewBgr(small.getImageData(0,0,tw,th).data,this.hz<=44,this.reuse)
    this.rows.push(this.engine.locations(bgr,this.old[0],tw,th,true))
    this.old.push(bgr)
    this.reuse=this.old.length>this.delay?this.old.shift():null
    this.times.push(stamp)
  }
  seal(){
    this.boxes=globalPath(this.rows,this.hz)
    this.old=[];this.rows=[];this.small=null;this.reuse=null
    return !!this.boxes
  }
  add(image,stamp){
    this.checkSize(image)
    const b=this.boxes[this.i]
    if(!b||Math.abs(this.times[this.i]-stamp)>.001)throw Error('原片复查时间戳不一致')
    this.i++
    const x=(b[0]+.5)*this.w/this.tw,y=(b[1]+.5)*this.h/this.th,s=b[2]*this.w/this.tw*this.scale.pad
    const {ctx}=this
    ctx.fillStyle='#26292c';ctx.fillRect(0,0,192,192)
    ctx.imageSmoothingQuality='low'
    image.draw(ctx,x-s/2,y-s/2,s,s,0,0,192,192)
    this.frames.push({rgba:ctx.getImageData(0,0,192,192).data,stamp,
      roi:{x:x/this.w,y:y/this.h,w:s/this.w,h:s/this.h}})
  }
  take(count){return this.frames.splice(0,count)}
}
