// 在短时间窗口内选择连续候选。只保留少量未裁剪画面，避免整段 1080p 驻留内存。
const clamp=(n,a,b)=>Math.min(b,Math.max(n,a))
const argmax=v=>v.indexOf(Math.max(...v))
// 保留完整的最优轨迹和双轮离群判断。滚动取景只读取其中一小段，宽度滤波也只需它前后的邻域。
// Tracker 独占候选数组，生成后不改动。相邻两帧的边代价可以复用，累计分数仍从窗口起点重新算。
function linkCosts(prev,choices,dt,cache){
  const old=cache?.get(choices)
  if(old?.prev===prev&&old.dt===dt)return old.cost
  const cost=new Float64Array(prev.length*choices.length),scale=Math.max(.8,Math.sqrt(dt))
  let i=0
  for(const box of choices)for(const b of prev){
    const dist=Math.hypot(box[0]-b[0],box[1]-b[1])*2/(box[2]+b[2])
    const zoom=Math.abs(Math.log(box[2]/b[2]))
    cost[i++]=Math.min(3.8,(Math.max(0,dist-.12*dt)*3+Math.max(0,zoom-.14*dt)*1.6)/scale)
  }
  cache?.set(choices,{prev,dt,cost})
  return cost
}

export function trajectory(sequence,hz,range) {
  const valid=[]
  let previous
  for (let i=0;i<sequence.length;i++) {
    const choices=sequence[i]
    if (!choices.length) continue
    const score=[],links=[]
    const costs=previous&&linkCosts(previous.choices,choices,(i-previous.i)*30/hz,range?.cache)
    let offset=0
    for (const box of choices) {
      let value=Math.min(1.55, box[3]*1.65)+.2*box[4]
      if (previous) {
        let k=0,best=previous.score[0]-costs[offset++]
        for(let a=1;a<previous.score.length;a++){
          const v=previous.score[a]-costs[offset++]
          if(v>best){best=v;k=a}
        }
        links.push(k)
        value+=best
      }
      score.push(value)
    }
    previous={choices,score,links,i}
    valid.push(previous)
  }
  if (!previous)return null
  const n=sequence.length
  const data=new Array(n)
  let k=argmax(previous.score)
  for(let i=valid.length-1;i>=0;i--){
    const row=valid[i]
    data[row.i]=row.choices[k]
    k=row.links[k]
  }
  function interpolate() {
    let left=data.findIndex(Boolean)
    if(left<0)return
    for(let i=0;i<left;i++)data[i]=data[left]
    for(let j=left+1;j<n;j++)if(data[j]){
      const a=data[left], b=data[j]
      for(let i=left+1;i<j;i++)data[i]=a.map((v,c)=>v+(b[c]-v)*(i-left)/(j-left))
      left=j
    }
    for(let i=left+1;i<n;i++)data[i]=data[left]
  }
  interpolate()
  const radius=Math.max(2,Math.round(.095*hz))
  const wide=Math.round(.22*hz),scratch=new Float64Array(2*Math.max(radius,wide)+1)
  // 短邻域直接插入排序，保留原来的上中位数和 70% 分位索引。
  function order(i,r,c,p){
    let m=0
    const end=Math.min(n,i+r+1)
    for(let j=Math.max(0,i-r);j<end;j++){
      const x=data[j][c]
      let k=m++
      while(k>0&&scratch[k-1]>x){scratch[k]=scratch[k-1];k--}
      scratch[k]=x
    }
    return scratch[Math.floor(m*p)]
  }
  for(let pass=0;pass<2;pass++) {
    const outliers=[]
    for(let i=0;i<n;i++){
      const x=order(i,radius,0,.5),y=order(i,radius,1,.5),w=order(i,radius,2,.5)
      const b=data[i]
      if(Math.hypot(x-b[0],y-b[1])>=.65*w || Math.abs(Math.log(b[2]/w))>=.72)
        outliers.push(i)
    }
    if(!outliers.length||outliers.length===n)break
    for(const i of outliers)data[i]=null
    interpolate()
  }
  const begin=range?.start??0,end=range?Math.min(n,begin+range.count):n
  const sigmaW=Math.max(.45,hz*.085),margin=Math.round(3*sigmaW)
  const widths=new Float64Array(n)
  for(let i=Math.max(0,begin-margin);i<Math.min(n,end+margin);i++)widths[i]=order(i,wide,2,.70)
  function filter(i,sigma,fn) {
    let sum=0, weight=0
    const r=Math.round(3*sigma)
    for(let j=-r;j<=r;j++){
      const w=Math.exp(-.5*(j/sigma)**2)
      sum+=w*fn(clamp(i+j,0,n-1));weight+=w
    }
    return sum/weight
  }
  const result=new Array(n)
  for(let i=begin;i<end;i++)result[i]=[
    filter(i,Math.max(.6,hz*.023),j=>data[j][0]),
    filter(i,Math.max(.6,hz*.023),j=>data[j][1]),
    1.75*filter(i,sigmaW,j=>widths[j])
  ]
  return result
}
export function canvas(w,h) {
  return new OffscreenCanvas(w,h).getContext('2d',{alpha:false,willReadFrequently:true})
}
export function crop(source,x,y,side,ctx){
  ctx.fillStyle='#26292c';ctx.fillRect(0,0,192,192)
  ctx.imageSmoothingQuality='low'
  ctx.drawImage(source,x-side/2,y-side/2,side,side,0,0,192,192)
  return ctx.getImageData(0,0,192,192).data
}

export class Tracker {
  constructor(engine,hz,options) {
    this.engine=engine;this.hz=hz;this.options=options
    this.focus=options.locator==='focus'
    this.prev=[];this.frames=[];this.candidates=[];this.pool=[]
    this.edges=new WeakMap()
    this.cropper=canvas(192,192)
    this.lag=options.roi?0:Math.max(3,Math.round(hz*.24))
    this.history=Math.round(1.4*hz)
  }
  add(image,stamp) {
    const w=image.displayWidth||image.width,h=image.displayHeight||image.height
    if(!w||!h||w*h>50_000_000)throw Error('视频尺寸不支持')
    if(!this.tmp) {
      const ratio=Math.min(1,1024/Math.max(w,h))
      this.width=Math.round(w*ratio);this.height=Math.round(h*ratio)
      const k=this.focus?Math.min(704/Math.max(w,h),1):Math.min(1,560/Math.max(w,h),340/Math.min(w,h))
      this.tmp=canvas(Math.max(4,Math.round(w*k/4)*4),Math.max(4,Math.round(h*k/4)*4))
    }
    const ctx=this.pool.pop() || canvas(this.width,this.height)
    if (typeof image.draw==='function')image.draw(ctx,0,0,this.width,this.height)
    else ctx.drawImage(image,0,0,this.width,this.height)
    this.frames.push({ctx,stamp})
    if(this.options.roi)return
    const {width:tw,height:th}=this.tmp.canvas
    this.tmp.drawImage(ctx.canvas,0,0,tw,th)
    const raw=this.tmp.getImageData(0,0,tw,th).data
    const delay=this.focus?Math.max(1,Math.round(this.hz*.072)):1
    // 保存当前帧时上一张仍在做差分。仅复用已完全离开延迟队列的缓冲。
    const bgr=this.reuse??new Uint8Array(tw*th*3)
    for(let j=0,k=0;j<raw.length;j+=4){bgr[k++]=raw[j+2];bgr[k++]=raw[j+1];bgr[k++]=raw[j]}
    const boxes=this.engine.locations(bgr,this.prev[0],tw,th,this.focus)
    this.prev.push(bgr);this.reuse=this.prev.length>delay?this.prev.shift():null
    this.candidates.push(boxes)
  }
  take(count) {
    const start=this.candidates.length-this.frames.length
    const path=this.options.roi?null:trajectory(this.candidates,this.hz,{start,count,cache:this.edges})
    const output=[]
    const {width:w,height:h}=this.tmp.canvas
    const fixed=this.options.roi
    for(let i=0;i<count;i++){
      const {ctx,stamp}=this.frames.shift()
      const box=path?.[start+i]
      const cx=fixed?.x??(box?(box[0]+.5)/w:.5),cy=fixed?.y??(box?(box[1]+.5)/h:.5)
      const size=fixed?.size??(box?box[2]/Math.min(w,h):.8)
      const side=clamp(size,.04,1.6)*Math.min(this.width,this.height)
      const rgba=crop(ctx.canvas,cx*this.width,cy*this.height,side,this.cropper)
      this.pool.push(ctx)
      output.push({rgba,stamp,roi:{x:cx,y:cy,size,w:side/this.width,h:side/this.height}})
    }
    if(this.candidates.length>this.history)this.candidates.splice(0,this.candidates.length-this.history)
    return output
  }
}
