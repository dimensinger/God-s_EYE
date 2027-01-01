import {ReviewTracker} from './review-track.js'
import {canvas,crop} from './track.js'

// 色板与校验时的相机和格心模型绑定。同一录像换网络复查时使用新网络的原始颜色。
export function recheckOptions(opts,model){
  const options={...opts,model}
  if(model!==opts.model)delete options.environment
  return options
}

// 取景清楚但复盘失败。复用已有采样时刻和方框，不再次定位或缓存整段画面。
export function strongestPass(items){
  const score=x=>(x.summary?.[1]||0)*(1-(x.summary?.[2]??1))
  return items.reduce((a,b)=>score(a)>=score(b)?a:b)
}

export class RecheckTracker extends ReviewTracker{
  constructor(engine,hz,{rois,times}){
    super(engine,hz)
    this.boxes=rois;this.times=times;this.recheck=true
  }
  add(image,stamp){
    this.checkSize(image)
    const roi=this.boxes[this.i]
    if(!roi||Math.abs(stamp-this.times[this.i])>.001)throw Error('复核时间轴不一致')
    this.i++
    const {x,y,w}=roi
    let rgba
    if(roi.size!=null){
      // 首遍从最长边 1024 的画布取图，同样保留原片比例。
      const ratio=Math.min(1,1024/Math.max(this.w,this.h))
      const W=Math.round(this.w*ratio),H=Math.round(this.h*ratio)
      const c=this.source??=canvas(W,H)
      image.draw(c,0,0,W,H)
      const side=Math.min(W,H)*Math.max(.04,Math.min(1.6,roi.size))
      rgba=crop(c.canvas,x*W,y*H,side,this.ctx)
    }else{
      // 全片跟踪和格心校准直接从原图取样。
      const s=w*this.w,ctx=this.ctx
      ctx.fillStyle='#26292c';ctx.fillRect(0,0,192,192)
      ctx.imageSmoothingQuality='low'
      image.draw(ctx,x*this.w-s/2,y*this.h-s/2,s,s,0,0,192,192)
      rgba=ctx.getImageData(0,0,192,192).data
    }
    this.frames.push({rgba,stamp,roi})
  }
}
