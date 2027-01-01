import {rectify} from './evidence.mjs'
import {LiveTint} from './live-tint.mjs'
import {MultiLight} from './multi-light.mjs'
import {StickerMemory} from './sticker-memory.mjs'

// The entire interface is an image observation and an optional reviewed
// palette. The move tracker is downstream, not an input to either correction.
export class FollowColours{
  constructor({multiLight=true,stickerMemory=true}={}){
    this.tint=new LiveTint()
    if(multiLight)this.light=new MultiLight()
    if(stickerMemory)this.memory=new StickerMemory()
  }
  clear(){
    this.tint.clear()
    this.light?.clear()
    this.memory?.clear()
  }
  read(frame,palette){
    if(!frame.points?.length)return []
    // Both correctors must see the same independent observation. Otherwise
    // one can treat the other's correction as a high-confidence camera vote.
    const points=this.tint.apply(frame,palette,rectify(frame,palette))
    // Preserve the six-face review's brightness-only protection. An old
    // colour vote or a new split in hue is not independent evidence here.
    if(palette?.relative?.light&&palette.relative.hue===false){
      if(this.light&&this.light.last!==-Infinity)this.light.clear()
      if(this.memory&&this.memory.last!==-Infinity)this.memory.clear()
      return points
    }
    const byLight=this.light?.apply(frame,palette,points)??points
    const bySticker=this.memory?.apply(frame,points)??points
    if(byLight===points)return bySticker
    if(bySticker===points)return byLight
    // Both may only exchange R/O. If both propose a change, keep a single
    // calibrated distribution instead of multiplying correlated evidence.
    return byLight.map((value,j)=>value===points[j]?bySticker[j]:value)
  }
}
