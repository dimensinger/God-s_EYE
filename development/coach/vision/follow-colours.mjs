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
    let points=this.tint.apply(frame,palette,rectify(frame,palette))
    if(this.light)points=this.light.apply(frame,palette,points)
    if(this.memory)points=this.memory.apply(frame,points)
    return points
  }
}
