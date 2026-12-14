import * as current from '../src/capture/recording.js'
import * as original from './fixtures/recording-before.js'
import {VideoSampleSource} from 'mediabunny'
import {videoHealth} from '../src/capture/video-health.js'
const sleep=t=>new Promise(r=>setTimeout(r,t))
const c=document.createElement('canvas')
c.width=c.videoWidth=1920;c.height=c.videoHeight=1080
const ctx=c.getContext('2d',{alpha:false})
function frame(n){
  ctx.fillStyle='hsl('+n*35+' 65% 55%)';ctx.fillRect(0,0,c.width,c.height)
  ctx.fillStyle='#fff';ctx.font='54px Arial';ctx.fillText(String(n),50,200)
  return c
}
window.checkPressure=async()=>{
 const out=[]
 for(const api of [original,current]){
  const fmt=await api.recordingFormat(c,30)
  for(const [label,held] of [['short',15],['overflow',36],['next',0]]){
    if(api===original&&label!=='short')continue
    const add=VideoSampleSource.prototype.add
    let release
    const latch=new Promise(r=>{release=r})
    const errors=[]
    try{
      const take=api.startRecording(null,fmt,30,e=>errors.push(e.message))
      let stamp=0
      const send=async n=>{
        const start=performance.now()
        for(let j=0;j<n;j++){
          take.push(frame(stamp),stamp++/30)
          await sleep(Math.max(1,start+(j+1)*1000/30-performance.now()))
        }
      }
      await send(10)
      VideoSampleSource.prototype.add=async function(...args){await latch;return add.apply(this,args)}
      await send(held)
      release()
      await send(25)
      const blob=await take.finish(false)
      if(errors.length)throw Error(errors.join(' / '))
      const h=await videoHealth(blob,stamp/30,take.stats)
      out.push({label,revision:api===current?'fixed':'baseline',input:stamp,mime:blob.type,frames:h.frames,issue:h.issue,stats:h.capture})
    }finally{release();VideoSampleSource.prototype.add=add}
  }
 }
 return out
}
