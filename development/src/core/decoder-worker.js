import {zh} from './stored-text.js'
import {Input,BlobSource,VideoSampleSink,ALL_FORMATS} from 'mediabunny'
import decoders from '../generated/decoders.js'
import {Assets} from './assets.js'
import {Compute} from './compute.js'

// 一把一个 Worker，任务结束或取消时销毁。帧按 PTS 提供，回调返回后立即释放。
async function decode({file,puzzleId,initial,assets,preference}){
  const driver=decoders.find(d=>d.meta.puzzle===puzzleId)
  if(!driver)throw Error(zh('decoder.none'))
  const bank=new Assets(assets)
  const bytes=name=>bank.bytes('decoders/'+driver.meta.id+'/'+name)
  const input=new Input({source:new BlobSource(file),formats:ALL_FORMATS})
  const compute=new Compute(bank)
  let computing,visiting=false,seen=0,lastProgress=-Infinity
  try{
    const track=await input.getPrimaryVideoTrack()
    if(!track||!await track.canDecode())throw Error(zh('decoder.codec'))
    const first=await track.getFirstTimestamp()
    const seconds=(await track.computeDuration())-first
    if(!Number.isFinite(seconds)||seconds<=0||seconds>600)throw Error(zh('video.tooLong'))
    async function visit(take,{stride=1}={}){
      if(!Number.isInteger(stride)||stride<1||stride>600||visiting)throw Error(zh('decoder.stride'))
      visiting=true
      const sink=new VideoSampleSink(track)
      let count=0,index=0,last=-1
      try{
        for await(const sample of sink.samples()){
          try{
            const sec=Math.max(0,sample.timestamp-first)
            if(index++%stride||!Number.isFinite(sec)||sec<=last)continue
            if(++count>72000)throw Error(zh('decoder.tooMany'))
            last=sec
            await take({sec,index:index-1,width:sample.displayWidth,height:sample.displayHeight,
              draw:(ctx,...args)=>sample.draw(ctx,...args)})
            seen++
            const now=performance.now()
            if(now-lastProgress>150){
              postMessage({type:'progress',label:driver.meta.label,done:count,sec,duration:seconds})
              lastProgress=now
            }
          }finally{sample.close()}
        }
      }finally{visiting=false}
      return count
    }
    const services={puzzleId,initial,seconds,visit,bytes,
      compute:probe=>computing??=compute.start(preference,probe)}
    const answer=await driver.impl.decode(Object.freeze(services))
    if(!seen||visiting)throw Error(zh('decoder.unread'))
    if(!Array.isArray(answer?.events)||answer.events.length>4096)throw Error(zh('decoder.noMoves'))
    return {driver:driver.meta.id,seconds,events:answer.events.map(({move,sec})=>({move,sec}))}
  }finally{
    input.dispose()
    await compute.release()
  }
}

self.onmessage=async({data})=>{
  try{postMessage({type:'done',value:await decode(data)})}
  catch(e){postMessage({type:'error',message:e?.message||zh('decoder.failed')})}
}
