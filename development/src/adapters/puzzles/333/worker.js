import {calibrateYellowWhite} from './vision/yellow-white.js'
import {encodePoints,passLog} from './vision/diagnostics.js'
import {stopVerdict} from './vision/stop-rule.js'
import {geometryPath} from './vision/geometry-track.js'
import {warmStats,rebalance} from './vision/chroma.js'
import {ReviewTracker} from './vision/review-track.js'
import {mergeViews,relativeWarm,sparseView} from './vision/recovery.js'
import {trackHealth} from '../../../capture/video-health.js'
import { Input, BlobSource, VideoSampleSink, ALL_FORMATS } from 'mediabunny'
import {Network} from './network.js'
import {Assets} from '../../../core/assets.js'
import { Engine } from './vision/engine.js'
import {packPose} from './vision/view-evidence.js'
import { Tracker } from './vision/track.js'

import {checkStop} from './vision/stop.js'
const engine=new Engine()
let network, current, previewTracker, previewKey
const tick=()=>performance.now()
const emit=(type,body={})=>postMessage({type,...body})

function markers(observation) {
  const {matrix:m}=observation, points=[]
  for(let i=0;i<m.length;i+=22){
    if (m[i]<.4)continue
    let c=0
    for(let j=1;j<6;j++)if(m[i+3+j]>m[i+3+c])c=j
    points.push([(m[i+1]+.5)/192,(m[i+2]+.5)/192,c,m[i]])
  }
  return points
}
async function infer(batch,model){
  const out=await network.run(model,batch.map(item=>item.rgba))
  const step=29*2304
  return batch.map(({rgba},i)=>engine.unpack(out.subarray(i*step,(i+1)*step),rgba))
}
class Clip {
  constructor(opts,hz,live,review=null){
    this.opts=opts;this.hz=hz;this.live=live
    this.review=review?.refined?'geometry':review?'review':null
    this.tracker=review||new Tracker(engine,hz,opts)
    this.times=[];this.rows=[];this.rois=[]
    this.started=tick();this.batch=network.batch(live)
    this.inference=0;this.tracking=0;this.lastUpdate=0;this.lastStamp=-1
  }
  async append(image,t){
    if(t<=this.lastStamp||!Number.isFinite(t))return
    this.lastStamp=t
    if(this.times.length+this.tracker.frames.length>=7200)throw Error('一次最多分析 7200 帧，请截取单把录像')
    const begin=tick()
    this.tracker.add(image,t)
    this.tracking+=tick()-begin
    if(this.tracker.frames.length>=this.batch+this.tracker.lag)await this.drain(this.batch)
  }
  async drain(count){
    const start=tick(),batch=this.tracker.take(count)
    const t=tick();this.tracking+=t-start
    const result=await infer(batch,this.opts.model)
    this.inference+=tick()-t
    this.rois.push(...batch.map(r=>r.roi))
    this.times.push(...batch.map(r=>r.stamp));this.rows.push(...result)
    const age=tick()-this.started
    if(age-this.lastUpdate>(this.live?85:180)){
      this.lastUpdate=age
      emit('progress',{label:this.review==='geometry'?'按格心校准取景':this.review?'复查原片':'识别画面',done:this.rows.length,sec:this.times.at(-1),duration:this.duration,
        fps:1000*this.rows.length/age,model:this.opts.model,live:this.live})
      if(this.live)emit('points',{points:markers(result.at(-1)),roi:batch.at(-1).roi,
        grid:engine.grid(result.at(-1)),stamp:this.times.at(-1),live:true})
    }
  }
  async finish(initial,deep,mark,poseOnly=false,pointsOnly=false){
    const queue=this.tracker.frames
    while(queue.length)await this.drain(Math.min(this.batch,queue.length))
    this.tracker=null
    const n=this.times.length
    if (n<4 || this.times.at(-1)-this.times[0]<.15)throw Error('视频中没有足够的有效帧')
    const hz=(n-1)/(this.times.at(-1)-this.times[0])
    if(hz<5||hz>125)throw Error('有效画面共 '+n+' 帧，实测 '+hz.toFixed(1)+' FPS，解算需要 5 至 125 FPS。')
    // 每遍取景独立校准，停表检查、搜索和导出使用同一组格心。
    const calibrated=this.recovery?{rows:this.rows,info:{reason:'combined'}}:calibrateYellowWhite(this.rows)
    this.rows=calibrated.rows
    if(poseOnly){
      const obs=engine.solve(this.rows,hz,initial,label=>emit('progress',{label}),false,false,null,true)
      if(!obs.cam)throw Error(obs.reason||'画面不足以估计持方')
      return {...obs,times:this.times,hz}
    }
    const info={...network.describe(),yellowWhite:calibrated.info,model:this.opts.model,locator:this.review||(this.opts.roi?'manual':this.opts.locator),
      frames:n,hz,videoSeconds:this.duration||this.times.at(-1),inference:this.inference,tracking:this.tracking,
      source:this.live?'live':'file',processing:tick()-this.started,
      points:this.rows.reduce((s,r)=>s+r.matrix.length/22,0)/n}
    const files=network.assets.entries
    info.modelHash=files[this.opts.model+'.onnx']?.sha256
    info.engineHash=files['engine.wasm']?.sha256
    if(pointsOnly)return {info}
    const gateStart=tick()
    const blind=!!mark?.blind
    if(blind&&mark.estimated)mark={...mark,at:this.times.at(-1),slack:0}
    const stopCheck=mark?stopVerdict(checkStop(this.times,this.rows,row=>engine.grid(row),mark),mark.manual):null
    info.gateMs=tick()-gateStart
    if(!blind&&stopCheck?.status==='unsolved'){
      info.search=0;info.wall=tick()-this.started;info.memory=engine.w.memory.buffer.byteLength
      return {ok:false,reason:'拍表时未复原',stopCheck,info}
    }
    const before=tick()
    const progress=(label,done,total)=>emit('progress',{label:this.review?'复查 · '+label:label,done,total})
    const cut=blind?this.times.findLastIndex(t=>t<=mark.at+mark.slack/1000+.00001)+1:n
    if(cut<4)throw Error('停表前没有足够的有效帧')
    let result=engine.solve(cut<n?this.rows.slice(0,cut):this.rows,hz,initial,progress,deep,false,
      blind?{mark,gate:stopCheck,times:this.times}:null,false,this.recovery)
    if(this.recovery)info.recovery=this.recovery
    if(!blind&&!result.ok&&this.review==='geometry'&&deep){
      const light=info.light=warmStats(this.rows)
      if(light.retry){
        const start=tick()
        const corrected=rebalance(this.rows)
        const adjusted=engine.solve(corrected,hz,initial,
          (label,done,total)=>progress('红橙校正 · '+label,done,total),deep,true)
        light.ms=tick()-start
        light.ok=adjusted.ok
        light.attempts=adjusted.attempts;light.reason=adjusted.reason
        if(adjusted.ok){
          light.before=result.attempts
          this.corrected=corrected
          result=adjusted
        }
      }
    }
    info.search=tick()-before
    info.wall=tick()-this.started
    info.memory=engine.w.memory.buffer.byteLength
    if(result.events)for(const item of result.events)item.sec=this.times[item.frame]
    if(result.poses){
      result.viewTrace=packPose(result.poses,this.times)
      info.poseMs=result.poseMs
      delete result.poses
    }
    // 时间戳只在搜索完成后用于回放对齐和检查观察时间。
    if(result.support||result.proof)result.times=this.times.slice(0,cut)
    return {...result,stopCheck,info}
  }
}

// 只有最终选中的一遍会持久化格心。诊断失败不能使一把成功的复盘变成失败。
async function attach(answer,clip,origin='recorded'){
  try{answer.perception=await encodePoints(clip,answer.info,origin)}
  catch(e){answer.info.traceIssue=e.message||'无法保存感知结果'}
  return answer
}
async function video(file,opts,initial,deep,mark,poseOnly=false,pointsOnly=false) {
  const input=new Input({source:new BlobSource(file),formats:ALL_FORMATS})
  try{
    const track=await input.getPrimaryVideoTrack()
    if (!track||!(await track.canDecode())) throw Error('浏览器不支持此视频编码，请使用 H.264 MP4 或 WebM')
    const first=await track.getFirstTimestamp()
    const duration=(await track.computeDuration())-first
    if(!Number.isFinite(duration)||duration<=0)throw Error('无法读取影片时长')
    if(duration>600)throw Error('请选择 10 分钟以内的单把视频')
    const health=await trackHealth(track)
    if(!health.usable)throw Error(health.issue)
    const rate=health.hz
    const step=Math.max(1,Math.ceil(rate/61),Math.ceil(duration*rate/7160))
    const hz=rate/step
    // 多遍解码使用相同的采样与 PTS 去重规则。所有阶段都只读本段视频。
    async function visit(take){
      const sink=new VideoSampleSink(track)
      let decoded=0,last=-1
      for await(const sample of sink.samples()){
        try{
          if(decoded++%step!==0)continue
          const stamp=Math.max(0,sample.timestamp-first)
          if(!Number.isFinite(stamp)||stamp<=last)continue
          last=stamp
          await take(sample,stamp)
        }finally{sample.close()}
      }
      return decoded
    }
    const clips=new WeakMap()
    async function decode(clip){
      clip.duration=duration
      const tracker=clip.tracker
      const decoded=await visit((sample,stamp)=>clip.append(sample,stamp))
      if(clip.review&&tracker.i!==tracker.times.length)throw Error('原片复查帧数不一致')
      const out=await clip.finish(initial,deep,mark,poseOnly,pointsOnly)
      if(poseOnly)return out
      if(!clip.review||out.ok||out.stopCheck?.status==='unsolved')clips.set(out,clip)
      out.info.decoded=decoded
      out.info.stride=step
      return out
    }
    const begin=tick()
    const primary=await decode(new Clip(opts,hz,false))
    if(poseOnly)return primary
    if(pointsOnly)return attach(primary,clips.get(primary),'recomputed')
    // 仅在离线深搜失败时重定位。手选框和已经复原的路径不改动。
    if(primary.stopCheck?.status==='unsolved'||primary.ok||!deep||opts.roi||mark?.blind&&primary.events?.length)return attach(primary,clips.get(primary))
    const before=tick()
    const passes=[primary]
    // 仅合并同一原片、相同时间轴的普通三阶取景。盲拧和环境校验各自独立。
    // 试验组需要显式打开，常规网页不承担额外搜索开销。
    const rescue=opts.crossView===true&&!!engine.w.reconcile_clip&&!(mark?.blind||opts.environmentCheck)
    const views=rescue?[clips.get(primary)]:[]
    let recovery
    let issue
    try{
      const tracker=new ReviewTracker(engine,hz)
      const clip=new Clip(opts,hz,false,tracker)
      let notice=-Infinity
      await visit((sample,stamp)=>{
        const start=tick()
        tracker.inspect(sample,stamp)
        const now=tick()
        clip.tracking+=now-start
        if(now-notice>220){
          emit('progress',{label:'复查 · 定位整段轨迹',done:tracker.times.length,
            total:Math.ceil(health.frames/step)})
          notice=now
        }
      })
      if(!tracker.seal())issue='未找到持续的魔方区域'
      else{
        const extra=await decode(clip)
        passes.push(extra)
        if(!extra.ok&&extra.stopCheck?.status!=='unsolved'){
          // 不缓存全片像素。用预测格心校正候选框，再按同一时间轴从原片取样。
          const t=tick()
          const boxes=geometryPath(tracker.boxes,clip.rows,hz,tracker.scale.pad)
          if(rescue)views.push(boxes?sparseView(clip):clip)
          if(boxes)clip.rows=[]
          if(boxes){
            tracker.boxes=boxes;tracker.i=0;tracker.refined=true
            const refined=new Clip(opts,hz,false,tracker)
            refined.tracking=tick()-t
            passes.push(await decode(refined))
            if(rescue)views.push(refined)
          }
          if(rescue&&passes.every(q=>!q.ok&&q.stopCheck?.status!=='unsolved')){
            const started=tick()
            const combined=mergeViews(views)
            if(combined){
              const {rows,stats}=relativeWarm(combined.rows)
              recovery={...combined.stats,palette:stats,joint:!!engine.w.reconcile_clip}
              const attempt=new Clip(opts,hz,false)
              attempt.review='consensus'
              attempt.started=started
              attempt.duration=duration
              attempt.times=combined.times
              attempt.rois=combined.rois
              attempt.rows=rows
              attempt.recovery=recovery
              const result=await attempt.finish(initial,deep,mark)
              recovery.ok=result.ok
              recovery.ms=tick()-started
              result.info.decoded=primary.info.decoded
              result.info.stride=step
              if(result.ok&&result.stopCheck?.status!=='unsolved')clips.set(result,attempt)
              // 补救观察不可覆盖已存在的停表判定。计时包含补救失败的情况。
              if(result.stopCheck?.status!=='unsolved')passes.push(result)
              else recovery.blocked=true
            }
          }
        }
      }
    }catch(e){issue=e?.message||'复查未完成'}
    const answer=passes.find(p=>p.stopCheck?.status==='unsolved')||passes.find(p=>p.ok)||primary
    const all=passes.map(p=>p.info)
    const info={...answer.info}
    info.review={firstMs:primary.info.wall,extraMs:tick()-before,ok:answer.ok,issue,
      firstLocator:primary.info.locator,firstPoints:primary.info.points,
      reviewPoints:all[1]?.points,geometryPoints:all.find(x=>x.locator==='geometry')?.points,light:all[2]?.light,
      passes:all.filter(x=>x.locator!=='consensus').length}
    if(recovery)info.review.recovery=recovery
    for(const k of ['tracking','inference','search','processing'])
      info[k]=all.reduce((sum,x)=>sum+x[k],0)
    info.processedFrames=all.reduce((sum,x)=>sum+(x.locator==='consensus'?0:x.frames),0)
    info.memory=Math.max(...all.map(x=>x.memory))
    info.wall=tick()-begin
    info.passes=passes.map(passLog)
    return attach({...answer,info},clips.get(answer))
  }finally{input.dispose()}
}

async function command(msg){
  switch (msg.type) {
    case 'init':{
      const a=new Assets(msg.assets)
      network=new Network(a)
      await Promise.all([engine.start(a),network.start(msg.preference,msg.model)])
      return network.describe()
    }
    case 'preview':{
      const key=JSON.stringify(msg.opts)
      if(previewKey!==key||!previewTracker){
        previewTracker=new Tracker(engine,msg.opts.previewHz||12,msg.opts)
        previewKey=key
      }
      previewTracker.add(msg.image,0)
      const batch=previewTracker.take(1)
      await network.open(msg.opts.model)
      const out=await infer(batch,msg.opts.model)
      return {points:markers(out[0]),roi:batch[0].roi,grid:msg.opts.previewHz?null:engine.grid(out[0]),stamp:msg.stamp,
        session:msg.opts.session}
    }
    case 'begin':
      previewTracker=null
      await network.open(msg.opts.model)
      current=new Clip(msg.opts,msg.hz,true)
      return true
    case 'frame':
      if(current)await current.append(msg.image,msg.stamp)
      return true
    case 'end':{
      if(!current)throw Error('采集已中断')
      const clip=current
      current=null
      return attach(await clip.finish(msg.initial,false,msg.mark),clip)
    }
    case 'cancel':current=null;return true
    case 'perception':
      await network.open(msg.opts.model)
      return video(msg.file,msg.opts,null,false,null,false,true)
    case 'measure':
      await network.open(msg.opts.model)
      return await video(msg.file,msg.opts,msg.initial,false,null,true)
    case 'video':
      await network.open(msg.opts.model)
      return await video(msg.file,msg.opts,msg.initial,msg.deep,msg.mark)
    default:throw Error('未知计算任务')
  }
}
let queue=Promise.resolve()
onmessage=({data})=>{
  queue=queue.then(async()=>{
    try{emit('done',{id:data.id,value:await command(data)})}
    catch(e){
      if(data.type==='frame')current=null
      emit('error',{id:data.id,message:e?.message||String(e)})
    }finally{data.image?.close()}
  })
}
