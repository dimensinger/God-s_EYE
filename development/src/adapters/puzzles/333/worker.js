import {calibrateYellowWhite} from './vision/yellow-white.js'
import {turnSample} from './vision/turn-sample.js'
import {compareColors} from './vision/environment-pair.js'
import {sampleEnvironment,applyEnvironment,validProfile} from './vision/environment.js'
import {encodePoints,passLog} from './vision/diagnostics.js'
import {stopVerdict} from './vision/stop-rule.js'
import {geometryPath} from './vision/geometry-track.js'
import {warmStats,rebalance} from './vision/chroma.js'
import {ReviewTracker} from './vision/review-track.js'
import {ActiveTracker,activeRefine,choosePadding,needsActive,probeFrames} from './vision/active-track.js'
import {RecheckTracker,strongestPass,recheckOptions} from './vision/recheck-track.js'
import {trackHealth} from '../../../capture/video-health.js'
import {compatFrames,selectDecoder} from '../../../capture/hevc.js'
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
    this.review=review?.recheck?'recheck':review?.active?(review.refined?'activeGeometry':'active'):review?.refined?'geometry':review?'review':null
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
    if(this.opts.environment&&!this.opts.environmentCheck){
      for(let i=0;i<result.length;i++)result[i]=applyEnvironment(result[i],this.opts.environment)
    }
    this.inference+=tick()-t
    this.rois.push(...batch.map(r=>r.roi))
    this.times.push(...batch.map(r=>r.stamp));this.rows.push(...result)
    const age=tick()-this.started
    if(age-this.lastUpdate>(this.live?85:180)){
      this.lastUpdate=age
      emit('progress',{label:this.review?.startsWith('active')?'复查手中魔方':this.review==='geometry'?'按格心校准取景':this.review?'复查原片':'识别画面',done:this.rows.length,sec:this.times.at(-1),duration:this.duration,
        fps:1000*this.rows.length/age,model:this.opts.model,live:this.live})
      if(this.live)emit('points',{points:markers(result.at(-1)),roi:batch.at(-1).roi,
        grid:engine.grid(result.at(-1)),stamp:this.times.at(-1),live:true})
    }
  }
  async finish(initial,deep,mark,poseOnly=false,pointsOnly=false){
    const queue=this.tracker.frames
    while(queue.length)await this.drain(Math.min(this.batch,queue.length))
    this.tracker=null
    if(this.opts.environmentCheck){
      if(!validProfile(this.opts.environment))throw Error('本次采集的颜色分布无效')
      // 固定取帧、取景、模型和时戳，色板是两次复盘唯一的输入差异。
      // 两组都从同一份原始观测开始，互不沿用搜索结果。
      const raw=this.rows,opts=this.opts
      const next=raw.map(row=>applyEnvironment(row,opts.environment))
      const colors=compareColors(raw,next,this.times,engine,opts.environmentHome)
      const solve=(rows,environment,label)=>{
        const pass=Object.assign(Object.create(Clip.prototype),this,{rows,opts:{...opts,environment},label})
        emit('progress',{label})
        const start=tick()
          try{
            const {ok,events,method,reason,info}=pass.evaluate(initial,deep,mark,false,false)
            return {ok,events,method,reason,info:{environmentVersion:info.environmentVersion,
              environmentEnds:info.environmentEnds,frames:info.frames,hz:info.hz,model:info.model,
              solveMs:tick()-start}}
          }catch(error){
            // 一组无法确定持方时，另一组仍需独立完成，失败组不能借用另一组的动作。
            return {ok:false,reason:error?.message||'复盘未完成',events:[],
              info:{frames:this.times.length,model:opts.model,solveMs:tick()-start}}
          }
      }
      const baseline=solve(raw,undefined,'标定前')
      const calibrated=solve(next,opts.environment,'标定后')
      return {...calibrated,baseline,colors}
    }
    return this.evaluate(initial,deep,mark,poseOnly,pointsOnly)
  }
  evaluate(initial,deep,mark,poseOnly,pointsOnly){
    const n=this.times.length
    if (n<4 || this.times.at(-1)-this.times[0]<.15)throw Error('视频中没有足够的有效帧')
    const hz=(n-1)/(this.times.at(-1)-this.times[0])
    if(hz<5||hz>125)throw Error('有效画面共 '+n+' 帧，实测 '+hz.toFixed(1)+' FPS，解算需要 5 至 125 FPS。')
    // 每遍取景独立校准，停表检查、搜索和导出使用同一组格心。
    const calibrated=calibrateYellowWhite(this.rows)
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
    if(validProfile(this.opts.environment))info.environmentVersion=this.opts.environment.version
    if(this.opts.environmentCheck){
      // 首尾各自需要多面连续复原证据，不能从搜索给出的终态反推。仅抽查首尾短暂停留。
      const end=this.times.at(-1)
      const matches=at=>{
        const proof=checkStop(this.times,this.rows,row=>engine.grid(row),{at,slack:220})
        return proof?.status==='match'&&!proof.partial
      }
      info.environmentEnds=[matches(this.times[0]+.10),matches(end-.32)]
    }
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
    const progress=(label,done,total)=>emit('progress',{label:this.label?this.label+' · '+label:this.review?'复查 · '+label:label,done,total})
    const cut=blind?this.times.findLastIndex(t=>t<=mark.at+mark.slack/1000+.00001)+1:n
    if(cut<4)throw Error('停表前没有足够的有效帧')
    let result=engine.solve(cut<n?this.rows.slice(0,cut):this.rows,hz,initial,progress,deep,false,
      blind?{mark,gate:stopCheck,times:this.times}:null)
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
    const decodeMode=await selectDecoder(track,network.assets)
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
      const compatible=decodeMode!=='native'
      if(compatible)emit('progress',{label:'使用内置 '+decodeMode.toUpperCase()+' 解码器读取原片'})
      const samples=compatible?compatFrames(track,network.assets,health.frames):new VideoSampleSink(track).samples()
      let decoded=0,last=-1
      for await(const sample of samples){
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
    const clips=new WeakMap(),views=new WeakMap()
    async function decode(clip){
      clip.duration=duration
      const tracker=clip.tracker
      const decoded=await visit((sample,stamp)=>clip.append(sample,stamp))
      if(clip.review&&tracker.i!==tracker.times.length)throw Error('原片复查帧数不一致')
      const out=await clip.finish(initial,deep,mark,poseOnly,pointsOnly)
      if(poseOnly)return out
      if(!clip.review||out.ok||out.stopCheck?.status==='unsolved')clips.set(out,clip)
      views.set(out,{rois:clip.rois,times:clip.times})
      out.info.decoded=decoded
      if(decodeMode!=='native')out.info.decodeMode=decodeMode
      out.info.stride=step
      return out
    }
    const begin=tick()
    const primary=await decode(new Clip(opts,hz,false))
    if(opts.environmentCheck)return primary
    if(poseOnly)return primary
    if(pointsOnly)return attach(primary,clips.get(primary),'recomputed')
    // 仅在离线深搜失败时重定位。手选框和已经复原的路径不改动。
    if(primary.stopCheck?.status==='unsolved'||primary.ok||!deep||opts.roi||mark?.blind&&primary.events?.length)return attach(primary,clips.get(primary))
    const before=tick()
    const passes=[primary]
    let active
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
          clip.rows=[]
          if(boxes){
            tracker.boxes=boxes;tracker.i=0;tracker.refined=true
            const refined=new Clip(opts,hz,false,tracker)
            refined.tracking=tick()-t
            passes.push(await decode(refined))
          }
        }
      }
    }catch(e){issue=e?.message||'复查未完成'}
    // 仅在自动取景的普通三阶复盘中检查证据不足的原片。不影响首轮通过、手选、盲拧或拍表判定。
    const mayRecheck=!mark?.blind&&!opts.environmentCheck&&opts.model==='A'&&(opts.locator??'auto')==='auto'&&
      network.assets.entries['C.onnx']&&!passes.some(p=>p.ok||p.stopCheck?.status==='unsolved')
    let recheck
    if(mayRecheck&&needsActive(passes)){
      const started=tick()
      active={model:'C',ms:0,probeFrames:0,probeInference:0,passes:0}
      try{
        const tracker=new ActiveTracker(engine,hz)
        emit('progress',{label:'复查 · 寻找手中的魔方'})
        await visit((sample,stamp)=>tracker.inspect(sample,stamp))
        if(tracker.seal()){
          const pick=probeFrames(tracker.times.length),probes=[]
          let i=0
          await visit((sample,stamp)=>{
            if(pick.has(i))probes.push(...tracker.samples(i,sample,stamp))
            i++
          })
          if(i!==tracker.times.length||probes.length!==pick.size*3)throw Error('取景抽查帧数不一致')
          const t=tick(),raw=[]
          await network.open(active.model)
          const size=network.batch(false)
          for(let k=0;k<probes.length;k+=size)raw.push(...await infer(probes.slice(k,k+size),active.model))
          active.probeInference=tick()-t
          active.probeFrames=raw.length
          probes.length=0
          const choice=active.choice=choosePadding(engine,raw)
          active.inspect=tick()-started
          if(choice.viable){
            tracker.scale.pad=choice.pad
            const options=recheckOptions(opts,active.model)
            for(let j=0;j<2;j++){
              const clip=new Clip(options,hz,false,tracker)
              const extra=await decode(clip)
              passes.push(extra)
              active.passes++
              if(extra.ok||extra.stopCheck?.status==='unsolved'||j)break
              const refined=activeRefine(tracker,clip.rows)
              clip.rows=[]
              if(!refined)break
              tracker.boxes=refined;tracker.refined=true;tracker.i=0
            }
          }
        }
      }catch(e){active.issue=e?.message||'运动取景未完成'}
      finally{active.ms=tick()-started;active.inspect??=active.ms}
    }else if(mayRecheck){
      // 位置已清楚时不再找框，只在观测最完整的一遍上独立复查格心。
      const prior=strongestPass(passes),started=tick()
      recheck={from:prior.info.locator,model:'C'}
      try{
        emit('progress',{label:'复查 · 复用已有取景核对格心'})
        await network.open(recheck.model)
        recheck.loadMs=tick()-started
        const tracker=new RecheckTracker(engine,hz,views.get(prior))
        const p=await decode(new Clip(recheckOptions(opts,recheck.model),hz,false,tracker))
        passes.push(p)
        recheck.ok=p.ok
      }catch(e){recheck.issue=e?.message||'格心复查未完成'}
      finally{recheck.ms=tick()-started}
    }
    const answer=passes.find(p=>p.stopCheck?.status==='unsolved')||passes.find(p=>p.ok)||primary
    const all=passes.map(p=>p.info)
    const info={...answer.info}
    info.review={firstMs:primary.info.wall,extraMs:tick()-before,ok:answer.ok,issue,
      firstLocator:primary.info.locator,firstPoints:primary.info.points,
      reviewPoints:all.find(q=>q.locator==='review')?.points,geometryPoints:all.find(q=>q.locator==='geometry')?.points,
      light:all.find(q=>q.light)?.light,passes:all.length}
    for(const k of ['tracking','inference','search','processing'])
      info[k]=all.reduce((sum,x)=>sum+x[k],0)
    info.processedFrames=all.reduce((sum,x)=>sum+x.frames,0)
    if(active){
      info.review.active=active
      info.tracking+=Math.max(0,active.inspect-active.probeInference)
      info.inference+=active.probeInference
      info.processing+=active.inspect
      info.processedFrames+=active.probeFrames
    }
    if(recheck){
      info.review.recheck=recheck
      info.inference+=recheck.loadMs||0
      info.processing+=recheck.loadMs||0
    }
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
    case 'turnSample':
    case 'sample':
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
      if(msg.type==='turnSample'){
        const cam=engine.calibrationCamera(out[0]),data=turnSample(out[0],cam,batch[0].rgba)
        if(!data)return null
        // 在首个可靠画面上锁定包含整方翻转余量的正方形。以整幅画面短边为单位。
        const r=batch[0].roi
        data.window={x:r.x+(cam[9]-95.5)/192*r.w,y:r.y+(cam[10]-95.5)/192*r.h,
          size:Math.max(.06,Math.min(1.55,r.size*cam[11]/27))}
        return data
      }
      if(msg.type==='sample')return sampleEnvironment(out[0],engine.grid(out[0]))
      if(msg.opts.environment)out[0]=applyEnvironment(out[0],msg.opts.environment)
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
