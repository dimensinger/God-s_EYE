import {zh} from './stored-text.js'
import {platform} from './platform.js'
import {hasClassic} from './projects.js'
import {runDecoder} from './decoder-client.js'
let source
export function bundle(){
  if(!source){
    const data=document.getElementById('assets')
    if(!data?.textContent.trim()&&!globalThis.GODS_LOCAL)
      throw Error(zh('job.noAssets'))
    source=globalThis.GODS_LOCAL||JSON.parse(data.textContent)
    if (data)data.remove()
    delete globalThis.GODS_LOCAL
  }
  return source
}

export class LocalWorker {
  constructor(notify=()=>{}) {
    this.notify=notify
    this.pending=new Map()
    this.serial=0
  }
  async init(preference,model) {
    if(this.ready)return this.ready
    const contents=bundle()
    this.url=URL.createObjectURL(new Blob([contents.worker],{type:'text/javascript'}))
    this.worker=new Worker(this.url)
    this.worker.onmessage=({data})=>{
      if(data.type==='progress'||data.type==='points'){this.notify(data);return}
      const cb=this.pending.get(data.id)
      if(cb){
        this.pending.delete(data.id)
        if(data.type==='done')cb.resolve(data.value)
        else cb.reject(Error(data.message))
      }
    }
    this.worker.onerror=e=>this.close(e.message||zh('job.crashed'))
    this.worker.onmessageerror=()=>this.close(zh('job.transfer'))
    this.ready=this.ask('init',{assets:contents.files,preference,model})
    return this.ready
  }
  ask(type,fields={},transfer=[]){
    return new Promise((resolve,reject)=>{
      if(!this.worker)return reject(Error(zh('job.ended')))
      const id=++this.serial
      this.pending.set(id,{resolve,reject})
      try{this.worker.postMessage({type,id,...fields},transfer)}
      catch(e){this.pending.delete(id);reject(e)}
    })
  }
  frame(type,video,opts,stamp){
    const image=typeof VideoFrame==='function'?new VideoFrame(video):null
    if(!image)return Promise.reject(Error(zh('job.webcodecs')))
    return this.ask(type,{image,stamp,opts},[image])
  }
  close(reason=zh('job.cancelled')) {
    if(this.worker)this.worker.terminate()
    if(this.url)URL.revokeObjectURL(this.url)
    this.worker=this.ready=this.url=null
    for(const {reject} of this.pending.values())reject(Error(reason))
    this.pending.clear()
  }
}

// 预览、流式感知和离线复查可以各自收尾。上一把占用唯一计算线程时，新一把先保留原片。
export class Processor {
  constructor({status,points,progress,preference}){
    this.status=status;this.points=points;this.progress=progress;this.preference=preference
    this.jobs=[]
    this.busy=false;this.previewing=false
    // 上一把还在解算时，由它接着看相机，两边互不排队。
    this.eye=new LocalWorker()
    this.worker=new LocalWorker(msg=>{
      if(msg.type==='points')this.points(msg)
      else if(this.job)this.progress(this.job.id,msg)
    })
  }
  async load(name='A'){
    if(!hasClassic())return null
    const generation=this.generation
    if(!this.worker.ready)this.status({loading:true})
    try{
      const meta=await this.worker.init(this.preference(),name)
      if(generation===this.generation)this.status(meta)
      return meta
    }catch(e){
      if(generation===this.generation){
        this.worker.close()
        this.status({error:e.message})
      }
      throw e
    }
  }
  reset(){
    this.job?.abort?.()
    this.generation=(this.generation||0)+1
    this.worker.close();this.eye.close()
    this.live=null
    this.status({})
  }
  // 开着跟踪时提前备好，停表后才不用现等模型载入。备不好就退回原来的做法，等解算完再看。
  async standby(name){
    if(!hasClassic()||this.eye.ready||!this.worker.ready)return
    try{await this.worker.ready;await this.eye.init(this.preference(),name)}
    catch{this.eye.close()}
  }
  async preview(video,opts,stamp){
    const spare=this.busy||!!this.live,worker=spare?this.eye:this.worker
    if(this.previewing||!worker.ready)return
    this.previewing=true
    try{
      const msg=await worker.frame('preview',video,opts,stamp)
      if(spare||!this.busy&&!this.live)this.points(msg)
    }finally{this.previewing=false}
  }
  begin(opts,hz) {
    if(this.busy||this.live||!this.worker.ready)return false
    const run=this.live={unread:0,drops:0,opts,count:0,hz}
    run.ready=this.worker.ask('begin',{opts,hz}).catch(e=>{run.error=e})
    return true
  }
  feed(video,stamp){
    const run=this.live
    if(!run||run.error)return
    if(run.unread>=platform.inferenceQueue){run.drops++;return}
    run.unread++;run.count++
    try{
      this.worker.frame('frame',video,undefined,stamp).catch(e=>{run.error=e}).finally(()=>run.unread--)
    }catch(e){run.error=e}
  }
  cancelLive(){
    if(this.live)this.worker.ask('cancel').catch(()=>{})
    this.live=null
    this.drain()
  }
  submitProject(record,file){
    return new Promise((resolve,reject)=>{
      this.jobs.push({id:record.record_id,record,file,resolve,reject})
      this.drain()
    })
  }
  submit({id,initial,opts,file,live,deep=true,mark,poseOnly=false}){
    if(!hasClassic()||typeof initial!=='string'||!/^[URFDLB]{54}$/.test(initial))
      return Promise.reject(Error(zh('job.need333')))
    const run=live?this.live:null
    if(run)this.live=null
    return new Promise((resolve,reject)=>{
      const job={id,initial,opts,file,run,deep,mark,resolve,reject,poseOnly}
      if(run)this.jobs.unshift(job)
      else this.jobs.push(job)
      this.drain()
    })
  }
  cancel(id){
    if(this.job?.id===id){
      this.job.cancelled=true
      if(this.job.record)this.job.abort?.()
      else this.reset()
    }else{
      this.jobs=this.jobs.filter(q=>{
        if(q.id!==id)return true
        q.reject(Error(zh('job.cancelled')))
        return false
      })
    }
  }
  async drain(){
    if(this.busy||this.live||!this.jobs.length)return
    this.busy=true
    const job=this.job=this.jobs.shift()
    const {run,file,opts,initial,deep,mark}=job
    try{
      if(job.record){
        const output=await runDecoder({job,contents:bundle(),preference:this.preference(),progress:this.progress})
        if(job.cancelled)throw Error(zh('job.cancelled'))
        job.resolve(output)
        return
      }
      await this.load(opts.model)
      if(job.cancelled)throw Error(zh('job.cancelled'))
      if(job.poseOnly){
        const blob=await file
        if(!blob?.size)throw Error(zh('job.noOriginal'))
        const result=await this.worker.ask('measure',{file:blob.slice(0,blob.size,blob.type),initial,opts})
        if(!job.cancelled)job.resolve(result)
        return
      }
      let result,fall
      if(run){
        try{
          await run.ready
          if(run.error)throw run.error
          result=await this.worker.ask('end',{initial,mark})
          result.info.drops=run.drops
          if(result.stopCheck?.status!=='unsolved'){
            if(!result.ok)fall=zh('job.liveUnsolved')
            else if(run.drops>run.count*.09&&file)fall=zh('job.liveGaps')
          }
        }catch(e){fall=e.message}
      }
      if(!run||fall){
        if(job.cancelled)throw Error(zh('job.cancelled'))
        const blob=await file
        if(job.cancelled)throw Error(zh('job.cancelled'))
        if(blob?.size){
          const liveInfo=result?.info
          const trace=answer=>answer&&({ok:answer.ok,reason:answer.reason,info:answer.info,
            attempts:answer.attempts,method:answer.method,stopCheck:answer.stopCheck})
          const livePass=trace(result)
          try{
            const offline=await this.worker.ask('video',{file:blob.slice(0,blob.size,blob.type),opts,initial,deep,mark})
            if(offline.stopCheck?.status==='unsolved'||offline.ok||(!result?.ok&&(!mark?.blind||!result?.events?.length||offline.events?.length)))result=offline
            if(fall){
              result.fallback=fall;result.liveInfo=liveInfo
              result.alternative=result===offline?livePass:trace(offline)
            }
          }catch(e){
            // 原片损坏时，保留流式识别已经得到的手序及统计。
            if(!result)throw e
            result.fallback=fall
            result.alternative={ok:false,reason:e.message}
            if(!result.ok)result.reason=zh('job.liveOffline',{reason:e.message})
          }
        }
      }
      if(job.cancelled)throw Error(zh('job.cancelled'))
      if(!result)throw Error(fall||zh('job.noVideo'))
      job.resolve(result)
    }catch(e){job.reject(e)}
    finally{
      this.busy=false;this.job=null
      if(job.cancelled&&!job.record&&!this.jobs.length)this.load(opts.model).catch(()=>{})
      this.drain()
    }
  }
}
