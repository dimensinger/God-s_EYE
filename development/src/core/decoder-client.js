import {zh} from './stored-text.js'
import {decoderFor,puzzleId} from './projects.js'
import {verifyReplay} from './replay.js'

// 新项目只收到自己的资源、计算运行库、视频和打乱初态。成绩、历史手序、相机 ID 不传进 Worker。
export function decoderAssets(entries,id){
  const shared=['runtime.mjs','runtime.wasm']
  return Object.fromEntries(Object.entries(entries).filter(([k])=>
    shared.includes(k)||k.startsWith('compute/')||k.startsWith('decoders/'+id+'/')))
}
export async function runDecoder({job,contents,preference,progress}){
  const {record}=job
  const driver=decoderFor(record)
  if(!driver||!contents.decoder)throw Error(zh('decoder.missing'))
  const blob=await job.file
  if(job.cancelled)throw Error(zh('job.cancelled'))
  if(!blob?.size)throw Error(zh('decoder.noVideo'))
  const url=URL.createObjectURL(new Blob([contents.decoder],{type:'text/javascript'}))
  let worker
  try{
    const answer=await new Promise((resolve,reject)=>{
      job.abort=()=>reject(Error(zh('job.cancelled')))
      worker=new Worker(url)
      worker.onerror=e=>reject(Error(e.message||zh('decoder.crashed')))
      worker.onmessageerror=()=>reject(Error(zh('decoder.unreadable')))
      worker.onmessage=({data})=>{
        if(data.type==='progress')progress(job.id,data)
        else if(data.type==='done')resolve(data.value)
        else reject(Error(data.message||zh('decoder.failed')))
      }
      worker.postMessage({puzzleId:puzzleId(record),initial:record.initial,
        file:blob.slice(0,blob.size,blob.type),preference,assets:decoderAssets(contents.files,driver.id)})
    })
    return verifyReplay(record,answer.events,{origin:'video',driver:driver.id,seconds:answer.seconds})
  }finally{
    job.abort=null
    worker?.terminate()
    URL.revokeObjectURL(url)
  }
}
