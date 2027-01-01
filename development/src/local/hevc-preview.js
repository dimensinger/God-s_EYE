import {bundle} from '../core/client.js'

// A short-lived worker lets the user leave the review pane at any time. The
// preview is never written to the project, exported or used for pose recovery.
export async function previewCompat(file,codec,signal,progress){
  signal.throwIfAborted()
  const {preview,files}=bundle()
  if(!preview||!['hevc','ffv1'].includes(codec)||!files[codec+'.wasm'])throw Error('当前版本未包含该编码的兼容预览组件')
  const url=URL.createObjectURL(new Blob([preview],{type:'text/javascript'}))
  let worker,timer,cancel
  try{
    worker=new Worker(url)
    return await new Promise((resolve,reject)=>{
      const bump=()=>{
        clearTimeout(timer)
        timer=setTimeout(()=>reject(Error('预览编码超时，可关闭预览继续查看手序')),30000)
      }
      cancel=()=>reject(signal.reason)
      signal.addEventListener('abort',cancel,{once:true})
      worker.onerror=()=>reject(Error('兼容预览线程无法启动'))
      worker.onmessage=({data})=>{
        if(data.preview)resolve(data.preview)
        else if(data.error)reject(Error(data.error))
        else{bump();progress(data.progress)}
      }
      bump()
      worker.postMessage({file,codec,asset:files[codec+'.wasm']})
    })
  }finally{
    clearTimeout(timer)
    if(cancel)signal.removeEventListener('abort',cancel)
    worker?.terminate()
    URL.revokeObjectURL(url)
  }
}
