import {zh} from './stored-text.js'
import builtins from '../generated/compute.js'

// 通过普通的命名张量跨越运行库边界。输入预处理和输出解释由项目负责。
export function onnxFactory(assets,runtime=globalThis.ort){
  let ready
  async function configure(){
    if(!runtime)throw Error(zh('compute.noOnnx'))
    const urls=[]
    try{
      const files={}
      for(const [key,type] of [['mjs','text/javascript'],['wasm','application/wasm']]){
        const bytes=await assets.bytes('runtime.'+key)
        files[key]=URL.createObjectURL(new Blob([bytes],{type}))
        urls.push(files[key])
      }
      runtime.env.wasm.numThreads=1
      runtime.env.wasm.proxy=false
      runtime.env.logLevel='error'
      runtime.env.wasm.wasmPaths=files
    }catch(e){urls.forEach(url=>URL.revokeObjectURL(url));throw e}
    // URL 需要保留到 Worker 退出，后续打开其他模型会复用。
  }
  return async (provider,description='')=>{
    await (ready??=configure())
    return {
      description,
      async open(bytes){
        const session=await runtime.InferenceSession.create(bytes,{
          executionProviders:[provider],graphOptimizationLevel:'all'
        })
        const cache=new WeakMap()
        return {
          async run(inputs){
            const feeds={}
            for(const [key,tensor] of Object.entries(inputs)){
              if(!cache.has(tensor))cache.set(tensor,new runtime.Tensor(tensor.type,tensor.data,tensor.dims))
              feeds[key]=cache.get(tensor)
            }
            return session.run(feeds)
          },
          release:()=>session.release()
        }
      }
    }
  }
}

export class Compute {
  constructor(assets,{adapters=builtins,navigator=globalThis.navigator,onnx=onnxFactory(assets)}={}){
    this.assets=assets
    this.adapters=adapters
    this.context={navigator,onnx}
    this.sessions=new Map()
    this.errors=[]
  }
  async start(preference='auto',probe=async()=>{}){
    const fallback=this.adapters.find(b=>b.meta.id==='wasm')
    const list=preference==='auto'?this.adapters.filter(b=>b!==fallback&&b.meta.auto!==false):
      this.adapters.filter(b=>b!==fallback&&b.meta.id===preference)
    if(preference!=='auto'&&preference!=='wasm'&&!list.length)this.errors.push(zh('compute.notInstalled'))
    for(const adapter of [...list,fallback].filter(Boolean)){
      try{
        const {meta,impl}=adapter
        this.adapter=adapter
        this.backend=await impl.create({...this.context,
          bytes:name=>this.assets.bytes('compute/'+meta.id+'/'+name)})
        if(typeof this.backend?.open!=='function')throw Error(zh('compute.noOpen'))
        // 只有真正完成首个模型的预热，才认定当前设备可用。
        await probe(this)
        return this
      }catch(e){
        this.errors.push(adapter.meta.label+' · '+(e?.message||String(e)))
        await this.release()
      }
    }
    throw Error(this.errors.join(' / ')||zh('compute.none'))
  }
  async open(key,read){
    if(this.sessions.has(key))return this.sessions.get(key)
    const session=await this.backend.open(await read(),key)
    if(typeof session?.run!=='function'){
      await session?.release?.()
      throw Error(zh('compute.noRun'))
    }
    this.sessions.set(key,session)
    return session
  }
  batch(live){
    const n=this.adapter?.impl.batch?.[live?'live':'file']??1
    return Number.isInteger(n)&&n>0&&n<=32?n:1
  }
  describe(){
    return {provider:this.adapter?.meta.id,providerLabel:this.adapter?.meta.label,
      adapter:this.backend?.description||'',models:[...this.sessions.keys()],reason:this.errors.join(' / ')}
  }
  async release(){
    for(const s of this.sessions.values())try{await s.release?.()}catch{}
    this.sessions.clear()
    try{await this.backend?.release?.()}catch{}
    this.backend=this.adapter=null
  }
}
