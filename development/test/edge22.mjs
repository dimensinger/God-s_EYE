// 输入只允许调用方已导出的同批 22 把。仅通过测试用临时浏览器提交单段录像和打乱。
import {run} from './edge.mjs'
import fs from 'node:fs'
import path from 'node:path'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {supplement} from '../src/adapters/puzzles/333/vision/view-evidence.js'
const [folder,output,target='render.html']=process.argv.slice(2)
const meta=JSON.parse(fs.readFileSync(path.join(folder,'edge22.json')))
assert.deepEqual(meta.map(x=>x.num).sort((a,b)=>a-b),Array.from({length:22},(_,i)=>i+1))
fs.mkdirSync(output,{recursive:true,mode:0o700})
await run(target,async page=>{
  await page.evaluate(()=>{
    const el=document.createElement('input')
    el.id='probeMovie';el.type='file';document.body.append(el)
    const data=JSON.parse(document.getElementById('assets').textContent)
    const url=URL.createObjectURL(new Blob([data.worker],{type:'text/javascript'}))
    const w=new Worker(url)
    let id=1
    window.request=async(type,fields)=>new Promise((ok,no)=>{
      id++
      w.onerror=err=>no(Error(err.message))
      w.onmessage=({data:r})=>{if(r.id===id)r.type==='done'?ok(r.value):no(Error(r.message))}
      w.postMessage({id,type,...fields})
    })
    window.probeInit=request('init',{assets:data.files,model:'A',preference:'auto'})
  })
  console.log('init',await page.evaluate(()=>probeInit))
  for(const item of [...meta.slice(1),meta[0]]){
    const key='edge-'+String(item.num).padStart(2,'0'),dest=path.join(output,key+'.json')
    if(fs.existsSync(dest))continue
    if(process.env.MEASURE && !item.events?.length)continue
    if(item.wrong){fs.writeFileSync(dest,JSON.stringify({skipped:'wrong'}));console.log(key,'wrong, skipped');continue}
    const file=path.resolve(folder,item.file)
    assert(file.startsWith(path.resolve(folder)+path.sep)&&/^edge-\d\d\.(mp4|webm)$/.test(item.file))
    assert.equal(createHash('sha256').update(fs.readFileSync(file)).digest('hex'),item.sha256)
    await (await page.$('#probeMovie')).uploadFile(file)
    if(process.env.MEASURE){
      const {cam,local,times,hz,mirror}=await page.evaluate(async({initial,opts})=>{
        const file=document.getElementById('probeMovie').files[0]
        const {cam,local,times,hz,mirror}=await request('measure',{initial,file:file.slice(0,file.size,file.type),opts})
        function encoded(data){
          const b=new Uint8Array(data.buffer)
          let s=''
          for(let j=0;j<b.length;j+=8192)s+=String.fromCharCode(...b.subarray(j,j+8192))
          return btoa(s)
        }
        return {cam:encoded(cam),local:encoded(local),times,hz,mirror}
      },{initial:item.initial,opts:item.options})
      const floats=b=>new Float32Array(Uint8Array.from(Buffer.from(b,'base64')).buffer)
      const t=performance.now()
      const viewTrace=supplement(item.initial,item.events,{cam:floats(cam),local:floats(local),times,hz,mirror},item.mirror)
      assert(viewTrace)
      fs.writeFileSync(dest,JSON.stringify({viewTrace,hz,mirror}),{mode:0o600})
      console.log(key,'measured',times.length,Math.round(hz),Math.round(performance.now()-t))
      continue
    }
    const data=await page.evaluate(async({initial,opts,mark})=>{
      const file=document.getElementById('probeMovie').files[0]
      const out=await request('video',{initial,file:file.slice(0,file.size,file.type),opts,mark,deep:true})
      const {ok,reason,events,viewTrace,info,method,mirror,stopCheck}=out
      return {ok,reason,events,viewTrace,info,method,mirror,stopCheck}
    },{initial:item.initial,opts:item.options,mark:{at:item.sync.start+item.duration_ms/1000,slack:160,blind:item.mode==='blind'}})
    fs.writeFileSync(dest,JSON.stringify(data),{mode:0o600})
    console.log(key,data.ok,data.reason||'',data.events?.length,data.viewTrace?.n,'wall',Math.round(data.info.wall),'pose',Math.round(data.info.poseMs||0))
  }
})
