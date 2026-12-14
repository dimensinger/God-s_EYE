import assert from 'node:assert/strict'
import {run} from './edge.mjs'
import fs from 'node:fs'
import {examples} from '../src/adapters/puzzles/333/blind/bld-examples.js'
const words=["M' U2 M U2 E' R2 E R2 S' U2 S U2",examples.join(' '),"M2 U M2 U' E2 F E2 F' S2 R S2 R'"]
const list=[]
for(const mask of [false,true])for(const hold of [5,3]){
 for(const [i,w] of words.entries())list.push({words:w,mask,hold,yaw:24+i*8,tilt:24,jitter:10})
 list.push({words:words[1],cut:16,mask,hold,yaw:40,tilt:22,jitter:8})
}
await run('render.html',async page=>{
 console.log(await page.evaluate(()=>init()))
 const out=[]
 for(const [i,config] of list.entries()){
  const meta=await page.evaluate(v=>generate(v),config)
  const ans=await page.evaluate(()=>testCase(true))
  const expected=config.cut?examples.slice(0,2).join(' '):meta.expected
  const correct=ans.actual===expected&&(config.cut?(!ans.ok&&ans.gate?.status==='unsolved'):ans.ok)
  console.log(i,config.mask,config.hold,config.cut,correct,ans.method,ans.gate?.status,ans.net?.toFixed(1),ans.chapters?.map(a=>a[0]).join(' '),ans.note||'')
  out.push({i,...config,expected,correct,...ans})
  fs.writeFileSync('assets/stress.json',JSON.stringify(out,null,2))
 }
 assert.equal(out.filter(row=>row.correct).length,16)
})
