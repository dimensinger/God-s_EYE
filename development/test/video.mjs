import {run} from './edge.mjs'
import fs from 'node:fs'
import {examples} from '../src/adapters/puzzles/333/blind/bld-examples.js'
const short=examples.slice(0,2).join(' ')
const list=[{words:short},{cut:16},{words:"M' U2 M U2 E' R2 E R2 S' U2 S U2"},{}]
await run('render.html',async page=>{
 console.log(await page.evaluate(()=>init()))
 for(const [i,config] of list.entries()){
  const meta=await page.evaluate(v=>generate(v),config)
  console.log('case',i,meta.N,meta.expected)
  const base64=await page.evaluate(()=>new Promise(resolve=>{const r=new FileReader;r.onload=()=>resolve(r.result.split(',')[1]);r.readAsDataURL(movie.file)}))
  fs.writeFileSync('assets/test-'+i+'.mp4',Buffer.from(base64,'base64'))
  fs.writeFileSync('assets/test-'+i+'.json',JSON.stringify(meta))
  const answer=await page.evaluate(()=>testCase(true))
  console.log('auto',JSON.stringify(answer))
  if(!(answer.ok||answer.cut))console.log('fixed',JSON.stringify(await page.evaluate(()=>testCase(false))))
 }
})
