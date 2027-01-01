// node test/compare-daily-locator.mjs [已发布的内核] [新内核]
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {Engine} from '../src/adapters/puzzles/333/vision/engine.js'
const [ref='assets/private/engine.wasm',next='assets/compiled/engine.wasm']=process.argv.slice(2)
const pair=await Promise.all([ref,next].map(async p=>{
  const e=new Engine()
  await e.start({bytes:async f=>readFileSync(f==='engine.wasm'?p:'assets/private/'+f)})
  return e
}))
let seed=71245
const rand=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)>>>24)
let n=0
for(const [w,h] of [[4,4],[24,24],[72,104],[160,120],[316,560],[512,288],[704,396],[720,720]]){
  const raw=new Uint8Array(3*w*h)
  let prev
  for(let variant=0;variant<8;variant++){
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){
      const n=3*(y*w+x)
      const mask=variant===0?false:variant===1?x<w/3&&y<h/3:variant===2?x>.7*w&&y>.72*h:variant===3||x%29<variant&&y%19<variant
      for(let c=0;c<3;c++)raw[n+c]=mask?rand():77
    }
    for(const focus of [false,true]){
      const a=pair.map(e=>e.locations(raw,prev,w,h,focus))
      assert.deepEqual(a[1],a[0])
      n++
    }
    prev=raw.slice()
  }
}
console.log('identical locator outputs',n)
