// 只用程序生成的手序测试无原片、跳步、起手、视角、时间边界及盲拧。
// 传入额外目录时可对原先 22 把中已解出的手序副本运行同样的检查。
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {example} from '../src/adapters/puzzles/333/blind/bld-examples.js'
import {initialIds,defaultScheme,home,faceOf} from '../src/adapters/puzzles/333/blind/bld-cube.js'
import {FRAMES,positions,relativeTurn} from '../src/adapters/puzzles/333/review/view-math.js'
import {analyze} from '../src/adapters/puzzles/333/review/phases.js'
import {reconstruction,animationPlan,cameraPath} from '../src/adapters/puzzles/333/review/export-path.js'
import {frameSchedule} from '../src/adapters/puzzles/333/review/model-video.js'
import {gifStream,sampleColors} from '../src/adapters/puzzles/333/review/model-gif.js'
import physics from '../src/vendor/min2phase.js'
globalThis.GE_PHASES=JSON.parse(readFileSync('src/data/phases.json','utf8'))
const solved=s=>[0,9,18,27,36,45].every(i=>s.slice(i,i+9)===s[i].repeat(9))
function verify(row,path){
  const text=reconstruction(row,path)
  assert(text.startsWith(row.scramble.trim()+' //scramble\n\n'))
  assert(!text.includes('//收尾')&&!text.includes('*'))
  const words=text.split('\n').slice(1).flatMap(l=>l.split('//')[0].trim().split(/\s+/)).filter(Boolean)
    .map(w=>w.replace(/^([urfdlb])/,(_,f)=>f.toUpperCase()+'w'))
  if(row.result.ok)assert(solved(Array.from(words.reduce(relativeTurn,initialIds(row.initial)),faceOf).join('')))
  const plan=animationPlan(row,path)
  assert.equal(plan.first,path?.first||'UF')
  assert.deepEqual(plan.frame(0),plan.frame(.999))
  assert.deepEqual(plan.frame(plan.duration-.999),plan.frame(plan.duration))
  if(row.result.ok){
    assert(solved(plan.frame(plan.duration).state))
    assert(!plan.frame(plan.duration,true).levels?.some(x=>x!==1))
  }
  for(const fps of [25,60]){
    const {time,count}=frameSchedule(plan.duration,fps)
    assert.equal(time(fps-1),0)
    assert.equal(time(count-fps),plan.duration)
    assert(time(fps)>1&&time(count-fps-1)<plan.duration-1)
    assert(Math.abs(count/fps-plan.duration)<=.50001/fps)
  }
  return plan
}
const letters=['R','U',"R'","U'"]
const r={scramble:"U R U' R'",duration_ms:23740,initial:physics.fromScramble("U R U' R'"),
  result:{ok:true,events:letters.map((move,i)=>({move,ms:21100+200*i,inferred:i===1})),
    phases:{bottom:'D',chapters:[{name:'Cross',start:0,end:1},{name:'F2L 1',start:1,end:2},
      {name:'OLL',start:2,end:2},{name:'ZBLL',start:2,end:4},{name:'收尾',start:4,end:4}]}}}
assert.equal(reconstruction(r),"U R U' R' //scramble\n\nR //cross\nU //F2L pair-1\nR' U' //ZBLL")
const plan=verify(r)
assert(Math.abs(plan.duration-2.745)<1e-6)
assert.equal(plan.frame(0).state,r.initial)
assert.equal(plan.frame(plan.duration).state,home)
assert(plan.frame(0,true).levels.includes(2))
const before=JSON.stringify(r)
const alt=structuredClone(r)
alt.result.phases.chapters[0].name='XXC'
alt.result.phases.chapters[1].tag='ZBF2L / ZBLS'
assert(reconstruction(alt).includes('R //XXC\nU //F2L pair-1 · ZBF2L / ZBLS'))
alt.result.events.forEach(e=>delete e.ms)
assert(verify(alt).estimated)
assert.equal(JSON.stringify(r),before)
for(const f of FRAMES){
  const cfg={...defaultScheme(),front:f.front,top:f.top}
  const row=example(cfg)
  const b=verify(row)
  assert(b.frame(.5,true).levels.includes(2))
  assert(b.frame(.5,true).levels.includes(0))
  const partial=example(cfg,true)
  assert(reconstruction(partial).endsWith('//部分复盘'))
  verify(partial)
}
const sample=new Uint8Array(8*8*4).fill(250)
sample.set([240,50,40,255])
const hist=new Map()
sampleColors(hist,sample)
const gif=gifStream(8,hist)
gif.frame(sample,4)
gif.extend(96)
sample.fill(0)
gif.frame(sample,100)
const data=new Uint8Array(await gif.finish().arrayBuffer())
assert.equal(new TextDecoder().decode(data.slice(0,6)),'GIF89a')
assert.equal(data.at(-1),59)
console.log('PASS annotated text, timing, 24 blind schemes, incomplete solves, GIF structure')
if(process.argv[2]){
  const rows=JSON.parse(readFileSync(resolve(process.argv[2],'edge22.json')))
  let count=0,variants=0
  for(const row of rows){
    if(!row.events?.length)continue
    const v=JSON.parse(readFileSync(resolve(process.argv[3],'edge-'+String(row.num).padStart(2,'0')+'.json')))
    const phases=await analyze(row.initial,row.events,row.duration_ms,row.bottom)
    row.result={events:row.events,viewTrace:v.viewTrace,phases,ok:true}
    const original=JSON.stringify(row)
    verify(row)
    for(const side of Object.keys(positions)){
      for(const wideNotation of ['r','Rw']){
        const path=cameraPath(row,{wideNotation},side)
        const plan=verify(row,path)
        assert.equal(plan.first,path.first)
        variants++
      }
    }
    assert.equal(original,JSON.stringify(row))
    count++
  }
  assert.equal(count,19)
  console.log('PASS Edge saved sequences',count,'four views, two notations',variants)
}
