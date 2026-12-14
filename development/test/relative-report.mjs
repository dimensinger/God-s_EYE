// 重算可读性指标。输入为单独保存的本机测试数据，不随源码分发。
import fs from 'node:fs'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
import {relativePath,displayMove} from '../src/adapters/puzzles/333/review/relative.js'
import {analyze} from '../src/adapters/puzzles/333/review/phases.js'
const [folder,measured,after,before]=process.argv.slice(2)
const read=(p,k)=>JSON.parse(fs.readFileSync(resolve(p,k)))
globalThis.GE_PHASES=JSON.parse(fs.readFileSync('src/data/phases.json','utf8'))
const rows=read(folder,'edge22.json')
assert.deepEqual(rows.map(r=>r.num).sort((a,b)=>a-b),Array.from({length:22},(_,i)=>i+1))
const original=[],relative=[],weak=[],fresh=[],freshBefore=[]
let skipped=0,failed=0,succeeded=0,stored=0,improved=0
const measures=[]
const counts=(words,set)=>words.filter(w=>set.includes(w)).length
// 初始持方是坐标约定，复原中的 x/y/z 仍计入可读性分母。
const tokens=events=>events.filter(e=>!e.setup).map(e=>displayMove(e.move,'r')[0])
const startLengths=[0,0,0]
const stats=arr=>({n:arr.length,turns:counts(arr,'xyz'),rRUF:counts(arr,'rRUF'),rRUDF:counts(arr,'rRUDF'),
  counts:Object.fromEntries([...'URFDLBurfdlbxyzMES'].map(c=>[c,counts(arr,c)]))})
for(const r of rows){
  const key='edge-'+String(r.num).padStart(2,'0')+'.json'
  const a=read(before,key),b=read(after,key)
  for(const k of ['ok','events','skipped','reason'])assert.deepEqual(a[k],b[k])
  if(b.skipped)skipped++
  else if(!b.ok)failed++
  else{
    succeeded++
    assert(b.viewTrace)
    const events=b.events.map(e=>({...e,ms:(e.sec-r.sync.start)*1000}))
    const phases=await analyze(r.initial,events,r.duration_ms)
    const p=relativePath({...r,result:{...b,phases,events}},{side:'left'})
    assert(p)
    fresh.push(...tokens(p.events))
    freshBefore.push(...tokens(events))
    measures.push(b.info.poseMs)
  }
  if(!r.events?.length)continue
  const m=read(measured,key)
  const phases=await analyze(r.initial,r.events,r.duration_ms,r.bottom)
  const p=relativePath({...r,result:{events:r.events,phases,viewTrace:m.viewTrace}},{side:'left'})
  assert(p)
  const src=tokens(r.events),out=tokens(p.events)
  startLengths[p.setup.length]++
  assert.equal(p.nets[0],r.initial)
  assert.equal(p.nets[p.setup.length][4]+p.nets[p.setup.length][22],p.first)
  stored++
  original.push(...src);relative.push(...out)
  weak.push(p.weak)
  if(counts(out,'rRUF')/out.length>counts(src,'rRUF')/src.length)improved++
}
console.log(JSON.stringify({cameraSide:'left',recordings:rows.length,stored,improved,startLengths,weak:weak.filter(Boolean).length,
  original:stats(original),relative:stats(relative),redecode:{succeeded,failed,skipped,
  statusAndEventsUnchanged:true,before:stats(freshBefore),relative:stats(fresh),poseMs:measures}},null,2))
