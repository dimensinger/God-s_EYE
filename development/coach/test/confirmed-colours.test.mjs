import test from 'node:test'
import assert from 'node:assert/strict'
import {play,turn,FACES,home} from '../cube.mjs'
import {frames} from '../vision/evidence.mjs'
import {ConfirmedColours} from '../vision/confirmed-colours.mjs'
import {TurnTracker,moves} from '../vision/turns.mjs'
import {permutation,transpose} from '../../src/adapters/puzzles/333/review/view-math.js'
import {scrambled} from './motion.mjs'

const rgb={U:[212,220,220],R:[147,22,24],L:[223,78,14],B:[11,55,188],F:[14,161,48],D:[235,215,9]}
function capture(state,t,wrong=-1,v=0,proportion=.72){
  const {rows,ids}=frames[v]
  return {t,r:transpose(rows),points:[...ids].map((k,i)=>{
    const face=state[k],d=wrong===k?proportion:0
    const p=Array.from(FACES,c=>c===face?1-d:'RL'.includes(c)?d:0)
    return {i,w:.93,d:.05,p,rgb:rgb[face]}
  })}
}
function run(s,f,ref){
  const copy=structuredClone(f)
  const output=s.apply(f,ref,f.points)
  for(let j=0;j<output.length;j++){
    const p=output[j].p,raw=f.points[j].p
    for(const k of [0,2,3,5])assert.equal(p[k],raw[k])
    assert(Math.abs(p[1]+p[4]-raw[1]-raw[4])<1e-12)
  }
  assert.deepEqual(copy,f)
  return output
}
test('All physical sticker IDs follow only commits, including compound recovery and repeated colours',()=>{
  const tracker=new TurnTracker(scrambled,{coupling:1})
  const token=String.fromCharCode(...Array.from({length:54},(_,i)=>65+i))
  let trace=token
  for(const m of moves){
    const path=[m,'U','D2']
    tracker.setState(play(tracker.state,path),path)
    trace=play(trace,path)
    assert.equal(trace,Array.from(tracker.confirmed.origin,i=>token[i]).join(''))
    assert.equal(tracker.state,Array.from(tracker.confirmed.labels,k=>FACES[k]).join(''))
    assert.equal(new Set(tracker.confirmed.origin).size,54)
  }
  tracker.gap()
  assert.equal(trace,Array.from(tracker.confirmed.origin,i=>token[i]).join(''))
  tracker.setState(home)
  assert.deepEqual([...tracker.confirmed.origin],Array.from({length:54},(_,i)=>i))
})
test('V1 uses two direct readings after a turn, not an old pixel, its own vote or an unconfirmed proposal',()=>{
  const s=new ConfirmedColours(scrambled)
  for(const t of [0,.08])run(s,capture(scrambled,t))
  const step=moves.find(m=>permutation(m).some((id,i)=>scrambled[id]==='L'&&scrambled[i]==='R'))
  const perm=permutation(step),slot=perm.findIndex((id,i)=>scrambled[id]==='L'&&scrambled[i]==='R')
  const state=turn(scrambled,step)
  const f=capture(state,.17,slot)
  run(s,f)
  assert.equal(s.origin[slot],slot)
  s.commit([step])
  const old=structuredClone(s.history[perm[slot]])
  const use=run(s,capture(state,.24,slot,8))
  assert(use[frames[8].ids.indexOf(slot)].p[4]>.5)
  assert.deepEqual(old,s.history[perm[slot]])
  s.clear()
  assert(run(s,capture(state,.31,slot))[frames[0].ids.indexOf(slot)].p[1]>.5)
})
test('V2 corrects an independently oriented warm centre, not a lone centre or a protected brightness-only palette',()=>{
  for(const v of [0,8,19]){
    const f=capture(home,0,40,v,.97)
    f.points=f.points.filter(q=>[4,22,40].includes(frames[v].ids[q.i]))
    const k=f.points.findIndex(q=>frames[v].ids[q.i]===40)
    const s=new ConfirmedColours(home,2)
    assert(run(s,f)[k].p[4]>.5)
    assert(run(s,{...f,t:.12,points:[f.points[k]]})[0].p[1]>.5)
    const ref={relative:{light:true,hue:false}}
    assert.equal(run(s,{...f,t:.2},ref),f.points)
    assert.equal(s.last,-Infinity)
  }
})
test('A frame cannot rescue itself through the online distribution. Timing gaps reset photo evidence',()=>{
  const s=new ConfirmedColours(scrambled,2)
  const slot=scrambled.indexOf('R')
  for(const t of [0,.1,.2,.3]){
    const q=capture(scrambled,t,slot)
    run(s,q)
    assert(!s.history[slot])
  }
  assert(s.readings[slot]?.length>0)
  run(s,capture(scrambled,2,slot))
  assert(!s.readings[slot])
})
