import test from 'node:test'
import assert from 'node:assert/strict'
import {home,play,turn,FACES,list} from '../cube.mjs'
import {TurnTracker} from '../vision/turns.mjs'
import {frames} from '../vision/evidence.mjs'
import {transpose} from '../../src/adapters/puzzles/333/review/view-math.js'
import {scrambled} from './motion.mjs'
const image=(s,t,k,area=27)=>{
  const {rows,ids}=frames[k%24],points=[]
  for(let i=0;i<54;i++){
    if(ids[i]>=area)continue
    points.push({i,w:.79,d:.04,p:Array.from(FACES,c=>c===s[ids[i]]?.985:.003)})
  }
  return {points,r:transpose(rows),t}
}
function camera(coupling=3,initial=scrambled){
  const q=new TurnTracker(initial,{coupling}),log=[]
  let n=0
  function see(s,count=1,cells){
    for(let j=0;j<count;j++){
      const t=n*.06,f=s?image(s,t,n++,cells):{t:(n++)*.06}
      const {actions,state,observedAt}=q.read(f)
      if(observedAt!=null)assert(observedAt<=t&&t-observedAt<=.58)
      log.push(...actions)
      assert.equal(play(initial,log),state)
      if(q.confirmed)assert.equal(Array.from(q.confirmed.labels,k=>FACES[k]).join(''),state)
      if(q.window?.nodes){
        assert(q.window.nodes.length<=56)
        for(const node of q.window.nodes)assert(node.trace.every(r=>t-r.u<=.58))
      }
    }
  }
  return {see,q,log}
}
test('V3 carries unsettled actions across observations and emits the same legal sequence with varying local axes',()=>{
  const {q,see,log}=camera()
  const path=list("B' U L F2 U2 B D' R2 F L' B2 R'")
  let s=scrambled
  see(s,4)
  for(const m of path){
    s=turn(s,m)
    see(s,2)
  }
  see(s,9)
  assert.deepEqual(log,path)
  assert.equal(q.state,s)
})
test('An unsupported burst or an imaginary back-layer motion cannot write to history',()=>{
  for(const coupling of [0,1,2,3]){
    const c=camera(coupling,home)
    c.see(turn(home,'D'),11,16)
    c.q.gap()
    c.see(home,10)
    c.see(turn(home,'R'))
    c.see(home,9)
    assert.deepEqual(c.log,[])
    assert.equal(c.q.state,home)
  }
})
test('One face cannot resolve a hidden three-step gap. Two views can restore it without an endpoint',()=>{
  const {q,see,log}=camera()
  const path=list('R F L'),s=play(scrambled,path)
  see(s,35,9)
  assert.deepEqual(log,[])
  see(s,22)
  assert.deepEqual(log,path)
  assert.equal(q.state,s)
})
test('An interruption clears uncommitted paths and leaves the approved mapping in place',()=>{
  const {q,see,log}=camera()
  const s=turn(scrambled,'R')
  see(scrambled,4)
  see(s)
  assert.deepEqual(log,[])
  q.gap()
  assert(!q.window.nodes)
  see(scrambled,6)
  assert.equal(q.state,scrambled)
  see(s,8)
  q.gap()
  assert.equal(q.state,s)
  see(s,8)
  assert.deepEqual(log,['R'])
})
test('The four variants are deterministic on every prefix and never change shared readings',()=>{
  const tape=Array.from({length:36},(_,j)=>image(play(scrambled,['F','U','B2'].slice(0,j>>3)),j*.065,j))
  const copy=structuredClone(tape)
  const playStream=(k,n)=>{const q=new TurnTracker(scrambled,{coupling:k})
    return tape.slice(0,n).map(f=>[q.read(f),q.observed.map(c=>c.p)])}
  for(let k=0;k<4;k++){
    const a=playStream(k,36)
    assert.deepEqual(a.slice(0,22),playStream(k,22))
    assert.deepEqual(tape,copy)
  }
  assert.throws(()=>new TurnTracker(scrambled,{coupling:4}))
})
