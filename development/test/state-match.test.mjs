import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import physics from '../src/vendor/min2phase.js'

const {rotations}=globalThis.GE_PHASES=JSON.parse(readFileSync(new URL('../src/data/phases.json',import.meta.url)))
const {ScrambleGate}=await import('../src/adapters/puzzles/333/vision/state-match.js')
const {Inspection}=await import('../src/adapters/puzzles/333/vision/inspect.js')
const moves="F' L F R B' D' L2 B L2 D R2 D2 L2 B2 D F2 D2 F2 L2 B".split(' ')
const after=list=>physics.fromScramble(list.join(' ')),target=after(moves),faces='URFDLB'
let seed=11
const random=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296)
// 只露出 shown 里的几面。swap 把某几格读错，白中心一律读成橙色，和有标志的魔方一样。
function picture(state,shown='U',{swap=[],hide=[],color=x=>x}={}){
  const grid=new Float32Array(324),rot=rotations[Math.floor(random()*24)]
  for(let i=0;i<54;i++){
    const at=rot[i]
    if(!shown.includes(faces[Math.floor(at/9)])||hide.includes(at))continue
    const read=at===4?'L':swap.includes(at)?faces[(faces.indexOf(state[at])+2)%6]:color(state[at])
    grid[6*i+faces.indexOf(read)]=.9
  }
  return grid
}
function watch(gate,make,frames=12,start=0){
  const seen=[]
  for(let i=0;i<frames;i++)seen.push(gate.add(make(i),start+i*.1))
  return seen
}
test('打乱正确时，哪一面朝着镜头都不会判错',()=>{
  for(const shown of [...faces,'UF','RB','DL'])assert(!watch(new ScrambleGate(target),()=>picture(target,shown),30).includes('wrong'),shown)
  assert.equal(watch(new ScrambleGate(target),()=>picture(target,'RU')).at(-1),'match')
  // 一面对得上，另外几面仍可能错，不能说打乱正确。
  assert.equal(watch(new ScrambleGate(target),()=>picture(target,'R')).at(-1),'partial')
})
test('只露一面、手指挡住两格也能判出打乱不对，一秒左右就有结论',()=>{
  const start=after("R U2 L' U' D L' F2 B R' B2".split(' '))
  for(const face of faces)assert.equal(watch(new ScrambleGate(target),()=>picture(start,face,{hide:[faces.indexOf(face)*9,faces.indexOf(face)*9+1]})).at(-1),'wrong',face)
})
test('只做了一半，或者最后一步转错，也判得出',()=>{
  for(const list of [moves.slice(0,10),moves.slice(0,-1),[...moves.slice(0,-1),"B'"]])
    assert.equal(watch(new ScrambleGate(target),()=>picture(after(list),'UR')).at(-1),'wrong')
})
test('一格一直读错、几帧乱掉、红橙分不清，都不能当成打乱错误',()=>{
  assert(!watch(new ScrambleGate(target),()=>picture(target,'UF',{swap:[2]}),40).includes('wrong'))
  assert(!watch(new ScrambleGate(target),i=>picture(target,'UF',{swap:i%6<3?[0,1,2,3,5,18,19]:[]}),40).includes('wrong'))
  assert(!watch(new ScrambleGate(target),i=>i%2?null:new Float32Array(324),40).some(v=>v!=='unclear'))
  const other=target.split('').map(x=>x==='R'?'L':x).join('')
  assert(!watch(new ScrambleGate(target),()=>picture(other,'D'),20).includes('wrong'))
})
test('太久没看见就不再下结论，改对以后恢复正常',()=>{
  const gate=new ScrambleGate(target),bad=after(moves.slice(0,-2))
  assert.equal(watch(gate,()=>picture(bad,'UF')).at(-1),'wrong')
  assert.equal(gate.status(1.5),'wrong');assert.equal(gate.status(2),'unclear')
  assert.equal(watch(gate,()=>picture(target,'UF'),12,5).at(-1),'match')
})
test('最后一步刚转完就按空格，不能因为上一步的画面被拦',()=>{
  const gate=new ScrambleGate(target),before=after(moves.slice(0,-1))
  assert.equal(watch(gate,()=>picture(before,'UR'),15).at(-1),'wrong')
  gate.add(picture(target,'UR'),1.6);assert.notEqual(gate.add(picture(target,'UR'),1.7),'wrong')
  assert.notEqual(gate.add(null,1.8),'wrong')
  const hidden=new ScrambleGate(target)
  watch(hidden,()=>picture(before,'UR'),15)
  for(let i=0;i<7;i++)hidden.add(null,1.5+i*.1)
  assert.equal(hidden.status(2.1),'unclear')
})
test('观察核验只露一面也有结论，用同一个判断',()=>{
  const run=state=>{const q=new Inspection(target);let out;for(let i=0;i<12;i++)out=q.add(picture(state,'F'),i*.1);return out}
  assert.equal(run(target).status,'pending')
  const wrong=run(after(moves.slice(0,9)))
  assert.equal(wrong.status,'wrong');assert(wrong.conflicts.length>=2)
})
