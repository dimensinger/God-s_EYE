import test from 'node:test'
import assert from 'node:assert/strict'
import {createCube} from '../src/core/cube.js'
import {puzzles,puzzleOf,targetOf,compatible,visual} from '../src/core/projects.js'
import {verifyReplay,fromText} from '../src/core/replay.js'
import {defaultGroups,editGroups,mergeGroups} from '../src/storage/practice-groups.js'
import {SessionLedger} from '../src/storage/ledger.js'
import {parseArchive} from '../src/storage/archive.js'
import physics from '../src/vendor/min2phase.js'

let seed=58177
const random=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296)
const inverse=m=>m.endsWith("'")?m.slice(0,-1):m.endsWith('2')?m:m+"'"
const undo=s=>s.split(' ').reverse().map(inverse).join(' ')
const group={id:crypto.randomUUID(),puzzleId:'444',mode:'standard',name:'大阶练习'}
const record={record_id:crypto.randomUUID(),...targetOf(group,"Rw U2 F'"),groupId:group.id,mode:'standard',stopped_at:12,duration_ms:1200}

test('三阶的 200 条 30 步序列与原 min2phase 引擎逐步一致',()=>{
  const c=createCube({order:3,length:30})
  for(let i=0;i<200;i++){
    const {scramble,initial}=c.generate(random)
    let state=c.home
    for(const move of scramble.split(' ')){
      assert.equal(c.apply(state,move),physics.applyMove(state,move))
      state=c.apply(state,move)
    }
    assert.equal(state,initial)
    assert.equal(state,physics.fromScramble(scramble))
  }
})
for(const [order,length] of [[2,11],[4,40],[5,60]])test(order+' 阶打乱与宽转置换 100 轮',()=>{
  const puzzle=puzzleOf({puzzleId:String(order).repeat(3)}),c=puzzle.impl
  assert.equal(c.home.length,6*order**2)
  const distinct=Array.from(c.home,(_,i)=>String.fromCharCode(256+i)).join('')
  for(const face of 'URFDLB')for(let width=1;width<order;width++){
    const turn=(width>2?width:'')+face+(width>1?'w':'')
    const next=c.apply(distinct,turn)
    assert.equal(new Set(next).size,distinct.length)
    const changed=Array.from(next).filter((v,i)=>v!==distinct[i]).length
    assert.equal(changed,order*order-(order%2)+4*order*width)
    assert.equal(c.apply(next,inverse(turn)),distinct)
    assert.equal(c.apply(next,turn),c.apply(distinct,turn+'2'))
    assert.equal([turn,turn,turn].reduce(c.apply,next),distinct)
  }
  for(let i=0;i<100;i++){
    const t=c.generate(random)
    assert.equal(c.isSolved(t.initial),false)
    assert.deepEqual(c.parse(t.scramble),t)
    const moves=t.scramble.split(' ')
    assert.equal(moves.length,length)
    const axis=m=>'URFDLB'.indexOf(m.match(/[URFDLB]/)[0])%3
    for(let j=1;j<length;j++)assert.notEqual(axis(moves[j]),axis(moves[j-1]))
    assert.equal(undo(t.scramble).split(' ').reduce(c.apply,t.initial),c.home)
  }
  if(order>2){
    assert.deepEqual(c.parse('r u2 f’'),c.parse("2Rw Uw2 Fw'"))
    assert.equal(c.isSolved(c.parse('Rw').initial),false)
    assert.ok(c.isSolved(c.apply(c.apply(c.home,(order>3?order-1:'')+'Rw'),"L'")))
  }
  assert.ok(!c.isSolved('U'.repeat(c.home.length)))
  for(const bad of ['R R’','R2 R2','R3','1Rw','3R','Rww','Rw2\'','XYZ',order+'Uw','0Rw',''])assert.throws(()=>c.parse(bad))
})
test('适配器声明、状态边界和严格输入',()=>{
  assert(puzzles.some(p=>p.id==='333'))
  assert.equal(puzzleOf({}).id,'333')
  assert.throws(()=>puzzleOf({puzzleId:'no-such-project'}))
  assert.throws(()=>compatible({...group,mode:'blind'}))
  assert.throws(()=>targetOf({puzzleId:'222'},'Rw'))
  assert.throws(()=>targetOf(group,'4Rw'))
  assert.throws(()=>targetOf({},'Rw'))
  assert.equal(visual({mode:'standard'}),false)
  assert.equal(targetOf({puzzleId:'555'},'3Rw U').initial.length,150)
})
test('自动复盘不能伪造末态、超出片长、倒序或向手录注入时间',()=>{
  const moves=undo(record.scramble).split(' ').map((move,i)=>({move,sec:.2+i*.1,foo:true}))
  const opts={origin:'video',driver:'camera-test',seconds:1}
  const result=verifyReplay(record,moves,opts)
  assert.equal(result.final,puzzleOf(record).impl.home)
  assert.equal(result.events[0].foo,undefined)
  for(const sec of [-1,NaN,3,Infinity,.05])assert.throws(()=>verifyReplay(record,[moves[0],{...moves[1],sec},moves[2]],opts))
  assert.throws(()=>verifyReplay(record,moves.slice(1),opts))
  assert.throws(()=>verifyReplay({...record,puzzleId:'333'},moves,opts))
  assert.throws(()=>fromText(record,"R U2 L'"))
  assert.equal(fromText(record,undo(record.scramble)).events[0].sec,undefined)
})
test('同模式不同阶严格隔离，最后一个大阶组删除回三阶，兼容旧记录',async()=>{
  const ledger=new SessionLedger()
  const groups=await ledger.saveGroup(group,true)
  const r=await ledger.insert(record)
  assert.equal(r.num,1)
  assert.throws(()=>editGroups(groups,{...group,puzzleId:'555'},false))
  assert.throws(()=>mergeGroups(groups,[...defaultGroups(),{...group,puzzleId:'222'}]))
  assert.throws(()=>editGroups(defaultGroups(),{...group,id:'standard'},false))
  await assert.rejects(ledger.update(record.record_id,{puzzleId:'222'}))
  await assert.rejects(ledger.insert({...record,puzzleId:'222',record_id:crypto.randomUUID()}))
  const result=fromText(record,undo(record.scramble))
  const recover=row=>parseArchive(JSON.stringify({version:1,records:[row],groups}))
  const saved=await recover({...record,result})
  assert.equal(saved.rows[0].result.final,result.final)
  assert.equal(saved.rows[0].result.origin,'manual')
  await assert.rejects(recover({...record,puzzleId:'555'}))
  await assert.rejects(recover({...record,result:{...result,events:[{move:'U'}]}}))
  const old=await parseArchive(JSON.stringify({version:1,records:[{
    scramble:'R',record_id:crypto.randomUUID(),stopped_at:500,mode:'standard',duration_ms:1234
  }]}))
  assert.equal(old.rows[0].puzzleId,'333')
  const removed=await ledger.removeGroup(await ledger.previewRemoval(group))
  assert.equal(removed.next.puzzleId,'333')
  assert.equal((await ledger.read()).length,0)
})
