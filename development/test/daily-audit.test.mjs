import test from 'node:test'
import assert from 'node:assert/strict'
import {compareDaily,moveDistance,replayDaily,sealDaily} from '../tools/daily-audit.mjs'
import {home} from '../src/adapters/puzzles/333/blind/bld-cube.js'
const events=(s,offset=1)=>s.split(' ').map((move,j)=>({move,frame:j+offset}))
const initial=replayDaily(home,events('F U D'),10).end
const x={id:'x',initial,n:10,ok:true,events:events("D' U' F'")}
const y={...x,id:'y',ok:false,events:[]}
test('空手序不会让从复原态开始的录像自动通过',()=>{
  assert.equal(replayDaily(home,[],20).solved,false)
  assert.throws(()=>sealDaily([{...x,initial:home,events:[]}]))
  assert.throws(()=>sealDaily([x,x]))
  assert.throws(()=>sealDaily([{...x,n:2}]))
  assert.throws(()=>sealDaily([{...x,events:[{frame:1,move:'?' }]}]))
  assert.throws(()=>sealDaily([{...x,events:x.events.slice().reverse()}]))
  assert.throws(()=>compareDaily(sealDaily([x]),sealDaily([{...x,n:11}])))
})
test('动作相同、帧号相同、等价手序和终态一致分开统计',()=>{
  const a=sealDaily([x,y]),b=sealDaily([{...x,id:'y'}, {...x,events:events("D' U' F'",2)}])
  const ref=new Map([['x',events("U' D' F'")],['y',x.events]])
  const t=compareDaily(a,b,ref).fromScramble
  assert.equal(t.saved,1);assert.equal(t.lost,0);assert.equal(t.sameMoves,1);assert.equal(t.sameFrames,0)
  assert.equal(t.equivalentAfter,2);assert.equal(t.strictAfter,1)
  assert.equal(moveDistance(['L','L'],['L2']),2)
  assert.equal(moveDistance([],['R']),1)
  assert.notEqual(a.sha256,b.sha256)
  assert.equal(a.sha256,sealDaily([y,x]).sha256)
  assert.equal(compareDaily(b,a).fromScramble.lost,1)
})
