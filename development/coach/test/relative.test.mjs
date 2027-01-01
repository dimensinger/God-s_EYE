import {test} from 'node:test'
import assert from 'node:assert/strict'
import {FACES} from '../cube.mjs'
import {scrambled} from './motion.mjs'
import {readShot,inspectFace,reserveWarm,classifyBatch,faceReference,setCentre} from '../vision/face-burst.mjs'
import {relativePalette,relativeVote,relativeScore} from '../vision/relative.mjs'
import {rectify} from '../vision/evidence.mjs'
import {TurnTracker} from '../vision/turns.mjs'

const ink={R:[140,26,20],L:[224,40,30],U:[211,216,215],F:[40,201,48],D:[224,200,22],B:[31,70,204]}
const point=(f,light=1,identical=false)=>({
  p:[...FACES].map(x=>+(x===('RL'.includes(f)?'R':f))),
  rgb:ink[identical&&f==='L'?'R':f].map(x=>Math.round(x*light)),w:.93
})
function make(order,identical=false){
  const shots=[],answers=[],conflicts=[]
  for(const f of order){
    const i=9*FACES.indexOf(f),s=scrambled.slice(i,i+9)
    const row={cells:[...s].map(x=>point(x,.92+.03*shots.length,identical))}
    const shot=readShot([row,row],row,shots)
    const result=inspectFace(shot,shot.slot,shots)
    if(result.conflict){
      assert(!result.repeat)
      assert(reserveWarm(shot,result,shots))
      conflicts.push(f)
    }
    shots.push(shot);answers.push(s)
    if(shots.length<6)assert.equal(relativePalette(shots),undefined)
  }
  assert.equal(conflicts.length,1)
  return {shots,answers}
}
test('Different patterns with two red centres can arrive in either order or last, without edits',()=>{
  for(const order of ['LRFDBU','RLDBFU','RDFBUL','LBUDRF']){
    const {shots,answers}=make(order)
    assert.equal(shots.filter(s=>s.provisional).length,2)
    assert.equal(relativePalette(shots).hue,false)
    classifyBatch(shots)
    assert.deepEqual(shots.map(s=>s.colors),answers)
    assert(shots.every(s=>s.slot===s.colors[4]&&!s.provisional&&!s.edits))
    assert.equal(faceReference(shots).relative,undefined)
    for(const s of shots)s.confirmed=true
    const ref=faceReference(shots)
    assert(ref.relative.reviewed)
    const points=[...'RLFUDB'].map((f,i)=>({...point(f),i}))
    const live=rectify({points},ref)
    assert(live[0].p[1]>.9&&live[1].p[4]>.9)
    const previous=rectify({points},faceReference(shots,false))
    assert.deepEqual(live.slice(2),previous.slice(2))
    assert.equal(points[1].p[1],1)
  }
})
test('A reviewed six-face brightness split reaches the live turn tracker without building a hue history',()=>{
  const {shots}=make('LRFDBU')
  classifyBatch(shots)
  for(const shot of shots)shot.confirmed=true
  const reference=faceReference(shots)
  assert.equal(reference.relative.hue,false)
  assert.equal(reference.relative.light,true)
  const tracker=new TurnTracker(scrambled,{reference})
  const points=[...scrambled.slice(0,27)].map((colour,i)=>({...point(colour),i,d:.05}))
  assert(points.some(p=>p.p[1]===1&&p.rgb[0]===ink.L[0]))
  for(let j=0;j<12;j++){
    const out=tracker.read({t:j/15,r:[1,0,0,0,1,0,0,0,1],points})
    assert.equal(out.status,'steady')
    assert.equal(out.state,scrambled)
  }
  assert.equal(tracker.tint.rows.length,0)
})
test('Indistinguishable centres require a decision at review and no reference is inherited',()=>{
  const {shots}=make('LRFDBU',true)
  assert(!relativePalette(shots))
  classifyBatch(shots)
  assert.equal(shots.map(s=>s.colors[4]).join(''),'--FDBU')
  setCentre(shots[0],'L');setCentre(shots[1],'R')
  shots.forEach(s=>s.confirmed=true)
  assert(!faceReference(shots).relative)
})
test('A genuine repeat or a third warm face does not consume another slot',()=>{
  const {shots}=make('LRFDBU')
  const s=structuredClone(shots[0])
  const repeat=inspectFace(s,s.slot,[shots[0]])
  assert(repeat.repeat)
  assert(!reserveWarm(s,repeat,[shots[0]]))
  assert(!reserveWarm(s,{conflict:shots[0]},shots))
})
test('Manual centre and sticker edits survive classification and later retakes',()=>{
  const {shots}=make('LRFDBU')
  setCentre(shots[0],'L')
  shots[0].edits[0]='B'
  classifyBatch(shots)
  assert.equal(shots[0].colors[4],'L')
  assert.equal(shots[0].colors[0],'B')
  shots[0].confirmed=true
  const keep=structuredClone(shots[0])
  delete shots[1].checked
  classifyBatch(shots)
  assert.deepEqual(shots[0],keep)
})
test('A whole dark face and a whole bright face do not establish two colours by brightness alone',()=>{
  const shots=[...'URFDLB'].map(f=>({cells:Array.from({length:9},()=>point(f))}))
  assert(!relativePalette(shots))
  const {shots:good}=make('LRFDBU')
  const ref=relativePalette(good)
  const washed=point('R');washed.rgb=[254,242,220]
  assert.equal(relativeScore(washed,ref),undefined)
  assert.deepEqual(relativeVote(washed.p,washed,ref,0),washed.p)
  const p=[.01,.88,.01,.01,.08,.01]
  const q=relativeVote(p,point('L'),ref,0)
  assert(q[4]>.8)
  assert.equal(q[1]+q[4],p[1]+p[4])
  for(const i of [0,2,3,5])assert.equal(q[i],p[i])
})
