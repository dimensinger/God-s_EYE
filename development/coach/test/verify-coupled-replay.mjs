// Reproduce the immutable trial without any answer trace. Run from development.
// Option 1: the original local browser cache. Option 2: a raw observation
// directory on the compute host, with index.json and raw/<id>.time + .json.gz.
import {readFileSync,existsSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {createHash} from 'node:crypto'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
import {FACES,play} from '../cube.mjs'
import {TurnTracker} from '../vision/turns.mjs'
import {input} from './replay-input.mjs'

const read=p=>JSON.parse(readFileSync(p,'utf8'))
const hash=v=>createHash('sha256').update(v).digest('hex')
const source='03d2100ef6558c69cefe0ea78b81572831436767df8bcbea9864fb41c46949d9'
const batch={
  browser:'2203f9bcb1cf1b775f60c0355b40ce8a427bbea611f4639c1599be8582e040ab',
  gpu:'74aac3d099a230a8480e8fd7f91ccd4f5d467b1327e872f70f0275fc5316c481'
}
const [root='assets/coach/relative/colour-transfer',device='browser',...ids]=process.argv.slice(2)
assert(Object.hasOwn(batch,device))
const jobs=read(resolve(root,'index.json')).filter(j=>!ids.length||ids.includes(j.id))
assert.equal(jobs.length,ids.length?new Set(ids).size:234,'Check clip IDs and manifest')
const sources=existsSync(resolve(root,'raw'))
assert(sources||device==='browser','Compute-host cache required')
const classes=['steady','commit','checking','moving','unsure','lost','limited']
const label=q=>q.w>=.19&&Math.max(...q.p)>.425?FACES[q.p.indexOf(Math.max(...q.p))]:'-'
const checks=[],empty=[0,0,0,0]
let count=0
for(const {id,initial,mode} of jobs){
  assert.match(id,/^[\w-]+$/)
  assert.match(initial,/^[URFDLB]{54}$/)
  const meta=sources?read(resolve(root,'raw',id+'.time')):read(resolve(root,'parallel',id+'.time')).front
  const path=resolve(root,sources?'raw':meta.same?'locked':'cross',id+'.json.gz')
  const buffer=gunzipSync(readFileSync(path))
  assert.equal(hash(buffer),meta.hash)
  const {rows}=input(JSON.parse(buffer),initial)
  const columns=[],traces=[]
  for(let coupling=0;coupling<4;coupling++){
    const tracker=new TurnTracker(initial,{coupling})
    const event=[],kinds=[],column=[]
    for(const [i,{frame,ref}] of rows.entries()){
      tracker.reference=ref
      const result=tracker.read(frame)
      const k=classes.indexOf(result.status)
      assert(k>=0)
      kinds.push(k)
      column.push(tracker.observed.map(label).join(''))
      for(const move of result.actions){
        event.push([i,frame.t,move,result.recovered?'recovery':result.observedAt!=null?'window':'regular'])
      }
    }
    assert.equal(tracker.state,play(initial,event.map(a=>a[2])))
    traces.push({event,status:kinds.join(''),end:tracker.state})
    columns.push(column)
    if(mode!=='ten'&&!event.length)empty[coupling]++
  }
  const colour=rows.map(({frame:f},j)=>[f.t,f.r||null,(f.points||[]).map(p=>p.i),...columns.map(q=>q[j])])
  const result=hash(source+meta.hash+hash(JSON.stringify(colour))+initial+JSON.stringify(traces))
  const saved=resolve(root,'localOnly',id+'.time')
  if(!sources&&existsSync(saved))assert.equal(result,read(saved).signature)
  checks.push(result)
  count+=rows.length
}
const digest=hash(JSON.stringify(checks))
if(!ids.length){
  assert.equal(count,90175)
  assert.equal(digest,batch[device])
}
console.log({clips:jobs.length,frames:count,empty,digest})
