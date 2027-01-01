// Offline, paired camera-stream ablation. This executable has no reader for
// turns, BLE packets, ground truth, label sets, turn timestamps or evaluation files.
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {createHash} from 'node:crypto'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
import {input} from './replay-input.mjs'
import {FollowColours} from '../vision/follow-colours.mjs'
import {describe,rectify} from '../vision/evidence.mjs'
import {LiveTint} from '../vision/live-tint.mjs'
import {TurnTracker} from '../vision/turns.mjs'
const read=f=>JSON.parse(readFileSync(f,'utf8'))
const hash=s=>createHash('sha256').update(s).digest('hex')
const label=q=>q.w>=.19&&Math.max(...q.p)>.425?describe(q.p).best:'-'
const methods=Array.from({length:4},(_,k)=>({multiLight:!!(k&1),stickerMemory:!!(k&2)}))
// Run from development. Offline sensor samples and sealed four-column output
// digests are intentionally kept separate from the versioned project.
const [root='assets/coach/relative/colour-transfer',...ids]=process.argv.slice(2)
const jobs=read(resolve(root,'index.json'))
const seals=JSON.parse(gunzipSync(readFileSync(resolve(root,'guardclock.json.gz'))))
const selected=jobs.filter(q=>ids.length===0||ids.includes(q.id))
if(!ids.length)assert.equal(selected.length,Object.keys(seals).length)
else assert.equal(new Set(ids).size,selected.length,'Unknown clip identifier')
let count=0,sites=0
for(const {id,initial} of selected){
  assert.match(id,/^[-\w]+$/)
  assert.match(initial,/^[URFDLB]{54}$/)
  const meta=read(resolve(root,'parallel',id+'.time'))
  const file=resolve(root,meta.front.same?'locked':'cross',id+'.json.gz')
  const raw=gunzipSync(readFileSync(file))
  assert.equal(hash(raw),meta.front.hash,id+' camera input changed')
  const {rows}=input(JSON.parse(raw),initial)
  const readers=methods.map(opts=>new FollowColours(opts))
  const trackers=methods.map(opts=>new TurnTracker(initial,opts))
  const observed=trackers.map(()=>null)
  const legacy=new LiveTint()
  trackers.forEach((tracker,i)=>{
    const original=tracker.colours.read.bind(tracker.colours)
    tracker.colours.read=(f,p)=>observed[i]=original(f,p)
  })
  const results=[]
  let last=-Infinity
  for(const {frame,ref} of rows){
    if(frame.t-last>1.2){
      readers.forEach(r=>r.clear())
      legacy.clear()
    }
    last=frame.t
    const votes=readers.map((reader,k)=>{
      const output=frame.r?reader.read(frame,ref):[]
      if(k===0&&frame.r&&frame.points?.length){
        const previous=legacy.apply(frame,ref,rectify(frame,ref))
        assert.deepEqual(output,previous,id+' baseline changed')
      }
      const labels=output.map(label).join('')
      observed[k]=null
      trackers[k].reference=ref
      trackers[k].read(frame)
      assert.equal((observed[k]||[]).map(label).join(''),labels,id+' downstream dependency')
      return labels
    })
    for(let i=0;i<votes[0].length;i++){
      const [base,light,memory,both]=votes.map(s=>s[i])
      assert.equal(both,light===base?memory:light,id+' feedback between corrections')
    }
    results.push([frame.t,frame.r||null,(frame.points||[]).map(v=>v.i),...votes])
    count++
    sites+=votes[0].length
  }
  assert.equal(rows.length,seals[id].n)
  assert.equal(hash(JSON.stringify(results)),seals[id].sha,id+' colour output changed')
}
console.log({verified:selected.length,frames:count,sites})
