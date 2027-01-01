// Offline, paired camera-stream ablation. This executable has no reader for
// turns, BLE packets, ground truth, label sets, turn timestamps or evaluation files.
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {createHash} from 'node:crypto'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
import {LiveColours} from '../vision/lighting.mjs'
import {FollowColours} from '../vision/follow-colours.mjs'
import {readShot,faceReference} from '../vision/face-burst.mjs'
import {warmPair,Palette,frames as views,describe,rectify} from '../vision/evidence.mjs'
import {LiveTint} from '../vision/live-tint.mjs'
import {TurnTracker} from '../vision/turns.mjs'
const read=f=>JSON.parse(readFileSync(f,'utf8'))
const hash=s=>createHash('sha256').update(s).digest('hex')
const fold=c=>c==='R'||c==='L'?'*':c
const label=q=>q.w>=.19&&Math.max(...q.p)>.425?describe(q.p).best:'-'
const methods=Array.from({length:4},(_,k)=>({multiLight:!!(k&1),stickerMemory:!!(k&2)}))
function prepareRows(records){
 return records.map(({t,roi,r,items,raw})=>{
   if(!items)return {frame:{t,roi,r}}
   const points=raw.map(q=>({...q})),index=[]
   for(const c of points)index[c.i]=c
   const samples=items.map(c=>({...c,p:index[c.i].p,point:index[c.i]}))
   return {frame:{t,roi,r,points},samples}
 })
}
function applyHistory(rows){
 const history=new LiveColours()
 for(const {frame,samples} of rows){
   if(!samples)history.clear()
   else history.apply(samples,frame.t)
 }
}
// Legacy clips have no separate six-photo capture. Accept only a currently
// visible, static prefix consistent with the initial facelets. Collapse R/O
// *before* alignment. A moved row cannot be mapped back to an original ID.
// A reference created at time t can be used only from the next observation.
class Opening{
 constructor(initial){
   this.initial=initial
   this.groups=Array.from({length:54},()=>[])
   this.streak=0;this.valid=0;this.checked=0;this.last=-Infinity
   this.palette=new Palette()
 }
 make(t){
   this.last=t
   const seen=this.groups.reduce((s,g)=>s+!!g.length,0)
   this.seen=seen
   if(seen===54){
     const shots=[]
     for(let i=0;i<54;i+=9){
       const slots=this.groups.slice(i,i+9).map(c=>c.slice().sort((a,b)=>b.w-a.w))
       const n=Math.min(8,...slots.map(c=>c.length))
       const rows=Array.from({length:n},(_,k)=>({cells:slots.map(c=>c[k])}))
       const shot=readShot(rows,rows[0],shots)
       for(let k=0;k<9;k++)shot.cells[k].samples=slots[k].filter(c=>!c.borrowed)
       shots.push({...shot,confirmed:true,slot:this.initial[i+4],colors:this.initial.slice(i,i+9)})
     }
     this.ref=faceReference(shots)
     this.complete??=t
   }else{
     const ref=this.palette.refs
     ref.warm=warmPair(this.groups)
     if(ref.warm||ref.every(Boolean))this.ref=ref
   }
 }
 accept(f,items){
   if(this.done)return
   const t=f.t
   if(t>12||this.complete!=null&&t-this.complete>1.3){
     if(this.valid&&this.last<t)this.make(t)
     this.done=t;return
   }
   if(!f.r||!f.points||f.points.length<8)return
   const clear=f.points.filter(c=>c.w>=.35&&c.d<=.18&&Math.max(...c.p)>.65)
   if(clear.length<8)return
   const evidence=clear.map(c=>[c.i,fold(describe(c.p).best)])
   let winner,score=-1,next=-1
   for(const {ids} of views){
     let hits=0
     for(const [i,label] of evidence)hits+=fold(this.initial[ids[i]])===label
     if(hits>score){winner=ids;next=score;score=hits}
     else if(hits>next)next=hits
   }
   this.checked++
   if(score<evidence.length*.82){
     if(++this.streak>=3){
       if(this.valid)this.make(t)
       this.done=t
     }
     return
   }
   if(score<.90*evidence.length||score-next<2)return
   this.streak=0;this.valid++
   const map=new Map(items.map(c=>[c.i,c]))
   for(const pt of f.points){
     if(!pt.rgb||pt.w<.30||pt.d>.18||pt.borrowed)continue
     const id=winner[pt.i],g=this.groups[id]
     if(g.length&&t-g.at(-1).t<.055)continue
     if(id%9===4)this.palette.include(pt,Math.floor(id/9))
     const c=map.get(pt.i)
     g.push({...pt,t,n:c?.n,glare:c?.glare})
     if(g.length>40)g.shift()
   }
   if(t-this.last>.45)this.make(t)
 }
 summary(){
   return {checked:this.checked,visible:this.seen||0,accepted:this.valid,completed:this.complete??null,stop:this.done??null,warm:!!this.ref?.warm,relative:!!this.ref?.relative,bank:this.ref?.lighting?.map(g=>g.length)}
 }
}
function input(records,initial){
 const rows=prepareRows(records)
 applyHistory(rows)
 const open=new Opening(initial)
 for(const row of rows){
   row.ref=open.ref
   open.accept(row.frame,row.samples)
 }
 return {rows,opening:open.summary()}
}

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
