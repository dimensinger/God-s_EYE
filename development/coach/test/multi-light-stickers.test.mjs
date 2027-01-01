import test from 'node:test'
import assert from 'node:assert/strict'
import {FACES,home,list,play} from '../cube.mjs'
import {LiveTint} from '../vision/live-tint.mjs'
import {FaceBurst,faceReference} from '../vision/face-burst.mjs'
import {rectify,frames} from '../vision/evidence.mjs'
import {MultiLight} from '../vision/multi-light.mjs'
import {StickerMemory} from '../vision/sticker-memory.mjs'
import {FollowColours} from '../vision/follow-colours.mjs'
import {TurnTracker} from '../vision/turns.mjs'
import {I,transpose,permutation} from '../../src/adapters/puzzles/333/review/view-math.js'
import {moves} from '../vision/recovery.mjs'

const paper={U:[235,239,229],F:[22,176,43],B:[12,73,205],D:[243,217,13],R:[164,17,26],L:[237,85,16]}
const state=play(home,list("L2 B R F2 R' D U F L2 D L' B U2"))
const point=(face,i=0,rgb=paper[face],prob=.985)=>({
  i,rgb,w:.95,d:.05,p:[...FACES].map(x=>x===face?prob:x===({R:'L',L:'R'}[face])?1-prob:0)
})
const make=(s,t,view,except={})=>{
  const r=view?transpose(view.rows):I
  return {t,r,points:Array.from(s,(_,i)=>{
    const k=view?view.ids[i]:i
    return except[k]?{...except[k],i}:point(s[k],i)
  })}
}
const miss={...point('R',0,[206,28,11]),w:.95}
const read=(h,f)=>h.apply(f,f.points)
const correct=p=>p.p[4]>p.p[1]
test('A brightness-only calibration takes precedence and clears both histories',()=>{
  const ref=Array(6).fill(null)
  ref.relative={levels:Array(6).fill(null),red:{h:.01,l:Math.log(145)},orange:{h:.02,l:Math.log(225)},light:true,hue:false}
  const frame={t:.24,r:I,points:[point('R',21,[224,10,9],.975)]}
  const base=rectify(frame,ref)
  assert(correct(base[0]))
  for(const k of [1,2,3]){
    const reader=new FollowColours({multiLight:!!(k&1),stickerMemory:!!(k&2)})
    reader.read(make(state,0))
    for(const stage of [reader.light,reader.memory].filter(Boolean)){
      assert.equal(stage.last,0)
      stage.apply=()=>assert.fail('unexpected override')
    }
    assert.deepEqual(reader.read(frame,ref),base)
    for(const stage of [reader.light,reader.memory].filter(Boolean))assert.equal(stage.last,-Infinity)
  }
})
test('The two corrections read the same probabilities and each sticker is adjusted once',()=>{
  const p=[point('R',0),point('L',1),point('R',2),point('F',3)]
  const saved=structuredClone(p)
  const light=[point('L',0,paper.L,.91),p[1],point('L',2,paper.L,.95),p[3]]
  const memory=[p[0],point('R',1),point('L',2,paper.L,.71),p[3]]
  const reader=new FollowColours()
  reader.tint.apply=()=>p
  reader.light.apply=(f,ref,q)=>{assert.equal(q,p);return light}
  reader.memory.apply=(f,q)=>{assert.equal(q,p);return memory}
  const votes=reader.read({points:p,t:0,r:I})
  assert.deepEqual(votes,[light[0],memory[1],light[2],p[3]])
  assert.deepEqual(p,saved)
})
function ready(h,s=state){
  for(const t of [0,.085,.170])read(h,make(s,t))
}
test('A five-second scan keeps multiple illuminated readings without carrying images to practice',()=>{
  const shots=[],grid=Array.from({length:16},(_,i)=>[i%4/4,Math.floor(i/4)/4])
  for(const f of FACES){
    const b=new FaceBurst()
    for(let k=0;k<40;k++){
      const d=1-.18*(k%10)/10
      const cells=Array.from({length:9},(_,j)=>point(f,j,paper[f].map(v=>Math.round(v*d))))
      b.add({grid,cells,normal:[.02*k/40,0,.99],quality:9,photo:{image:1}},120*k)
    }
    const q=b.finish(4770,shots).shot
    assert(q)
    assert(q.lightingRows.length>8&&q.lightingRows.length<=40)
    assert(q.lightingRows.every(r=>!r.grid&&!r.photo))
    shots.push(q)
    b.add(null,4790)
    assert.equal(b.lightingRows.length,0)
  }
  assert(!faceReference(shots).lighting)
  for(const shot of shots)shot.confirmed=true
  const ref=faceReference(shots)
  assert.deepEqual(ref.lighting.map(a=>a.length),[72,72])
  assert(ref.lighting[0][0].l<ref.lighting[0].at(-1).l)
  const old=structuredClone(shots)
  for(const s of shots)s.colors=s.colors.replaceAll('R','L')
  assert(!faceReference(shots).lighting)
  assert(faceReference(old).lighting)
})
test('Conditional brightness evidence can rescue a saturated red prediction. No vote is borrowed from a single class',()=>{
  const group=(n,lo)=>Array.from({length:8},(_,j)=>({n,h:.01,l:Math.log(lo+j-3)}))
  const face=[0,0,1],tilt=[.77,0,.64]
  const lighting=[group(face,171).concat(group(tilt,108)),group(face,235).concat(group(tilt,165))]
  const raw=point('R',21,[227,10,7],.99)
  const f={r:I,t:0,points:[raw,point('U',22)]}
  const original=structuredClone(f)
  const light=new MultiLight()
  const result=light.apply(f,{lighting},f.points)
  assert(correct(result[0]))
  assert.deepEqual(f,original)
  assert.equal(result[1],f.points[1])
  const slanted={r:[.64,0,.77,0,1,0,-.77,0,.64],t:.1,points:[point('R',21,[163,9,6],.99)]}
  assert(correct(light.apply(slanted,{lighting},slanted.points)[0]))
  const ambiguous=[lighting[0],[]]
  assert.equal(light.apply(f,{lighting:ambiguous},f.points),f.points)
  const shade={...f,points:[{...raw,borrowed:true}],t:.2}
  assert.equal(light.apply(shade,{lighting},shade.points),shade.points)
})
test('The other two visible centres locate a warm centre even when it was predicted red. One alone cannot anchor it',()=>{
  const r=[.707,0,.707,.408,.816,-.408,-.577,.577,.577]
  const light=new MultiLight(),f={t:0,r,points:[point('U',4),point('F',22),point('R',40)]}
  light.apply(f,null,f.points)
  assert.deepEqual(light.recent.map(q=>q.length),[0,1])
  light.clear()
  const noAnchor={...f,points:f.points.slice(1)}
  light.apply(noAnchor,null,noAnchor.points)
  assert.deepEqual(light.recent.map(q=>q.length),[0,0])
})
test('Physical identity survives every relabelling of the anonymous pose axes',()=>{
  const at=state.indexOf('L')
  for(const v of frames){
    const h=new StickerMemory()
    ready(h)
    const f=make(state,.26,v,{[at]:miss}),k=v.ids.indexOf(at)
    assert(correct(read(h,f)[k]))
    assert(!correct(f.points[k]))
  }
})
test('An orange sticker follows the estimated permutation, never its former image or slot',()=>{
  let changed=0,anti=0
  for(const move of moves){
    const u=permutation(move),next=play(state,[move])
    const at=Array.from(u.keys()).find(j=>state[j]==='R'&&next[j]==='L')
    const other=Array.from(u.keys()).find(j=>state[j]==='L'&&next[j]==='R')
    const h=new StickerMemory()
    ready(h)
    const f=make(next,.26,null,{[at]:miss})
    const a=read(h,f)
    if(at!==undefined){assert(correct(a[at]),move);changed++}
    if(other!==undefined){assert(!correct(a[other]),move);anti++}
  }
  assert(changed>=5&&anti>=5)
})
test('Earlier correction cannot feed itself, and an ambiguous or stale scene must break the link',()=>{
  const k=state.indexOf('L')
  for(const t of [.16,.70]){
    const h=new StickerMemory();ready(h)
    assert(!correct(read(h,make(state,t,null,{[k]:miss}))[k]))
  }
  const h=new StickerMemory();ready(h)
  assert(correct(read(h,make(state,.26,null,{[k]:miss}))[k]))
  assert(!correct(read(h,make(state,.35,null,{[k]:miss}))[k]))
  const f=make(state,.45,null,{[k]:miss})
  f.points=[f.points[k]]
  assert(!correct(read(h,f)[0]))
  const tracker=new TurnTracker(state)
  ready(tracker.colours.memory)
  tracker.gap()
  assert(!tracker.colours.memory.r)
})
test('Control reader is byte-equivalent to the frozen colour stages. Only warm mass may change',()=>{
  const base=new FollowColours({multiLight:false,stickerMemory:false}),tint=new LiveTint(),both=new FollowColours()
  const ref=Object.assign(Array(6).fill(null),{warm:[-.04,.30]})
  for(let j=0;j<12;j++){
    const f=make(state,j*.09,null,j===8?{[state.indexOf('L')]:miss}:{})
    const actual=base.read(f,ref),trial=both.read(f,ref)
    assert.deepEqual(actual,tint.apply(f,ref,rectify(f,ref)))
    for(const [i,c] of actual.entries()){
      const z=trial[i]
      for(const k of [0,2,3,5])assert.equal(c.p[k],z.p[k])
      assert(Math.abs(c.p[1]+c.p[4]-z.p[1]-z.p[4])<1e-12)
      assert.equal(c.w,z.w)
    }
  }
})
