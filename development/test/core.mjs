import {strict as assert} from 'node:assert'
import {blindTimeline} from '../src/adapters/puzzles/333/blind/bld-replay.js'
import * as c from '../src/adapters/puzzles/333/blind/bld-cube.js'
import {analyzeBlind,groupTitle,trustedPrefix} from '../src/adapters/puzzles/333/blind/bld-groups.js'
import {examples,example} from '../src/adapters/puzzles/333/blind/bld-examples.js'
import {manualPatch,stopVerdict} from '../src/adapters/puzzles/333/vision/stop-rule.js'
import {eligible} from '../src/station/trends.js'
import {parseBackup} from '../src/storage/archive.js'
import {checkStop} from '../src/adapters/puzzles/333/vision/stop.js'
import physics from '../src/vendor/min2phase.js'
import {wasm,fixture,search} from './observations.mjs'
const cfg=c.defaultScheme()
assert.equal(c.sticker(cfg.edgeBuffer),'UF');assert.equal(c.sticker(cfg.cornerBuffer),'UFR')
assert.equal(c.basis(cfg).colors.join(''),'DLFURB')
assert.equal(c.codeCells.edge.map(c.sticker).join(' '),'UB UR UF UL LU LF LD LB FU FR FD FL RU RB RD RF BU BL BD BR DF DR DB DL')
assert.equal(c.codeCells.corner.map(c.sticker).join(' '),'UBL UBR UFR UFL LUB LUF LDF LDB FUL FUR FDR FDL RUF RUB RDB RDF BUR BUL BDL BDR DFL DFR DBR DBL')
assert.throws(()=>c.validScheme({...cfg,front:'U'}))
assert.throws(()=>c.validScheme({...cfg,edgeBuffer:cfg.cornerBuffer}))
assert.throws(()=>c.validScheme({...cfg,edge:Array(24).fill('A')}))
const init=physics.fromScramble("R L2 B2 R U2 D2 L' F B R2 F L2 U'")
const variants=c.moves.slice(1)
for(const m of variants){
 const identity=c.turn(c.turn(c.identity,m),c.invert(m))
 assert.deepEqual(identity,c.identity)
 if(!'MES'.includes(m[0]))assert.equal(c.applyNormalized(init,m),physics.applyMove(init,m))
 else{
  const turns={"M":"R L'","E":"U D'","S":"B F'"}[m[0]].split(' ')
  let s=init
  for(let j=0;j<(m[1]==='2'?2:m[1]?3:1);j++)s=turns.reduce((p,r)=>physics.applyMove(p,r),s)
  assert.equal(c.applyNormalized(init,m),s)
 }
}
let rng=197382
const rand=n=>((rng=(Math.imul(1664525,rng)+1013904223)>>>0)%n)
const w=process.env.GE_SKIP_NATIVE==='1'?null:await wasm()
let count=0,exact=0,passes=0,stress=0,axes=0,wrong=[]
for(const top of c.faces)for(const front of c.faces){
 if(c.faces.indexOf(top)%3===c.faces.indexOf(front)%3)continue
 const scheme=c.validScheme({...cfg,top,front}),layout=c.basis(scheme)
 assert.equal(new Set(layout.map).size,54)
 const sample=example(scheme)
 assert.equal(sample.result.blind.chapters.length,5)
 assert.deepEqual(sample.result.blind.chapters.map(ch=>ch.kind),['edge','corner','flip','twist','parity'])
 assert.deepEqual(sample.result.blind.chapters.slice(0,2).map(groupTitle),['棱三循环 · U A','角三循环 · B P'])
 const fixed=Array.from({length:270},(_,j)=>({move:variants[j<27?j:rand(27)],ms:j*123}))
 const walk=c.walk(init,fixed,scheme,true),again=c.walk(init,walk.steps,scheme,false)
 assert.deepEqual(again.steps.map(x=>x.display),fixed.map(x=>x.move))
 let prev=init
 for(let i=0;i<fixed.length;i++){
   prev=c.applyNormalized(prev,walk.steps[i].move)
   assert.equal(c.toPhysical(again.frames[i+1],layout),prev)
   assert.deepEqual(walk.states[i+1],again.states[i+1])
   count++
 }
 if(w)for(const cut of [null,16]){
   const d=fixture(examples.join(' '),scheme,cut,4,100+axes,.34,'URF',.025)
   const out=search(w,d,!cut)
   const x=c.walk(d.initial,out.events||[],scheme)
   if(x.steps.map(x=>x.display).join(' ')===d.expected.join(' '))exact++
   if(x.final===d.x.final)passes++
   else wrong.push({top,front,cut})
   if(cut)assert.equal(out.method,'正向追踪')
   stress++
 }
 axes++
}
console.log('roundtrip moves',count,'orientations',axes,'synthetic grid trials',stress,'end state matches',passes,'exact moves',exact,wrong)
assert.equal(axes,24);assert.equal(count,6480);assert.equal(stress,w?48:0)
assert.equal(exact,stress);assert.equal(passes,stress)
for(const face of 'URFDLBMES'){
  for(const sign of ['',"'"]){
    const quarter=face+sign
    const events=[{move:face+'2',quarter,quarterGap:.09,ms:500},{move:"R",ms:900}]
    const once=c.walk(init,events,cfg,true)
    const again=c.walk(init,once.steps,cfg)
    assert.equal(again.steps[0].displayQuarter,quarter)
    const half=c.turn(again.states[0],quarter)
    assert.deepEqual(c.turn(half,quarter),again.states[1])
    const sample=blindTimeline(again.steps,[.5,.9])
    assert.deepEqual(sample(.41),[0,.5])
    assert.deepEqual(sample(.45,1),[1,0])
    assert.deepEqual(sample(.5),[1,0])
    assert.deepEqual(sample(.9),[2,0])
  }
}
const e=example(cfg)
for(let i=0;i<64;i++){
 const stopped=analyzeBlind(e.initial,e.result.events.slice(0,i),cfg)
 const target=e.result.blind.chapters.filter(ch=>ch.end<=i&&ch.gain>0).at(-1)?.end||0
 assert.equal(stopped.events.length,target)
 assert.equal(stopped.final,null)
 assert.equal(stopped.ok,false)
}
assert.throws(()=>analyzeBlind(e.initial,e.result.events.slice(0,-1),cfg,{complete:true}))
const revised=structuredClone(cfg)
revised.edge[20]='新'
revised.corner[1]='山'
const c1=analyzeBlind(e.initial,e.result.events,revised,{complete:true})
assert.deepEqual(c1.blind.chapters.slice(0,2).map(groupTitle),['棱三循环 · 新 A','角三循环 · 山 P'])
const swapped=analyzeBlind(e.initial,e.result.events,{...cfg,edgeBuffer:c.stickerIndex('DF')},{complete:true})
assert.equal(swapped.blind.chapters[0].from.slot,'DF')
const short=analyzeBlind(e.initial,e.result.events.map((v,i)=>({...v,frame:i})),cfg,{last:8})
assert.equal(short.events.length,4)
const r=example(cfg,true)
Object.assign(r,{demo:false,record_id:crypto.randomUUID(),stopped_at:Date.now(),stopCheck:{status:'unsolved',conflicts:6}})
const m={...r,...manualPatch(r)}
assert(!m.dnf&&m.manualStop)
const restored=(await parseBackup(JSON.stringify({version:1,records:[m]})))[0]
const old={...restored,...manualPatch(restored)}
assert(old.dnf&&!old.manualStop&&old.result.events.length===12)
const hidden=checkStop([1,1.05],[null,null],x=>x,{at:1,slack:160})
assert.equal(stopVerdict(hidden).status,'assumed')
assert(eligible({duration_ms:4321,stopCheck:hidden}))
assert.deepEqual(trustedPrefix(new Float32Array([10,0,0,0,0,0,1,0]),[0,.01,.4,.6]),{last:0,issue:'连续看不清魔方'})
assert.equal(stopVerdict({status:'unsolved'}).status,'unsolved')
assert.equal(stopVerdict({status:'unsolved'},true).status,'manual')
console.log('PASS 64 DNF cut positions, custom letters and buffers, automatic + manual stop, undo and restore')
