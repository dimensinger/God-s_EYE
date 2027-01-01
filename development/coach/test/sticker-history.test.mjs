import test from 'node:test'
import assert from 'node:assert/strict'
import {LiveColours} from '../vision/lighting.mjs'
import {LiveTint} from '../vision/live-tint.mjs'
import {TurnTracker} from '../vision/turns.mjs'
import {home} from '../cube.mjs'

const red=[175,21,23],orange=[178,59,23],washed=[255,172,136]
const warm=(rgb=red,prob=.98)=>({rgb,p:[0,prob,0,0,1-prob,0],w:.95,d:.07})
const tile=(i,x,rgb=red,pr=.98,n=[0,0,1])=>{
  const point={i,...warm(rgb,pr)}
  return {point,x,y:1,size:1,n,p:point.p,w:point.w,rgb,glare:0,risk:0}
}
const history=()=>{
  const h=new LiveColours()
  for(const t of [0,.06])h.apply([tile(0,0),tile(1,1),tile(2,2),tile(4,4)],t)
  return h
}
test('One stationary sticker can borrow clean colour while its neighbours turn or disappear',()=>{
  const h=history()
  const fixed=tile(6,.09,washed),turned=tile(2,2,washed,.02),newPoint=tile(4,3,washed)
  h.apply([fixed,turned,newPoint],.12)
  assert.deepEqual(fixed.point.rgb,red)
  assert.equal(fixed.point.borrowed,true)
  assert(fixed.point.w<.95)
  assert.equal(turned.point.w,.95)
  assert.deepEqual(turned.point.rgb,washed)
  assert.deepEqual(newPoint.point.rgb,washed)
  assert.deepEqual(h.history.at(-1).items[0].rgb,washed)
  assert.equal(h.history.at(-1).items[0].w,.95)
})
test('A shared nearest neighbour, different cubie kind, tilted face or clock reset breaks a sticker track',()=>{
  for(const [t,items] of [
    [.12,[tile(0,.04,washed),tile(2,-.05,washed)]],
    [.12,[tile(1,.03,washed)]],
    [.12,[tile(0,.03,washed,.96,[.5,0,Math.sqrt(.75)])]],
    [.06,[tile(0,.03,washed)]],
    [.26,[tile(0,.03,washed)]]
  ]){
    const h=history()
    h.apply(items,t)
    for(const v of items)assert.deepEqual(v.point.rgb,washed)
  }
})
test('Only a continuous sequence of clean observations supports the local correction',()=>{
  const h=history()
  h.apply([tile(1,1)],.12)
  const incoming=tile(0,.03,washed)
  h.apply([incoming],.18)
  assert.deepEqual(incoming.point.rgb,washed)
  h.apply([],.21)
  assert.equal(h.history.length,0)
})
const ref={warm:[.03,.38]}
function feed(tint,n=7,both=true,palette=ref){
  for(let j=0;j<n;j++){
    const points=both?[warm(),warm(orange,.05)]:[warm(),warm([175,25,20])]
    tint.apply({t:j/15,points},palette,points.slice())
  }
}
function read(tint,raw=warm(orange,.75),t=.5,palette=ref,calibrated=raw){
  return tint.apply({t,points:[raw]},palette,[calibrated])[0]
}
test('A stable bias can be corrected before ranking without feeding corrected scores back',()=>{
  const tint=new LiveTint()
  feed(tint)
  const p=warm(orange,.75)
  const output=read(tint,p)
  assert(output.p[4]>output.p[1])
  assert.equal(p.p[1],.75)
  assert.equal(tint.rows.at(-1).orange,.25)
  assert.equal(output.p[1]+output.p[4],1)
  const q={...p,p:[.03,.69,.02,.01,.21,.04]}
  const after=read(tint,q,.53)
  for(const i of [0,2,3,5])assert.equal(after.p[i],q.p[i])
  assert(Math.abs(after.p[1]+after.p[4]-.9)<1e-12)
})
test('Current, repeated or borrowed samples cannot create their own supporting history',()=>{
  const h=new LiveTint()
  const points=Array.from({length:18},(_,i)=>i%2?warm():warm(orange,.02))
  for(const t of [0,0,.01]){
    h.apply({t,points},ref,points.slice())
  }
  const q=warm(orange,.65)
  assert.equal(read(h,q),q)
  const count=h.rows.length
  const borrowed={...q,borrowed:true}
  assert.equal(read(h,borrowed,.59),borrowed)
  assert.equal(h.rows.length,count)
})
test('Do not split a single hue, transfer between exposure levels, or override strong agreement',()=>{
  const a=new LiveTint(),b=new LiveTint()
  feed(a,7,false);feed(b)
  const p=warm(orange,.72),dark=warm([87,30,12],.72),strong=warm(orange,.98)
  assert.equal(read(a,p),p)
  assert.equal(read(b,dark),dark)
  assert.equal(read(b,strong,.56,ref,p),p)
  const white={...warm([244,245,242]),p:[.66,.23,.01,0,.1,0]}
  assert.equal(read(b,white,.63),white)
  assert.equal(read(b,p,2),p)
})
test('A camera gap or a new session discards the previous red and orange observations',()=>{
  const track=new TurnTracker(home)
  feed(track.tint)
  assert(track.tint.rows.length>0)
  track.gap()
  assert.equal(track.tint.rows.length,0)
  assert.equal(new TurnTracker(home).tint.rows.length,0)
})

test('The tracker uses only earlier colour evidence, retains it over turns, and bounds storage',()=>{
  const track=new TurnTracker(home,{reference:ref})
  // Feed actual frames through read(). Each usable frame can contribute at
  // most its own raw observations. Retrying the same time cannot add votes.
  const frame=t=>({t,r:[1,0,0,0,1,0,0,0,1],
    points:Array.from({length:9},(_,i)=>({...warm(i%2?red:orange,i%2?.97:.03),i}))})
  track.read(frame(.01))
  assert.equal(track.tint.rows.length,9)
  track.read(frame(.01))
  assert.equal(track.tint.rows.length,9)
  track.setState(home)
  assert.equal(track.tint.rows.length,9)
  const tint=track.tint
  for(let i=1;i<360;i++){
    const f=frame(i/15)
    tint.apply(f,ref,f.points.slice())
    assert(tint.rows.length<=768)
  }
  assert(tint.rows.length>0&&tint.rows[0].time>11)
  for(let i=24;i<38;i++)tint.apply({t:i,points:[]},ref,[])
  assert.equal(tint.rows.length,0)
})

test('Without calibration only distinct and independently supported red and orange histories can vote',()=>{
  const h=new LiveTint()
  feed(h,7,true,null)
  const supported=read(h,warm(orange,.75),.5,null)
  assert(supported.p[4]>supported.p[1])
  const onlyRed=new LiveTint()
  for(let j=0;j<7;j++){
    const points=[warm(),warm(orange,.98)]
    onlyRed.apply({t:j/15,points},null,points.slice())
  }
  const uncertain=warm(orange,.72)
  assert.equal(read(onlyRed,uncertain,.5,null),uncertain)
})

test('A brightness-only calibration wins even over a strong history and an older centre pair',()=>{
  const raw=warm(red,.99),fromBrightness=warm(red,.18)
  for(const centres of [null,ref.warm]){
    const h=new LiveTint()
    const byLight={warm:centres,relative:{reviewed:true,hue:false,light:true}}
    feed(h)
    // The same input would lose orange to the historical hue estimate.
    assert(read(h,raw,.5,ref,fromBrightness).p[1]>.5)
    assert(h.cache.size>0&&h.rows.length>0)
    assert.equal(read(h,raw,.51,byLight,fromBrightness),fromBrightness)
    assert.equal(h.cache.size,0)
    assert.equal(h.rows.length,0)
    // Samples from a brightness-only period must not vote after a handoff.
    feed(h,7,true,byLight)
    assert.equal(h.rows.length,0)
    assert.equal(read(h,raw,.6,ref,fromBrightness),fromBrightness)
  }
})

test('Hue history remains active when the six faces separate by hue, with or without brightness',()=>{
  for(const light of [false,true]){
    const h=new LiveTint()
    const byHue={relative:{reviewed:true,hue:true,light,red:{h:.03},orange:{h:.38}}}
    feed(h,7,true,byHue)
    const p=read(h,warm(orange,.75),.5,byHue)
    assert(p.p[4]>p.p[1])
  }
})
