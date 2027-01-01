import assert from 'node:assert/strict'
import {test} from 'node:test'
import {ActiveTracker,choosePadding,probeFrames,colourActivity,needsActive} from '../src/adapters/puzzles/333/vision/active-track.js'

test('a solved pass, unsolved stop verdict, or reliable observations prevent further tracking',()=>{
  const weak={summary:[20,4,.42]},reliable={summary:[20,14,.03]}
  assert.equal(needsActive([weak,{}]),true)
  assert.equal(needsActive([weak,{ok:true}]),false)
  assert.equal(needsActive([weak,{stopCheck:{status:'unsolved'}}]),false)
  assert.equal(needsActive([weak,reliable,weak]),false)
})
test('background, common exposure changes and grey moving captions carry no motion vote',()=>{
  const v=Uint8Array.of(0,0,255,255,30,160,235,255,0,0,0,255,255,0,0,255)
  const w=Uint8Array.of(0,0,255,255,50,180,255,255,250,250,250,255,0,0,255,255)
  const b=colourActivity(v)
  assert(!b.some(Boolean))
  assert.equal(colourActivity(w,v,b),b)
  assert(!b.slice(0,9).some(Boolean))
  assert.deepEqual([...b.slice(9)],[255,0,0])
  assert(!colourActivity(w,v.subarray(4),b).some(Boolean))
})
test('probe frames are ordered, unique and bounded on all valid clip lengths',()=>{
  for(let n=1;n<=7200;n+=n<12?1:103){
    const v=[...probeFrames(n)]
    assert.equal(v.length,Math.min(n,8))
    assert(v.every((i,j)=>Number.isInteger(i)&&i>=0&&i<n&&(!j||i>v[j-1])))
  }
})
test('only the measured grid and point counts determine the crop size',()=>{
  const engine={grid:r=>r.grid}
  const empty={matrix:new Float32Array(0)}
  const detected={matrix:new Float32Array(22),grid:Float32Array.of(0,0,1,0,0,0)}
  detected.matrix[0]=1;detected.matrix[21]=1
  assert(!choosePadding(engine,[empty,empty,empty]).viable)
  const p=choosePadding(engine,[empty,detected,empty,empty,detected,empty])
  assert(p.viable)
  assert.equal(p.pad,1.44);assert.equal(p.frames,2)
  assert.throws(()=>choosePadding(engine,[empty]))
})
test('probing uses RGB unmodified and restores cursor and scale, even on failure',()=>{
  const fake=Object.create(ActiveTracker.prototype)
  Object.assign(fake,{scale:{pad:2},i:3,times:[0,.1],boxes:[null,[8,8,7]],tw:16,th:16,frames:[],
    ctx:{fillRect(){},getImageData:()=>({data:Uint8Array.of(240,40,60,255)})}})
  const image={displayWidth:16,displayHeight:16,draw(){}}
  const frames=fake.samples(1,image,.1)
  assert.equal(frames.length,3)
  assert(frames.every(a=>a.rgba[0]===240&&a.rgba[1]===40&&a.rgba[2]===60))
  assert(frames[0].roi.w<frames[1].roi.w&&frames[1].roi.w<frames[2].roi.w)
  assert.throws(()=>fake.samples(1,image,.3))
  assert.throws(()=>fake.samples(1,{...image,draw(){throw Error('draw')}},.1))
  assert.equal(fake.i,3);assert.equal(fake.scale.pad,2);assert.equal(fake.frames.length,0)
})
