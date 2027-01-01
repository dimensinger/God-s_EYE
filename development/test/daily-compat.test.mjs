import test from 'node:test'
import assert from 'node:assert/strict'
import {hevcParameters,ffv1Parameters,selectDecoder} from '../src/capture/hevc.js'

const track={codedWidth:1280,codedHeight:720,codec:'hevc',canDecode:async()=>false}
const local={entries:{'hevc.wasm':{}}}

test('prefer a working browser decoder and never route an unrelated codec through HEVC',async()=>{
  assert.equal(await selectDecoder({...track,canDecode:async()=>true},null),'native')
  await assert.rejects(selectDecoder(null,local),/未找到/)
  await assert.rejects(selectDecoder({...track,codec:'av1'},local),/不支持/)
  await assert.rejects(selectDecoder(track,{entries:{}}),/不支持/)
})

test('offline loader needs VideoFrame but not native HEVC support',async t=>{
  const descriptor=Object.getOwnPropertyDescriptor(globalThis,'VideoFrame')
  t.after(()=>{if(descriptor)Object.defineProperty(globalThis,'VideoFrame',descriptor);else delete globalThis.VideoFrame})
  globalThis.VideoFrame=function VideoFrame(){}
  assert.equal(await selectDecoder(track,local),'hevc')
  const mkv={...track,codec:null,internalCodecId:'V_FFV1'}
  assert.equal(await selectDecoder(mkv,{entries:{'ffv1.wasm':{}}}),'ffv1')
  await assert.rejects(selectDecoder(mkv,local),/不支持/)
  assert.equal(await selectDecoder({...track,canDecode:async()=>{throw Error('device')}},local),'hevc')
  globalThis.VideoFrame=undefined
  await assert.rejects(selectDecoder(track,local),/不支持/)
})

test('FFV1 requires a configuration record on its own track',()=>{
  const description=new Uint8Array(84).fill(4).subarray(31,73)
  const mkv={...track,codec:null,internalCodecId:'V_FFV1',_backing:{internalTrack:{codecPrivate:description}}}
  assert.deepEqual(ffv1Parameters(mkv,null).head,description)
  assert.deepEqual(ffv1Parameters({...mkv,_backing:null},{description}).head,description)
  assert.throws(()=>ffv1Parameters({...mkv,_backing:null},null),/FFV1/)
  assert.throws(()=>ffv1Parameters({...mkv,internalCodecId:'V_OTHER'},null),/FFV1/)
  assert.throws(()=>ffv1Parameters(mkv,{description:new Uint8Array(1048577)}),/FFV1/)
})

test('read the hvcC view, without copying padding or the rest of the demux buffer',()=>{
  const data=new Uint8Array(512).fill(3)
  data[100]=1
  const {head,width,height}=hevcParameters(track,{description:new DataView(data.buffer,100,32)})
  assert.equal(width,1280);assert.equal(height,720)
  assert.deepEqual(head,data.subarray(100,132))
  assert.deepEqual(hevcParameters(track,{description:head.slice().buffer}).head,head)
})

test('reject invalid image geometry and bad headers before handing bytes to the decoder',()=>{
  for(const codedWidth of [0,NaN,-2,1.5,719,10000])assert.throws(()=>hevcParameters({...track,codedWidth},{}),/偶数/)
  assert.throws(()=>hevcParameters({...track,codedWidth:4096,codedHeight:2200},{}),/偶数/)
  for(const description of [null,new Uint8Array(22),new Uint8Array(1048577),new Uint8Array(32)])
    assert.throws(()=>hevcParameters(track,{description}),/HEVC|hvcC/)
})
