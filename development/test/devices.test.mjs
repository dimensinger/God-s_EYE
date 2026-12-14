import test from 'node:test'
import assert from 'node:assert/strict'
import {cameras,remoteCamera,cameraRegistry,closeStream} from '../src/core/cameras.js'
import {selectPlatform,queueLimit,compatibility} from '../src/core/platform.js'
import builtins from '../src/generated/cameras.js'
import {Network} from '../src/adapters/puzzles/333/network.js'
import {Compute} from '../src/core/compute.js'
import {decoderAssets} from '../src/core/decoder-client.js'

const device=(label,id=label)=>({kind:'videoinput',label,deviceId:id})
const dji=device('DJI Pocket 3','dji-secret')
function fakeStream(label='USB webcam',id=dji.deviceId){
  const track={label,readyState:'live',getSettings:()=>({deviceId:id}),stop(){this.readyState='ended'}}
  return {getVideoTracks:()=>[track],getTracks:()=>[track]}
}
const spec='1280x720x60'
test('有线默认过滤远程和虚拟来源，按明确选择、内置、大疆、采集卡优先',()=>{
  const list=[device('unknown'),device('OBS virtual'),device('iPhone'),device('USB webcam'),dji,device('Surface Camera Front'),{kind:'audioinput'}]
  const picked=cameras.choose(list)
  assert.equal(picked.cameras.length,4)
  assert.equal(picked.chosen,list[5])
  assert.equal(picked.external,dji)
  assert.equal(cameras.choose(list,'unknown').chosen,list[0])
  assert.equal(cameras.identify(list[0]).meta.id,'generic')
  assert(cameras.formats(dji).some(([v])=>v==='1280x720x50'))
  assert(!cameras.formats(list[0]).some(([v])=>v==='1280x720x50'))
  assert(remoteCamera('连续互通相机'))
})
test('只有相机规格冲突允许降级，始终保持无声且锁定原设备',async()=>{
  const calls=[]
  const media={async getUserMedia(c){
    calls.push(c)
    if(calls.length===1)throw new DOMException('不支持','OverconstrainedError')
    return fakeStream()
  }}
  const result=await cameras.open({media,device:dji,spec})
  assert.equal(result.attempts,2)
  assert.deepEqual(calls.map(c=>c.video.deviceId),[{exact:dji.deviceId},{exact:dji.deviceId}])
  assert.deepEqual(calls.map(c=>c.audio),[false,false])
  assert.equal(calls[0].video.frameRate.exact,60)
  assert.equal(calls[1].video.frameRate.ideal,60)
  for(const error of ['NotAllowedError','NotReadableError','NotFoundError']){
    let count=0
    const broken={async getUserMedia(){count++;throw new DOMException('fail',error)}}
    await assert.rejects(cameras.open({device:dji,media:broken,spec}),{name:error})
    assert.equal(count,1)
  }
})
test('关闭请求、设备换接、未经允许的相机或音轨均立即释放',async()=>{
  for(const kind of ['cancel','mismatch','remote','sound']){
    const stream=fakeStream(kind==='remote'?'OBS Virtual':'USB',kind==='mismatch'?'other':dji.deviceId)
    if(kind==='sound')stream.getTracks=()=>[...stream.getVideoTracks(),{stop(){}}]
    let live=true
    const media={async getUserMedia(){live=kind!=='cancel';return stream}}
    await assert.rejects(cameras.open({media,spec,device:dji,active:()=>live}))
    assert.equal(stream.getVideoTracks()[0].readyState,'ended')
  }
})
test('自定义相机模块可以补充规格并替换驱动，不能向默认路径偷偷加音轨',async()=>{
  const extra={meta:{id:'capture',priority:200},impl:{
    matches:({label})=>label==='pro',source:'external',formats:['1024x768x60'],
    constraints:()=>[{deviceId:{exact:'unwanted'},width:1024,height:768}],
    async open({getStream}){return getStream()}
  }}
  const registry=cameraRegistry([extra,...builtins])
  const d=device('pro','selected')
  assert.equal(registry.identify(d).meta.id,'capture')
  const media={async getUserMedia(c){
    assert.equal(c.video.deviceId.exact,'selected')
    assert.equal(c.audio,false)
    return fakeStream('pro','selected')
  }}
  assert.equal((await registry.open({device:d,media,spec:'1024x768x60'})).driver,'capture')
})
test('平台选择、录像队列上限、设备信息白名单',()=>{
  const mac=selectPlatform({navigator:{platform:'MacIntel'}})
  const pc=selectPlatform({navigator:{platform:'Win32'}})
  assert.equal(mac.id,'macos')
  assert.equal(mac.encoders[0][1],'prefer-software')
  assert.equal(pc.encoders[0][1],'no-preference')
  assert.equal(queueLimit(1920,1080,30,mac),20)
  assert.equal(queueLimit(3840,2160,60,pc),5)
  const report=compatibility({connected:true,deviceId:'secret',label:'secret',driver:'uvc',video:{videoWidth:1920,videoHeight:1080}},{provider:'wasm',adapter:'secret'},pc)
  assert(!JSON.stringify(report).includes('secret'))
  assert.equal(report.input.width,1920)
  assert.equal(report.input.previewFPS,null)
})
const fakeAssets={async bytes(name){return Uint8Array.of(name.length)}}
test('设备缺失、显式 CPU、模型预热失败、未知设备均可回退',async()=>{
  for(const mode of ['missing','forced','warmup','removed']){
    let released=0,gpuRequests=0
    const selected=[]
    const navigator={gpu:{async requestAdapter(){
      gpuRequests++
      return mode==='missing'?null:{info:{vendor:'fixture'}}
    }}}
    const onnx=provider=>({
      open(){
        selected.push(provider)
        return {async run({rgb}){
          assert.equal(rgb.dims[1],3)
          return {pred:{data:new Float32Array(provider==='webgpu'?1:rgb.dims[0]*29*48*48)}}
        },release:()=>{released++}}
      }
    })
    const net=new Network(fakeAssets,{navigator,onnx})
    await net.start(mode==='forced'?'wasm':mode==='removed'?'nonexistent':'auto')
    assert.equal(net.describe().provider,'wasm')
    assert.equal(net.batch(true),2)
    assert.equal(gpuRequests,['forced','removed'].includes(mode)?0:1)
    assert.equal(released,mode==='warmup'?1:0)
    assert.equal(selected.at(-1),'wasm')
    await assert.rejects(net.open('D'))
    await net.compute.release()
  }
})
test('自定义计算模块可以完全替换 ORT，输入保持 RGB、NCHW、[-1,1]',async()=>{
  const area=192*192
  let sample
  const adapter={meta:{id:'sample',label:'Sample'},impl:{
    batch:{file:6,live:3},
    async create(){return {open:()=>({run:({rgb})=>{
      sample=rgb
      return {pred:{data:new Float32Array(rgb.dims[0]*29*48*48)}}
    }})}}
  }}
  const net=new Network(fakeAssets,{adapters:[adapter],onnx:()=>assert.fail('ORT must stay dormant')})
  await net.start('auto')
  const frame=new Uint8Array(4*area);frame.set([0,128,255,60])
  await net.run('A',[frame,frame])
  assert.equal(net.describe().provider,'sample')
  assert.deepEqual(sample.dims,[2,3,192,192])
  assert.equal(sample.data[0],-1);assert.equal(sample.data[2*area],1)
  assert(Math.abs(sample.data[area]-1/255)<1e-6)
  assert.equal(net.batch(true),3);assert.equal(net.batch(false),6)
  await assert.rejects(net.run('A',[new Uint8Array(8)]))
})
test('移除不存在的计算模块、全部失败及插件资源隔离',async()=>{
  const bad=new Compute(fakeAssets,{adapters:[{meta:{id:'wasm',label:'CPU'},impl:{create:()=>{throw Error('unsupported')}}}]})
  await assert.rejects(bad.start('auto'),/CPU.*unsupported/)
  const input={'A.onnx':1,'bank.dat':1,'runtime.mjs':1,'decoders/one/x':1,'decoders/two/x':1,'compute/test/q':1}
  assert.deepEqual(Object.keys(decoderAssets(input,'one')),['runtime.mjs','decoders/one/x','compute/test/q'])
})

test('独立视频入口无需系统摄像头。断开和连接竞态只释放一次专用句柄',async()=>{
  let calls=0,closed=0,active=true
  const adapter={meta:{id:'sdk',label:'SDK'},impl:{source:'computer',
    ports:[{id:'a',label:'新设备'}],
    async open({request}){
      calls++
      assert.equal(request.device.port,'a')
      if(calls===2)active=false
      return {stream:fakeStream('local','unrelated'),close(){closed++}}
    }
  }}
  const manager=cameraRegistry([adapter,...builtins])
  const {chosen}=manager.choose([])
  assert.equal(calls,0)
  const options={device:chosen,active:()=>active,spec}
  const {stream,deviceId}=await manager.open(options)
  assert.equal(deviceId,'adapter:sdk:a')
  closeStream(stream);closeStream(stream)
  assert.equal(closed,1)
  await assert.rejects(manager.open(options),/过期/)
  assert.equal(closed,2)
})
