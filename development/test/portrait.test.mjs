import test from 'node:test'
import assert from 'node:assert/strict'
import {openBest,occupied} from '../src/core/camera-auto.js'
import {choiceOf,remember} from '../src/capture/camera-choice.js'
import {cameras} from '../src/core/cameras.js'

const mac={kind:'videoinput',label:'MacBook Pro Camera',deviceId:'m'}
test('内置相机多出方和竖的规格，只用相机自己的画面，不许裁出来',()=>{
  const usb={...mac,label:'USB webcam'},specs=d=>cameras.formats(d).map(([v])=>v)
  for(const s of ['1080x1920x30','1552x1552x30','1328x1760x30']){assert(specs(mac).includes(s));assert(!specs(usb).includes(s))}
  assert(cameras.formats(mac).some(([,t])=>/竖画面/.test(t)))
})
// 一台假相机：native 为它自己有的规格，held 为别人正在用的规格，cheat 时拿横画面裁一条冒充。
function fakeCamera({label='USB webcam',native=[],held=null,frees=99,cheat=false}){
  const calls=[],id='c',device={kind:'videoinput',label,deviceId:id},sizes=native.map(s=>s.split('x').map(Number))
  const caps={width:{max:Math.max(...sizes.map(s=>s[0]))},height:{max:Math.max(...sizes.map(s=>s[1]))}}
  return {device,calls,media:{enumerateDevices:async()=>[{...device,getCapabilities:()=>caps}],async getUserMedia({video:v}){
    const exact=v.width.exact,name=(exact||v.width.ideal)+'x'+(exact?v.height.exact:v.height.ideal);calls.push(name)
    if(exact)assert.deepEqual(v.resizeMode,{exact:'none'})
    const busy=held&&calls.length<=frees
    if(exact&&(busy?held!==name:!native.includes(name))&&!cheat)throw new DOMException('','OverconstrainedError')
    const [width,height]=(cheat?'1920x1080':name).split('x').map(Number)
    const track={label,readyState:'live',getSettings:()=>({deviceId:id,width,height}),stop(){this.readyState='ended'}}
    return {getVideoTracks:()=>[track],getTracks:()=>[track]}
  }}}
}
const auto=async c=>(await openBest({cameras,media:c.media,device:c.device})).requested
test('默认画面：先竖，再 4:3 或方，最后 16:9，都以真能开的为准',async()=>{
  const wide=['1920x1080','1280x720','640x480']
  assert.deepEqual(await auto(fakeCamera({label:'MacBook Pro Camera',native:[...wide,'1760x1328','1552x1552','1328x1760','1080x1920']})),'1080x1920x30')
  assert.deepEqual(await auto(fakeCamera({native:[...wide,'720x1280','1280x960']})),'720x1280x30')
  assert.deepEqual(await auto(fakeCamera({native:[...wide,'1600x1200','1280x960']})),'1600x1200x30')
  assert.deepEqual(await auto(fakeCamera({native:[...wide,'1552x1552','1280x960']})),'1552x1552x30')
  assert.deepEqual(await auto(fakeCamera({native:wide})),'1920x1080x30')
  // 4K 相机的高度也超过 1920，但没有竖画面。
  assert.deepEqual(await auto(fakeCamera({native:[...wide,'3840x2160']})),'1920x1080x30')
  // 浏览器给了个尺寸不对的，不算数。
  assert.deepEqual(await auto(fakeCamera({native:wide,cheat:true})),'1920x1080x30')
})
test('竖画面被占着：等一等再试，还不行就退回横画面',async()=>{
  const native=['1920x1080','1552x1552','1080x1920']
  assert.deepEqual(await auto(fakeCamera({native,held:'1920x1080'})),'1920x1080x30')
  assert.deepEqual(await auto(fakeCamera({native,held:'1920x1080',frees:9})),'1080x1920x30')
  const c=fakeCamera({native});assert.equal(await occupied(c.media,c.device,'1080x1920x30'),true)
  assert.equal(await occupied(c.media,c.device,'1920x1080x30'),false)
})
test('每台相机各记各的，不存相机名字',()=>{
  const data=new Map();globalThis.localStorage={getItem:k=>data.get(k)??null,setItem:(k,v)=>data.set(k,v)}
  try{
    remember('MacBook Pro Camera',{manual:'1080x1920x30'});remember('USB webcam',{manual:'1280x720x30'})
    assert.deepEqual(choiceOf('MacBook Pro Camera'),{manual:'1080x1920x30'});assert.equal(choiceOf('USB webcam').manual,'1280x720x30')
    remember('USB webcam',{manual:null});assert.equal(choiceOf('USB webcam').manual,null);assert.deepEqual(choiceOf('别的'),{})
    assert(!/MacBook|USB/.test([...data.values()].join()))
  }finally{delete globalThis.localStorage}
})
