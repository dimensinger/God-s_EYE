import {say,sayPuzzle} from './i18n.js'
import {zh} from './stored-text.js'
import {nativePlan} from './camera-auto.js'
import builtins from '../generated/cameras.js'

// 分类只用标签和设备种类，不持久化文字、序列号或 deviceId。
export const remoteCamera=(label='')=>/iphone|ipad|continuity|desk view|虚拟|连续互通|桌上视角|virtual|\bobs\b|无线|wi[- ]?fi|wireless|droidcam|epoccam|手机相机/i.test(label)
const stops=new WeakMap()
export function closeStream(stream){
  if(!stream)return
  const dispose=stops.get(stream)
  stops.delete(stream)
  for(const track of stream.getTracks?.()??[])try{track.stop()}catch{}
  if(dispose)try{Promise.resolve(dispose()).catch(()=>{})}catch{}
}
const input=d=>Object.freeze({kind:d?.kind||'videoinput',label:d?.label||'',port:d?.port})
function specOf(spec){
  if(typeof spec!=='string'||!/^(\d{2,5})x(\d{2,5})x(\d{1,3})$/.test(spec))throw Error(zh('cam.badSpec'))
  const [width,height,fps]=spec.split('x').map(Number)
  if(width<16||height<16||width>16384||height>16384||fps<1||fps>480)throw Error(zh('cam.badSpec'))
  return {width,height,fps}
}
// 规格列表和「自动」后面用同一种叫法。
export function shapeName(width,height){
  const size=width===Math.round(height*16/9)||width===640&&height===480?height+'p':width+'×'+height
  return sayPuzzle(size)+(height>width?' '+say('camera.portrait'):height===width?' '+say('camera.square'):'')
}
export function cameraRegistry(adapters=builtins){
  const base=adapters.find(a=>a.meta.id==='generic')
  // 非 UVC 采集可声明固定入口。枚举阶段不调用驱动，只有用户点击连接时才请求权限。
  const ports=adapters.flatMap(({meta,impl})=>(impl.ports||[]).map(({id,label})=>{
    if(!/^[a-z0-9_-]{1,48}$/.test(id)||typeof label!=='string'||!label.trim()||
      remoteCamera(label)||typeof impl.open!=='function')throw Error(zh('cam.badPort',{id:meta.id}))
    return Object.freeze({kind:'videoinput',deviceId:'adapter:'+meta.id+':'+id,label,driver:meta.id,port:id})
  }))
  if(new Set(ports.map(p=>p.deviceId)).size!==ports.length)throw Error(zh('cam.dupPort'))
  function identify(d){
    if(ports.includes(d))return adapters.find(a=>a.meta.id===d.driver)
    if(remoteCamera(d?.label))return base
    return adapters.find(a=>a.impl.matches?.(input(d)))||base
  }
  function formats(d){
    const specs=new Set([...base.impl.formats,...(identify(d).impl.formats||[])])
    return Array.from(specs,s=>{
      const {width,height,fps}=specOf(s)
      return [s,shapeName(width,height)+' · '+fps+' FPS']
    })
  }
  function choose(list,requested,wired=true){
    const hardware=list.filter(d=>d.kind==='videoinput'&&d.deviceId&&(!wired||!remoteCamera(d.label)))
    const cameras=[...hardware,...ports]
    function best(kind){
      return hardware.filter(d=>identify(d).impl.source===kind)
        .sort((a,b)=>(identify(b).meta.priority??0)-(identify(a).meta.priority??0))[0]
    }
    const builtIn=best('builtin'),external=best('external')
    return {cameras,builtIn,external,chosen:cameras.find(d=>d.deviceId===requested)||builtIn||external||cameras[0]}
  }
  async function open({media,device,spec,active=()=>true,native=false}){
    if(remoteCamera(device?.label))throw Error(zh('cam.localOnly'))
    const adapter=identify(device),port=ports.includes(device)
    const request=Object.freeze({...specOf(spec),device:input(device)})
    const plans=native?[nativePlan(request)]:(adapter.impl.constraints??base.impl.constraints)(request)
    if(!Array.isArray(plans)||!plans.length||plans.length>6)throw Error(zh('cam.badParams'))
    const selected=device?.deviceId||''
    for(const [index,plan] of plans.entries()){
      let stream,acquired
      try{
        if(!active())throw Error(zh('cam.expired'))
        const constraints={...plan}
        delete constraints.deviceId
        if(selected&&!port)constraints.deviceId={exact:selected}
        const getStream=async()=>{
          if(port||!media?.getUserMedia)throw Error(zh('cam.noDefault'))
          if(!active()||acquired)throw Error(zh('cam.requestDone'))
          acquired=await media.getUserMedia({audio:false,video:constraints})
          if(!active()){closeStream(acquired);throw Error(zh('cam.expired'))}
          return acquired
        }
        const handle=adapter.impl.open?await adapter.impl.open({request,constraints,getStream,active}):await getStream()
        stream=handle?.stream??handle
        if(handle?.close&&stream)stops.set(stream,()=>handle.close())
        if(acquired&&acquired!==stream)throw Error(zh('cam.returnTrack'))

        if(!active())throw Error(zh('cam.expired'))
        const tracks=stream.getVideoTracks(),track=tracks[0]
        if(tracks.length!==1||stream.getTracks().length!==1||track.readyState==='ended'||remoteCamera(track.label))
          throw Error(zh('cam.oneTrack'))
        const actual=track.getSettings?.()??{}
        // 说是给了，尺寸却不对，也算没有这种规格。
        if(native&&actual.width&&(actual.width!==request.width||actual.height!==request.height))
          throw Object.assign(Error(zh('cam.unsupportedSpec')),{name:'OverconstrainedError'})
        if(!port&&selected&&actual.deviceId&&actual.deviceId!==selected)
          throw Error(zh('cam.changed'))
        const real=device?.label?adapter:identify(track)
        return {stream,deviceId:port?selected:actual.deviceId||selected,driver:real.meta.id,source:real.impl.source,
          requested:spec,attempts:index+1}
      }catch(e){
        closeStream(stream)
        if(acquired!==stream)closeStream(acquired)
        // 授权失败、设备被占用、用户关闭窗口或换设备时均不重试。
        if(!active()||e.name!=='OverconstrainedError'||index===plans.length-1)throw e
      }
    }
  }
  return {identify,choose,formats,open,ports:Object.freeze(ports)}
}
export const cameras=cameraRegistry()
