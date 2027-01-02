import {say,sayStored} from '../core/i18n.js'
import {zh} from '../core/stored-text.js'
import {recordingFormat,startRecording} from './recording.js'
import {$,el,btn,select,field,check,note,row,toast,modal} from '../local/ui.js'
import {cameraReason} from './media.js'
import {diagnostics} from './diagnostics.js'
import {cameraType,chooseDevices,sourceNames,remoteCamera} from './devices.js'
import {positionOptions} from '../local/labels.js'
import {position} from '../adapters/puzzles/333/review/view-math.js'

import {cameras,shapeName,closeStream as stopTracks} from '../core/cameras.js'
import {openBest} from '../core/camera-auto.js'
import {choiceOf,remember} from './camera-choice.js'
import {platform} from '../core/platform.js'

const swatches=['#ffffff','#ff2444','#14ed80','#ffec25','#ff8200','#2788ff']
const now=()=>performance.now()

export class Camera {
  constructor(vision,config,changed,rememberSide) {
    this.visual=true
    this.vision=vision;this.config=config;this.changed=changed
    this.rememberSide=rememberSide
    this.video=$('live')
    this.crop=null;this.serial=0
    this.stopVideo=()=>{}
    this.spec=null;this.lastPreview=0
    this.hz=30;this.measured=0
    this.points=null
    this.feedback=()=>{}
    this.refreshView=()=>{}
  }
  get connected(){return this.stream?.getVideoTracks().some(t=>t.readyState==='live')&&this.video.readyState>=2}
  get options(){return {model:this.config().model,locator:this.config().locator||'auto',roi:this.crop?{...this.crop}:null,
    cameraSide:position(this.config().cameraSide)}}
  enableVision(enabled){
    if(this.visual===enabled)return
    this.visual=enabled
    this.points=null;this.crop=null;this.checking=false
    this.refreshView()
  }
  showPoints(data){
    if(!this.visual)return
    if(data.session!=null&&data.session!==this.serial)return
    this.points=data;this.test?.inference(data);this.refreshView()
  }
  // 手动选过的优先。没选过或选的开不出来，就按上下看得多少依次试。
  async openCamera(device,active){
    const media=navigator.mediaDevices??{},{manual}=choiceOf(device?.label)
    let opened
    if(manual&&cameras.formats(device).some(([v])=>v===manual))
      try{opened=await cameras.open({media,device,spec:manual,active})}
      catch(e){if(e.name!=='OverconstrainedError')throw e}
    if(!opened){
      opened=await openBest({cameras,media,device,active})
      // 记下实际给到的画面，供列表显示。下次照样重新挑。
      const track=opened.stream.getVideoTracks()[0],real=track.getSettings?.()??{}
      const [width,height]=real.width&&real.height?[real.width,real.height]:opened.requested.split('x').map(Number)
      remember(device?.label||track.label,{picked:[width,height]})
    }
    this.spec=opened.requested
    return opened
  }
  async attach(stream,type,deviceLabel='',source=null){
    const track=stream.getVideoTracks()[0]
    if(!track){stopTracks(stream);throw Error(say('camera.noTrack'))}
    if(type!=='usb'||remoteCamera(track.label)||remoteCamera(deviceLabel)){
      stopTracks(stream)
      throw Error(say('camera.localOnly'))
    }
    this.stream=stream;this.kind=type
    this.source=source||cameraType(track.label||deviceLabel)
    this.video.srcObject=stream
    this.hz=track.getSettings().frameRate||30
    track.onended=()=>{if(this.stream===stream)this.disconnect(say('camera.lost'))}
    let deadline
    try{
      await Promise.race([this.video.play(),new Promise((_,reject)=>{
        deadline=setTimeout(()=>reject(Error(say('camera.noPicture'))),15000)
      })])
    }finally{clearTimeout(deadline)}
    if(this.stream!==stream)return
    const format=await recordingFormat(this.video,this.hz)
    if(this.stream!==stream)return
    this.format=format
    this.watch()
    this.changed()
    if(this.visual)this.vision.load(this.config().model).catch(e=>toast(e.message))
  }
  watch(){
    this.stopVideo()
    const video=this.video,stream=this.stream
    let frames=0,then=now(),id,last=-1,active=true
    const schedule=()=>{
      if(active&&this.stream===stream)
        id=video.requestVideoFrameCallback?video.requestVideoFrameCallback(callback):requestAnimationFrame(callback)
    }
    const callback=(time,meta={})=>{
      if(!active||this.stream!==stream)return
      if(video.readyState>=2&&video.currentTime!==last){
        last=video.currentTime
        frames++
        this.test?.frame(time,meta)
        if(time-then>=1000){
          this.measured=1000*frames/(time-then)
          frames=0;then=time
          this.refreshView()
        }
        const rec=this.recording
        const t=Number.isFinite(meta.presentationTime)?meta.presentationTime:now()
        const stamp=rec?Math.max(0,(t-rec.start)/1000):0
        rec?.recorder?.push(video,stamp)
        if(rec?.live){
          this.vision.feed(video,stamp)
        }else if(this.visual&&(this.test?.measuring||
          (!this.test?.calibrating&&(this.checking||(!this.recording&&this.full&&this.config().showPoints))&&time-this.lastPreview>platform.previewMs))){
          this.lastPreview=time
          this.vision.preview(video,{...this.options,session:this.serial,previewHz:this.test?.measuring?Math.round(this.hz):0},
            now()/1000).catch(err=>{this.feedback(say('camera.previewError',{reason:sayStored(err.message)}))})
        }
      }
      schedule()
    }
    schedule()
    this.stopVideo=()=>{
      active=false
      if(video.cancelVideoFrameCallback)video.cancelVideoFrameCallback(id)
      else cancelAnimationFrame(id)
    }
  }
  disconnect(message){
    ++this.serial
    this.test?.destroy();this.test=this.optical=null
    this.stopVideo()
    const old=this.stream
    if(old&&this.recording)this.recording.warning=zh('rec.lost')
    this.stream=null;this.video.srcObject=null;this.measured=0;this.crop=null;this.points=null
    stopTracks(old)
    if(this.full){this.full.srcObject=null;this.refreshView()}
    this.changed()
    if(message){toast(message);this.feedback(message)}
  }
  get description(){
    if(!this.stream)return say('camera.off')
    const v=this.video
    return sayStored(sourceNames[this.source])+' · '+v.videoWidth+' × '+v.videoHeight+
      ' · '+(this.measured||this.hz).toFixed(1)+' FPS'+(this.attempts>1?' · '+say('camera.negotiated'):'')
  }
  begin(time){
    if(!this.connected)return null
    const stream=this.stream
    const opts=this.options
    const live=this.visual&&!!this.config().live&&this.vision.begin(opts,Math.min(120,Math.max(5,this.measured||this.hz)))
    const data=this.recording={start:time,live,opts,kind:this.source,description:this.description}
    const fail=e=>{data.warning=zh('rec.failed',{reason:cameraReason(e)});toast(data.warning)}
    try{data.recorder=startRecording(stream,this.format,this.hz,fail)}
    catch(e){fail(e)}
    return data
  }
  // 起表时已确认打乱错误，释放这把的流式感知，录像照常保留到停表。
  skipAnalysis(){
    if(!this.recording?.live)return
    this.recording.live=false
    this.vision.cancelLive()
  }
  stop(discard=false){
    if(discard)this.skipAnalysis()
    const r=this.recording
    this.recording=null
    if(!r)return null
    r.file=r.recorder?r.recorder.finish(discard).catch(e=>{
      if(!discard)toast(say('camera.saveFailed',{reason:sayStored(cameraReason(e))}))
      return null
    }):Promise.resolve(null)
    return r
  }
  show(){
    let closed=false,connected=!!this.connected,unlisten
    const content=modal.show(say('camera.title'),'camera-sheet',()=>{
      closed=true
      this.test?.destroy();this.test=null
      unlisten?.()
      if(this.full)this.full.srcObject=null
      this.full=null;this.refreshView=()=>{};this.feedback=()=>{}
      if(!connected&&this.stream)this.disconnect()
    })
    const message=note('')
    message.setAttribute('role','status')
    this.feedback=text=>{message.textContent=sayStored(text)}
    const body=el('div','camera-box')
    const change=()=>{
      unlisten?.();unlisten=null
      if(this.stream)this.disconnect()
      this.full=null;this.refreshView=()=>{}
      connected=false
      message.textContent=''
      body.replaceChildren()
      unlisten=this.usb(body,message,success,()=>closed)
    }
    const success=()=>{
      if(closed)return
      unlisten?.();unlisten=null
      connected=true
      body.replaceChildren();message.textContent=''
      this.view(body,message,change)
    }
    const side=select(positionOptions(),position(this.config().cameraSide),async value=>{
      try{await this.rememberSide?.(value)}
      catch(e){side.value=position(this.config().cameraSide);toast(e.message)}
    })
    side.id='captureSide'
    const choice=field(say('settings.side'),side)
    choice.classList.add('capture-position')
    if(this.visual)content.append(choice)
    content.append(body,message)
    if(this.connected)success()
    else change()
  }
  usb(body,message,success,closed){
    const media=navigator.mediaDevices??{}
    if(!media.getUserMedia&&!cameras.ports.length){
      body.append(note(say('camera.useChrome')))
      return
    }
    const devices=el('select');devices.id='cameraList'
    let picked
    const spec=select([],'',v=>remember(picked?.label,{manual:v==='auto'?null:v}))
    spec.id='usbFormat'
    const showFormats=device=>{
      picked=device
      const {manual,picked:last}=choiceOf(device?.label)
      const auto=last?.length===2?say('camera.autoPicked',{size:shapeName(...last)}):say('camera.auto')
      const options=[...(device?.port?[]:[['auto',auto]]),...cameras.formats(device)]
      spec.replaceChildren(...options.map(([v,t])=>new Option(t,v)))
      spec.value=options.some(([v])=>v===manual)?manual:options[0][0]
    }
    devices.onchange=()=>showFormats(known.find(d=>d.deviceId===devices.value))
    showFormats()
    const quick=el('div','quick-cameras')
    const direct=(id,title)=>{
      const button=btn('',()=>connectDevice(button.camera),'direct-camera')
      button.id=id
      button.append(el('strong','',title),el('small','',say('camera.finding')))
      button.disabled=true
      quick.append(button)
      return button
    }
    const built=direct('connectBuiltin',say('camera.builtin'))
    const external=direct('connectExternal',say('camera.external'))
    const advice=note('')
    let loading=false,version=0,known=[],disposed=false,unavailable=false
    const busy=state=>{
      loading=state
      auth.disabled=state||!media.getUserMedia
      spec.disabled=state
      connect.disabled=devices.disabled=state||unavailable
      for(const item of [built,external])item.disabled=state||!item.camera
    }
    const list=async()=>{
      const rev=++version
      const inputs=media.enumerateDevices?await media.enumerateDevices():[]
      if(disposed||rev!==version||!devices.isConnected)return
      const {cameras:options,builtIn,external:usb,chosen}=chooseDevices(inputs,devices.value||this.deviceId,true)
      known=options
      showFormats(chosen)
      const labelled=options.some(d=>d.label)
      unavailable=!options.length&&inputs.some(d=>d.kind==='videoinput'&&remoteCamera(d.label))
      devices.replaceChildren()
      for(const [button,camera] of [[built,builtIn],[external,usb]]){
        button.camera=camera
        button.lastChild.textContent=camera?.label||(labelled?say('camera.unknown'):say('camera.needPermission'))
        button.title=camera?say('camera.connectNamed',{name:camera.label}):say('camera.authorizeFirst')
      }
      busy(loading)
      if(unavailable){
        devices.add(new Option(say('camera.noneAvailable'),''))
        connect.textContent=say('camera.connectChosen')
        advice.textContent=say('camera.plugIn')
      }else if(!labelled){
        devices.add(new Option(say('camera.default'),''))
        connect.textContent=say('camera.connectDefault')
        advice.textContent=say('camera.authorizeNote')
      }else{
        options.forEach((d,i)=>devices.add(new Option(d.label||say('camera.number',{n:(i+1)}),d.deviceId)))
        devices.value=chosen.deviceId
        connect.textContent=say('camera.connectChosen')
        advice.textContent=say('camera.chooseNote')
      }
    }
    const auth=btn(say('camera.authorize'),async()=>{
      if(loading)return
      busy(true)
      let mediaStream
      try{
        if(!unavailable&&!known.some(d=>!d.port&&d.label))mediaStream=await media.getUserMedia({audio:false,video:true})
        if(disposed)return
        await list()
        if(!disposed)message.textContent=unavailable?'':say('camera.refreshed')
      }catch(e){if(!disposed)message.textContent=sayStored(cameraReason(e))}
      finally{stopTracks(mediaStream);busy(false)}
    })
    auth.id='authorizeUSB'
    const connectDevice=async device=>{
      if(loading||disposed||unavailable)return
      const rev=++this.serial
      busy(true)
      message.textContent=device?.label?say('camera.connecting',{name:device.label}):say('camera.connectingDefault')
      const active=()=>!closed()&&!disposed&&rev===this.serial&&devices.isConnected
      try{
        const {stream,...info}=await this.openCamera(device,active)
        if(!active())return stopTracks(stream)
        Object.assign(this,info)
        await this.attach(stream,'usb',device?.label,info.source)
        if(this.stream===stream)success()
      }catch(e){
        if(disposed||rev!==this.serial)return
        this.disconnect()
        message.textContent=sayStored(cameraReason(e))
      }finally{busy(false)}
    }
    const connect=btn(say('camera.connectDefault'),()=>connectDevice(known.find(d=>d.deviceId===devices.value)),'primary')
    connect.id='connectUSB'
    body.append(quick,field(say('camera.device'),devices),field(say('camera.format'),spec),advice,row(auth,connect))
    const refresh=()=>list().catch(e=>{if(devices.isConnected)message.textContent=sayStored(cameraReason(e))})
    media.addEventListener?.('devicechange',refresh)
    refresh()
    return ()=>{disposed=true;media.removeEventListener?.('devicechange',refresh)}
  }
  view(body,message,changeDevice){
    const wrap=el('div','camera-view')
    const full=this.full=el('video')
    full.autoplay=true;full.muted=true;full.playsInline=true;full.srcObject=this.stream
    const overlay=el('canvas')
    wrap.append(full,overlay)
    const label=el('div','camera-name')
    const device=el('b','',this.stream.getVideoTracks()[0].label||say('source.computerCamera'))
    const info=el('small')
    label.append(device,info)
    const auto=btn(say('camera.autoTrack'),()=>{this.crop=null;this.points=null;this.refreshView()},'link')
    const size=el('input');size.type='range';size.min=12;size.max=100;size.value=Math.round(100*(this.crop?.size||.55))
    size.setAttribute('aria-label',say('camera.boxSizeLabel'))
    const status=el('span')
    const get=()=>this.crop||this.points?.roi||{x:.5,y:.5,size:.55}
    size.oninput=()=>{this.crop={...get(),size:Number(size.value)/100};this.points=null;this.refreshView()}
    const toggles=row(check(say('camera.points'),this.config().showPoints,v=>{
      this.config().showPoints=v;this.points=null;this.refreshView()
    }),auto)
    const stop=btn(say('camera.disconnect'),()=>{
      this.disconnect()
      modal.close()
    })
    const end=btn(say('stats.back'),()=>modal.close(),'primary')
    const change=btn(say('camera.switch'),changeDevice,'link')
    body.append(label,wrap)
    if(this.visual)body.append(toggles,field(say('camera.boxSize'),size))
    body.append(status)
    this.test=diagnostics(this,body)
    body.append(row(change,stop,end))
    const geometry=()=>{
      const {width:w,height:h}=overlay.getBoundingClientRect()
      const ratio=Math.min(w/this.video.videoWidth,h/this.video.videoHeight)
      const iw=ratio*this.video.videoWidth,ih=ratio*this.video.videoHeight
      return {w,h,iw,ih,left:(w-iw)/2,top:(h-ih)/2}
    }
    overlay.onpointerdown=e=>{
      if(!this.connected||!this.visual)return
      const {iw,ih,left,top}=geometry()
      const x=(e.offsetX-left)/iw,y=(e.offsetY-top)/ih
      if(x<0||x>1||y<0||y>1)return
      this.crop={x,y,size:Number(size.value)/100}
      this.points=null;this.refreshView()
    }
    this.refreshView=()=>{
      if(!overlay.isConnected)return
      info.textContent=this.description
      if(!this.connected){
        overlay.getContext('2d').clearRect(0,0,overlay.width,overlay.height)
        stop.disabled=size.disabled=auto.disabled=true
        change.textContent=say('camera.reconnect')
        status.textContent=say('camera.signalLost')
        return
      }
      const {w,h,iw,ih,left,top}=geometry()
      const s=window.devicePixelRatio||1
      const g=overlay.getContext('2d')
      overlay.width=w*s;overlay.height=h*s;g.scale(s,s)
      const roi=get(),a=roi.size*Math.min(iw,ih)
      const x=left+iw*roi.x-a/2,y=top+ih*roi.y-a/2
      auto.disabled=!this.crop
      if(this.crop||this.points){
        g.strokeStyle='#79f7cc';g.lineWidth=1.5;g.setLineDash([6,4]);g.strokeRect(x,y,a,a);g.setLineDash([])
      }
      if(this.config().showPoints&&this.points){
        for(const [dx,dy,c] of this.points.points){
          g.fillStyle=swatches[c];g.strokeStyle='#091327';g.lineWidth=1.4
          g.beginPath();g.arc(x+a*dx,y+a*dy,Math.max(3,a/50),0,2*Math.PI);g.fill();g.stroke()
        }
      }
      status.textContent=!this.visual?say('camera.recordOnly'):this.crop?say('camera.boxFixed'):say('camera.tracking')
      status.className='note'
    }
    full.onloadedmetadata=this.refreshView
    this.refreshView()
    message.textContent=say('camera.startNote')
  }
}
