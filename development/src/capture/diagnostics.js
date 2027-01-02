import {say,sayStored} from '../core/i18n.js'
import {zh} from '../core/stored-text.js'
import {el,btn,note,row,saveFile} from '../local/ui.js'
import {snapshot,quantile,summarize} from './metrics.js'
import {sourceNames} from './devices.js'

const historyKey='godseye.modular.camera.v1'
const fmt=(x,d=1)=>Number.isFinite(x)?x.toFixed(d):'—'
const save=(data,name)=>saveFile(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}),name+'-'+Date.now()+'.json')
const now=()=>performance.now()

async function statistics(cam){
  const quality=cam.video.getVideoPlaybackQuality?.()
  const stats={playTotal:quality?.totalVideoFrames,playDropped:quality?.droppedVideoFrames}
  return stats
}

// 只有用户点开检测时才全速取样。进入计时页即释放定时器和取样数据。
export function diagnostics(cam,owner){
  const view=el('details','camera-diagnostics')
  const title=el('summary','',say('test.title'))
  const info=note(say('test.note'))
  const output=el('div','camera-readings'),probe=el('div','optical-panel')
  probe.hidden=true
  const history=el('div','camera-runs')
  const bar=el('progress','loader')
  bar.max=30;bar.value=0;bar.hidden=true
  const label=el('input');label.placeholder=say('test.labelPlaceholder');label.maxLength=42;label.setAttribute('aria-label',say('test.label'))
  const camVideo=cam.video
  let rows=[],sample,measuring=false,flash,series,dead=false
  try{
    const data=JSON.parse(localStorage.getItem(historyKey))
    if(Array.isArray(data))rows=data.filter(x=>x&&typeof x==='object').slice(0,20)
  }catch{}
  const download=btn(say('test.export'),()=>save(rows,'GodsEye-camera'),'link')
  const points=btn(say('test.exportPoints'),()=>{
    if(!cam.points||now()-cam.points.stamp*1000>1600||cam.points.live){
      info.textContent=say('test.enablePoints');return
    }
    save(snapshot(cam.points,camVideo.videoWidth,camVideo.videoHeight,cam.options.model),'GodsEye-grid')
  },'link')
  function showHistory(){
    history.replaceChildren();download.disabled=!rows.length
    if(!rows.length)return
    const table=el('table')
    const tr=(tag,items)=>{
      const line=el('tr')
      for(const x of items)line.append(el(tag,'',String(x)))
      table.append(line)
    }
    tr('th',[say('test.col.recent'),say('test.col.display'),say('test.col.detect'),say('test.col.points'),say('test.col.empty'),say('test.col.delay')])
    for(const r of rows.slice(0,4))tr('td',[sayStored(r.label),fmt(r.display),fmt(r.infer),fmt(r.meanPoints),fmt(r.emptyPct),fmt(r.optical,0)])
    history.append(table)
  }
  showHistory()
  const details=btn(say('test.start'),async()=>{
    if(sample){await end(zh('test.reason.manual'));return}
    if(!cam.connected||cam.recording||cam.vision.busy){
      info.textContent=say('test.needIdle');return
    }
    const data=sample={frames:0,gaps:[],latencies:[],times:[],confidence:[],empty:0,optical:cam.optical||[],stats:[]}
    details.disabled=true
    data.stats.push(await statistics(cam))
    if(sample!==data||dead)return
    data.start=now()
    measuring=true
    label.disabled=optical.disabled=true
    details.disabled=false;details.textContent=say('test.finish')
    info.textContent=say('test.instructions')
    bar.hidden=false;bar.value=0
    series=setInterval(async()=>{
      if(sample!==data||!measuring)return
      const age=(now()-data.start)/1000
      bar.value=age
      const latest=summarize(data,age)
      output.textContent=say('test.live',{sec:fmt(age,0),shown:fmt(latest.display),detected:fmt(latest.infer),points:fmt(latest.meanPoints)})
      if(age>=30)return end(zh('test.reason.done'))
      if(age%1<.5)data.stats.push(await statistics(cam))
    },500)
    data.finish=setTimeout(()=>end(zh('test.reason.done')),30000)
  })
  async function end(reason){
    if(!sample||!measuring)return
    const data=sample
    const seconds=(now()-data.start)/1000
    clearTimeout(data.finish);clearInterval(series)
    measuring=false;details.disabled=true
    data.stats.push(await statistics(cam))
    if(dead||sample!==data)return
    sample=null
    details.textContent=say('test.start');bar.hidden=true
    label.disabled=optical.disabled=details.disabled=false
    if((cam.visual&&!data.times.length)||seconds<.5||!data.frames){
      info.textContent=say('test.tooFew');return
    }
    const track=cam.stream.getVideoTracks()[0],s=track.getSettings()
    const source=sourceNames[cam.source]
    const result={at:new Date().toISOString(),label:label.value.trim()||source,device:track.label,source:cam.source,
      reason,format:camVideo.videoWidth+'×'+camVideo.videoHeight,model:cam.visual?cam.options.model:null,
      target:cam.spec,setting:{width:s.width,height:s.height,frameRate:s.frameRate},
      roi:cam.crop,codec:data.stats.at(-1)?.codec,...summarize(data,seconds)}
    rows.unshift(result)
    rows=rows.slice(0,20);showHistory()
    output.textContent=say(result.codec?'test.resultCodec':'test.result',{sec:fmt(seconds),codec:result.codec,
      interval:fmt(result.interval95),confidence:fmt(result.meanConfidence,3)})
    info.textContent=say('test.kept')
    try{localStorage.setItem(historyKey,JSON.stringify(rows))}
    catch{info.textContent=say('test.noStorage')}
  }

  // 将实际显示的色块变化与相机中央的亮度变化配对。结果只用于比较，不移动起停表时间。
  const patch=el('div','optical-patch')
  const instructions=note(say('test.patchNote'))
  const progress=note('')
  const close=()=>{
    flash=null;probe.hidden=true;details.disabled=false;start.disabled=false
    patch.style.background='#111'
  }
  const optical=btn(say('test.delay'),()=>{
    probe.hidden=false;progress.textContent='';details.disabled=true
    probe.scrollIntoView({block:'nearest'})
  },'link')
  const start=btn(say('test.sample'),()=>{
    patch.style.background='#111'
    start.disabled=true
    const el=document.createElement('canvas')
    el.width=el.height=8
    const f=flash={ctx:el.getContext('2d',{willReadFrequently:true}),values:[],bright:false,next:now()+1350}
    progress.textContent=say('test.hold')
    f.timeout=setTimeout(()=>{if(flash===f){close();info.textContent=say('test.timeout')}},22000)
  },'primary')
  function measureLight(t){
    const f=flash
    if(!f||f.waiting)return
    const w=camVideo.videoWidth,h=camVideo.videoHeight
    if(!w||!h)return
    f.ctx.drawImage(camVideo,w*.45,h*.45,w*.1,h*.1,0,0,8,8)
    const rgba=f.ctx.getImageData(0,0,8,8).data
    let intensity=0
    for(let j=1;j<rgba.length;j+=4)intensity+=rgba[j]/64
    if(!f.onset){
      if(t<f.next)return
      f.waiting=true;f.base=intensity
      requestAnimationFrame(()=>{
        if(f!==flash)return
        f.bright=!f.bright;patch.style.background=f.bright?'#f7f7f7':'#111'
        f.waiting=false;f.onset=now()
      })
      return
    }
    const delta=t-f.onset
    if(delta>1800){
      clearTimeout(f.timeout);close()
      info.textContent=say('test.noChange');return
    }
    if(delta>0&&(intensity-f.base)*(f.bright?1:-1)>55){
      f.values.push(delta);f.onset=null;f.next=t+1050
      progress.textContent=f.values.length+' / 6 · '+fmt(delta,0)+' ms'
      if(f.values.length===6){
        cam.optical=f.values
        clearTimeout(f.timeout);close()
        info.textContent=say('test.delayResult',{ms:fmt(quantile(f.values),0)})
      }
    }
  }
  probe.append(instructions,patch,progress,row(btn(say('common.cancel'),()=>{clearTimeout(flash?.timeout);close()}),start))
  points.hidden=!cam.visual
  const controls=row(details,optical,points,download)
  view.append(title,info,label,controls,probe,bar,output,history)
  owner.append(view)
  view.ontoggle=()=>{
    if(view.open)return
    if(flash){clearTimeout(flash.timeout);close()}
    if(measuring)end(zh('test.reason.closed'))
  }
  return {
    get measuring(){return measuring},
    get calibrating(){return !!flash},
    frame(t,meta){
      if(flash)measureLight(t)
      if(!measuring)return
      sample.frames++
      const time=meta.presentationTime??t
      if(sample.last!=null&&time>sample.last)sample.gaps.push(time-sample.last)
      sample.last=time
      const delay=meta.expectedDisplayTime-meta.captureTime
      if(delay>0&&delay<4000)sample.latencies.push(delay)
    },
    inference(data){
      if(!measuring||data.live||data.stamp*1000<sample.start)return
      sample.times.push(now()-data.stamp*1000)
      if(!data.points.length)sample.empty++
      for(const p of data.points)sample.confidence.push(p[3])
    },
    destroy(){
      dead=true;clearInterval(series)
      clearTimeout(sample?.finish);clearTimeout(flash?.timeout)
      measuring=false;sample=flash=null
      view.remove()
    }
  }
}
