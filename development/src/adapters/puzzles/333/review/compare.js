import {say} from '../../../../core/i18n.js'
import {timeScale} from './time-scale.js'
import {el,icon,select} from '../../../../local/ui.js'
import {clock} from '../../../../station/timing.js'
import {timedPose,firstSlot} from './model-state.js'
import {renderer} from './model-renderer.js'
import {codeTitle} from '../../../../local/labels.js'
import {stages,fastest,lastLayer} from './last-layer.js'
const catalog=globalThis.GE_CASES??[]

const best=fastest(catalog)
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x))
const stamp=t=>clock(Math.round(t*1000),2)

function control(cls,title,action,symbol){
  const b=el('button',cls)
  b.type='button'
  b.setAttribute('aria-label',title)
  b.title=title
  b.onclick=action
  if(symbol)b.append(icon(symbol))
  return b
}

// 标签靠得太近时只挪标签，实际跳转点仍精确落在各自的原片时间上。
function markers(rail,parts,stage,duration,jump){
  const pins=stages.map(name=>{
    const {at,skip}=parts[name]
    const pin=control('ll-pin',skip?say('pro.pinSkipped',{stage:name,time:stamp(at)}):name+' · '+stamp(at),()=>jump(name))
    pin.dataset.stage=name
    pin.classList.toggle('matched',name===stage)
    pin.classList.toggle('skipped',skip)
    const ratio=clamp(at/duration,0,1)
    pin.style.left=100*ratio+'%'
    const text=el('span','',name)
    pin.append(text)
    rail.append(pin)
    return {pin,ratio}
  })
  const observer=new ResizeObserver(()=>{
    const width=rail.clientWidth
    const [a,b]=pins.map(({ratio})=>width*ratio)
    const left=clamp(Math.min(a,(a+b-50)/2),22,width-72)
    const right=clamp(b,left+50,width-22)
    pins[0].pin.style.setProperty('--shift',(left-a)+'px')
    pins[1].pin.style.setProperty('--shift',(right-b)+'px')
  })
  observer.observe(rail)
  return ()=>observer.disconnect()
}

// 公式跟随右侧节点选择。连续播放时保留选中的公式，方便边看边练。
function expertFormula(panel,parts,stage){
  const box=el('div','ll-formula')
  box.setAttribute('aria-live','polite')
  panel.append(box)
  function show(name){
    const {alg}=parts[name]
    box.dataset.stage=name
    const header=el('div','ll-formula-head')
    header.append(el('strong',name===stage?'matched':'',name))
    box.replaceChildren(header)
    if(!alg){header.append(el('span','',say('pro.skipped')));return}
    header.append(el('span','ll-hold',codeTitle(alg)))
    if(alg.pre)header.append(el('span','',say('pro.pre',{auf:alg.pre})))
    if(alg.post)header.append(el('span','',say('pro.post',{auf:alg.post})))
    const word=el('code','',alg.formula)
    const copy=control('icon ll-copy',say('pro.copy',{stage:name}),async()=>{
      try{
        await navigator.clipboard.writeText(alg.formula)
        copy.replaceChildren(icon('ok'))
        setTimeout(()=>copy.replaceChildren(icon('copy')),1400)
      }catch{
        if(!word.isConnected)return
        const range=document.createRange()
        range.selectNodeContents(word)
        const selection=window.getSelection()
        selection.removeAllRanges();selection.addRange(range)
        copy.title=say('pro.copyManual')
      }
    },'copy')
    header.append(copy)
    box.append(word)
  }
  show(stage)
  return show
}

function pane(sheet,title,source,parts,stage,model){
  const panel=el('section','ll-pane'),heading=el('h2','',title)
  const screen=el('div','ll-screen'),wait=el('div','ll-wait')
  wait.setAttribute('role','status')
  wait.setAttribute('aria-label',say('pro.loading',{name:title}))
  const bar=el('div','ll-bar'),rail=el('div','ll-rail')
  const range=el('input','ll-range')
  range.type='range';range.step='any';range.min=0;range.value=0
  range.setAttribute('aria-label',say('pro.position',{name:title}))
  const play=control('icon ll-play',say('pro.play',{name:title}),toggle,'play')
  const counter=el('span','ll-time')
  const speed=select([['0.25','0.25×'],['0.5','0.5×'],['0.75','0.75×'],['1','1×'],['1.5','1.5×']],'1',v=>{
    if(video)video.playbackRate=Number(v)
  })
  speed.setAttribute('aria-label',say('pro.speed',{name:title}))
  bar.append(play,counter,speed)
  rail.append(range)
  screen.append(wait)
  panel.append(heading,screen,rail,bar)
  const showFormula=model?null:expertFormula(panel,parts,stage)
  sheet.append(panel)
  let video,scene,sample,unpin,unscale,timeout,raf,prev,duration=0,now=0,playing=false,closed=false
  function enable(on){
    range.disabled=play.disabled=speed.disabled=!on
  }
  enable(false)
  function paint(t){
    now=clamp(t,0,duration)
    range.value=now
    rail.style.setProperty('--pos',100*now/duration+'%')
    counter.textContent=stamp(now)+' / '+stamp(duration)
    if(scene){
      const [i,amount]=sample(now),e=model.events[i]
      scene.render({state:model.states[i],move:e?.move,amount,reverseHalf:!!e?.displayQuarter?.endsWith("'")})
    }
  }
  function tick(t){
    if(!playing||closed)return
    paint(video?video.currentTime:now+(t-prev)*Number(speed.value)/1000)
    prev=t
    if(!video&&now>=duration)pause()
    else raf=requestAnimationFrame(tick)
  }
  function pause(){
    playing=false
    cancelAnimationFrame(raf)
    video?.pause()
    play.replaceChildren(icon('play'))
  }
  function start(){
    if(play.disabled||playing||closed)return
    if(now>=duration-.001)seek(0)
    playing=true
    prev=performance.now()
    play.replaceChildren(icon('pause'))
    if(video)video.play().catch(()=>{if(!closed&&video?.paused)pause()})
    raf=requestAnimationFrame(tick)
  }
  function toggle(){playing?pause():start()}
  function seek(t){
    const dest=clamp(t,0,duration)
    if(video)video.currentTime=dest
    paint(dest)
  }
  function ready(length,points){
    if(closed||duration)return
    if(!Number.isFinite(length)||length<=0){failed();return}
    duration=length
    range.max=duration
    unscale=timeScale(rail,range,seek)
    unpin=markers(rail,points,stage,duration,name=>{
      seek(points[name].at)
      showFormula?.(name)
    })
    enable(true)
    seek(points[stage].at)
  }
  function release(){
    clearTimeout(timeout)
    pause()
    unpin?.();unpin=null
    unscale?.();unscale=null
    scene?.close();scene=null
    if(video){
      video.onloadedmetadata=video.oncanplay=video.onwaiting=video.onended=video.onerror=video.onseeked=video.onpause=null
      video.removeAttribute('src');video.load();video.remove();video=null
    }
  }
  // 原片已清理或智能魔方没有录像时，用本把已有手序和分段在本地绘制。
  function showModel(){
    heading.textContent=say('pro.model',{name:title})
    wait.hidden=true
    screen.classList.add('ll-model')
    scene=renderer(screen)
    const {events,times,phases}=model
    scene.reset(phases.relative?'D':phases.bottom,phases.relative?null:firstSlot(phases))
    sample=timedPose(events,times)
    const points={}
    for(const name of stages){
      const {start}=phases.chapters.find(c=>c.name===name)
      points[name]={...parts[name],at:times[start-1]??0}
    }
    ready(model.total,points)
  }
  function failed(){
    if(closed)return
    release()
    enable(false)
    duration=0
    rail.replaceChildren(range)
    if(model){
      try{showModel();return}catch{release()}
    }
    wait.hidden=true
    screen.replaceChildren(el('span','ll-error',model?say('pro.noModel'):say('pro.noVideo')))
  }
  range.oninput=()=>seek(Number(range.value))
  if(!source||parts[stage].at==null)failed()
  else{
    video=el('video')
    video.muted=true;video.playsInline=true;video.preload='auto'
    video.setAttribute('aria-label',say('pro.video',{name:title}))
    video.onclick=toggle
    video.onloadedmetadata=()=>ready(Number.isFinite(video.duration)?video.duration:model?.total,parts)
    video.onwaiting=()=>{wait.hidden=false}
    video.oncanplay=video.onseeked=()=>{
      if(video.readyState>=2){wait.hidden=true;clearTimeout(timeout)}
    }
    video.onended=()=>{pause();paint(duration)}
    video.onpause=()=>{if(playing&&video.paused)pause()}
    video.onerror=failed
    screen.prepend(video)
    timeout=setTimeout(failed,15000)
    video.src=source
  }
  return {start,pause,get playing(){return playing},close(){closed=true;release()}}
}

function compare(stage,mine,reference,media,model){
  const sheet=el('dialog','ll-dialog')
  sheet.setAttribute('aria-label',say('pro.dialog',{stage}))
  const x=control('icon ll-close',say('pro.close'),close,'close')
  sheet.append(x)
  document.body.append(sheet)
  sheet.showModal()
  const left=pane(sheet,say('pro.mine'),media,mine,stage,model)
  const right=pane(sheet,say('pro.name'),'GodsEye100/'+reference.id+'.mp4',reference,stage)
  sheet.focus({preventScroll:true})
  sheet.onkeydown=e=>{
    e.stopPropagation()
    if(e.code==='Space'&&!e.target.closest('select,input,button')){
      e.preventDefault()
      if(e.repeat)return
      const action=left.playing||right.playing?'pause':'start'
      left[action]();right[action]()
    }
  }
  sheet.oncancel=e=>{e.preventDefault();close()}
  function close(){
    if(!sheet.isConnected)return
    left.close();right.close()
    sheet.close();sheet.remove()
  }
  return close
}

export function caseLinks(row,media,model,stop){
  const mine=row.result?.ok&&!row.wrong?lastLayer(row):null
  let dismiss
  return {
    wrap(ch,button){
      const hit=best.get(mine?.[ch.name]?.key)
      if(!hit)return button
      const wrap=el('div','ll-row')
      const link=control('ll-compare',say('pro.open',{stage:ch.name}),()=>{
        stop();dismiss?.()
        dismiss=compare(ch.name,mine,hit,media,model)
      },'play')
      link.dataset.stage=ch.name
      link.setAttribute('aria-haspopup','dialog')
      link.append(say('pro.label'))
      wrap.append(button,link)
      return wrap
    },
    close(){dismiss?.();dismiss=null}
  }
}
