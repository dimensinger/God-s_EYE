import {say,sayStored} from '../../../../core/i18n.js'
import {$,el,btn,icon,select,saveFile,toast} from '../../../../local/ui.js'
import {position,positions} from './view-math.js'
import {codeTitle} from '../../../../local/labels.js'
import {reconstruction,cameraPath,animationPlan} from './export-path.js'
import {exportRenderer} from './model-renderer.js'
import {encodeModel,mp4Support,formats,frameSchedule} from './model-video.js'

async function clipboard(text){
  try{await navigator.clipboard.writeText(text);return true}catch{}
  const area=el('textarea','copy-recovery')
  area.setAttribute('aria-label',say('export.textLabel'))
  area.readOnly=true;area.value=text
  $('content').prepend(area)
  area.focus({preventScroll:true});area.select()
  let done=false
  try{done=document.execCommand('copy')}catch{}
  if(done)area.remove()
  else{
    area.scrollIntoView({block:'center'})
    area.onblur=()=>area.remove()
    toast(say('export.copyManual'))
  }
  return done
}
function choice(id,title,values,active,change){
  const node=el('div','mode')
  node.id=id
  node.setAttribute('role','group');node.setAttribute('aria-label',title)
  for(const [value,label] of values){
    const b=btn(label,()=>set(value),'')
    b.value=value;b.setAttribute('aria-pressed',String(value===active));node.append(b)
  }
  function set(v){
    if(v===active)return
    active=v
    for(const b of node.children)b.setAttribute('aria-pressed',String(b.value===v))
    change(v)
  }
  return {node,set}
}
const stacked=(label,control)=>{
  const box=el('div','export-choice')
  box.append(el('span','',label),control)
  return box
}
function videoPanel(row,config,relative){
  const sheet=el('dialog','export-dialog')
  sheet.id='modelExport';sheet.setAttribute('aria-labelledby','exportTitle')
  sheet.onkeydown=e=>e.stopPropagation()
  const head=el('div','export-title'),h=el('h2','',say('export.title'))
  h.id='exportTitle'
  const x=btn('',()=>close(),'icon')
  x.append(icon('close'));x.setAttribute('aria-label',say('export.close'))
  head.append(h,x)
  const area=el('div','export-layout'),pane=el('div','export-preview')
  const canvas=el('canvas');canvas.width=canvas.height=448
  canvas.setAttribute('aria-label',say('export.preview'))
  const context=canvas.getContext('2d',{alpha:false})
  const slider=el('input','export-range');slider.type='range';slider.min=0;slider.step='any';slider.value=0
  slider.setAttribute('aria-label',say('export.position'))
  pane.append(canvas,slider)
  const fields=el('div','export-fields')
  const preview=exportRenderer(canvas.width)
  let plan,job=null,closed=false,format='mp4',shadow=$('dialog').querySelector('.model-switch')?.getAttribute('aria-pressed')==='true'
  let ready=null
  const current=position(row.cameraSide||config.cameraSide)
  const views=new Map()
  function path(side){
    if(!views.has(side))views.set(side,side===current&&relative?relative:cameraPath(row,config,side))
    return views.get(side)
  }
  let hasPose=false
  try{hasPose=!!path(current)}catch{}
  const options=hasPose?Object.keys(positions).map(key=>[key,say('export.from.'+key)]):[]
  options.push(['absolute',say('view.wg')])
  const view=select(options,hasPose?current:'absolute',()=>refresh(true))
  view.id='exportView';view.setAttribute('aria-label',say('export.viewLabel'))
  const type=choice('exportFormat',say('export.format'),[['mp4','MP4'],['gif','GIF']],format,v=>{format=v;refresh()})
  const style=choice('exportStyle',say('export.style'),[['full',say('export.full')],['shadow',say('export.shadow')]],shadow?'shadow':'full',v=>{shadow=v==='shadow';refresh()})
  fields.append(stacked(say('export.view'),view),stacked(say('export.style'),style.node),stacked(say('export.format'),type.node))
  area.append(pane,fields)
  const info=el('div','export-spec'),extra=el('p','export-footnote')
  const alert=el('p','dialog-alert');alert.setAttribute('role','alert')
  const bar=el('progress','export-progress');bar.max=1;bar.hidden=true
  bar.setAttribute('aria-label',say('export.progress'))
  const footer=el('div','export-footer')
  const state=el('span','export-state');state.setAttribute('role','status')
  const cancel=btn(say('common.cancel'),()=>{if(job){job.abort();cancel.disabled=true}else close()})
  const submit=btn(say('export.mp4'),save,'primary')
  submit.id='saveModel'
  footer.append(state,cancel,submit)
  sheet.append(head,area,info,extra,alert,bar,footer)
  document.body.append(sheet)
  function show(surface){context.drawImage(surface,0,0,canvas.width,canvas.height)}
  function draw(){
    if(plan)show(preview.draw(plan.frame(Number(slider.value),shadow)))
  }
  slider.oninput=draw
  function refresh(changed=false){
    if(closed||job)return
    ready=null
    submit.textContent=say('export.button',{format:format.toUpperCase()})
    submit.disabled=false;alert.textContent='';state.textContent=''
    bar.hidden=true;cancel.textContent=say('common.cancel')
    try{
      if(changed||!plan){
        const selected=path(view.value)
        if(view.value!=='absolute'&&!selected)throw Error(say('export.badCamera'))
        plan=animationPlan(row,selected)
        slider.max=String(plan.duration)
      }
      const {size,fps}=formats[format]
      const seconds=frameSchedule(plan.duration,fps).count/fps
      const first=codeTitle({top:plan.first[0],front:plan.first[1]})
      info.textContent=[first,size+' × '+size,fps+' FPS',say('unit.sec',{n:seconds.toFixed(2)})].join('  ·  ')
      const notes=[row.result.ok?say('export.noteFull'):say('export.notePartial')]
      if(!hasPose&&!row.demo)notes.push($('measurePose')?say('export.needRotations'):say('export.noOrientation'))
      if(plan.estimated)notes.push(say('export.even'))
      extra.textContent=notes.join(say('list.sentence'))
      draw()
    }catch(e){plan=null;info.textContent='';alert.textContent=sayStored(e.message);submit.disabled=true}
  }
  function busy(on){
    for(const control of fields.querySelectorAll('button,select'))control.disabled=on||control.dataset.unsupported==='true'
    slider.disabled=submit.disabled=on
    cancel.textContent=on?say('common.stop'):ready?say('common.done'):say('common.cancel')
    cancel.disabled=false
    bar.hidden=!on
  }
  async function save(){
    if(!plan||job||closed)return
    const name='GodsEye-'+(row.demo?'demo':row.num)+'-'+say('export.file.'+(view.value==='absolute'?'wg':view.value))+'-'+say('export.file.'+(shadow?'shadow':'full'))+'.'+format
    if(ready){saveFile(ready,name);return}
    const previewTime=slider.value
    job=new AbortController()
    const signal=job.signal
    alert.textContent=''
    bar.value=0;state.textContent=say('export.preparing')
    busy(true)
    try{
      const blob=await encodeModel(plan,{format,shadow,signal,progress:(fraction,image)=>{
        if(signal.aborted||closed)return
        bar.value=fraction;state.textContent=say('export.exporting',{percent:Math.floor(fraction*100)})
        slider.value=String(fraction*plan.duration);show(image)
      }})
      if(signal.aborted||closed)return
      ready=blob
      saveFile(blob,name)
      state.textContent=say('export.ready',{size:(blob.size/1048576).toFixed(2)})
      submit.textContent=say('export.again')
    }catch(e){
      if(signal.aborted)state.textContent=say('export.stopped')
      else{
        state.textContent=''
        const reason=sayStored(e.message)||say('export.failed')
        alert.textContent=format==='mp4'?say('export.failedGif',{reason}):reason
      }
    }finally{
      job=null
      if(!closed){busy(false);slider.value=previewTime;draw()}
    }
  }
  function close(){
    if(closed)return
    closed=true;job?.abort();ready=null
    preview.close()
    if(sheet.open)sheet.close()
    sheet.remove()
  }
  sheet.oncancel=e=>{e.preventDefault();close()}
  sheet.onclose=close
  sheet.showModal()
  refresh(true)
  mp4Support().then(preference=>{
    if(closed||preference)return
    const b=type.node.firstElementChild
    b.dataset.unsupported='true';b.disabled=true;b.title=say('export.noEncoder')
    if(!job)type.set('gif')
  })
  return close
}

export function exportActions(row,cfg,relative,player){
  const menu=el('div','replay-actions')
  let dismiss=null,reset
  const label=el('span','',say('export.copy'))
  const copy=btn('',async()=>{
    if(!await clipboard(reconstruction(row,relative)))return
    label.textContent=say('common.copied')
    clearTimeout(reset)
    reset=setTimeout(()=>{label.textContent=say('export.copy')},1800)
  },'light')
  copy.id='copyReplay';copy.title=say('export.copyTip');copy.append(icon('copy'),label)
  const movie=btn('',()=>{
    player?.pause()
    dismiss?.()
    dismiss=videoPanel(row,cfg,relative)
  },'primary')
  movie.id='exportModel';movie.append(icon('download'),el('span','',say('export.animation')))
  menu.append(copy,movie)
  $('dismiss').before(menu)
  return ()=>{clearTimeout(reset);dismiss?.();menu.remove()}
}
