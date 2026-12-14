import {$,el,btn,icon,select,saveFile,toast} from '../../../../local/ui.js'
import {position,positions} from './view-math.js'
import {codeTitle} from '../blind/bld-cube.js'
import {reconstruction,cameraPath,animationPlan} from './export-path.js'
import {exportRenderer} from './model-renderer.js'
import {encodeModel,mp4Support,formats,frameSchedule} from './model-video.js'

async function clipboard(text){
  try{await navigator.clipboard.writeText(text);return true}catch{}
  const area=el('textarea','copy-recovery')
  area.setAttribute('aria-label','打乱和分段复盘')
  area.readOnly=true;area.value=text
  $('content').prepend(area)
  area.focus({preventScroll:true});area.select()
  let done=false
  try{done=document.execCommand('copy')}catch{}
  if(done)area.remove()
  else{
    area.scrollIntoView({block:'center'})
    area.onblur=()=>area.remove()
    toast('浏览器限制了剪贴板，文字已选中，请按 ⌘C 或 Ctrl+C')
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
  const head=el('div','export-title'),h=el('h2','','导出模型动画')
  h.id='exportTitle'
  const x=btn('',()=>close(),'icon')
  x.append(icon('close'));x.setAttribute('aria-label','关闭导出')
  head.append(h,x)
  const area=el('div','export-layout'),pane=el('div','export-preview')
  const canvas=el('canvas');canvas.width=canvas.height=448
  canvas.setAttribute('aria-label','模型动画预览')
  const context=canvas.getContext('2d',{alpha:false})
  const slider=el('input','export-range');slider.type='range';slider.min=0;slider.step='any';slider.value=0
  slider.setAttribute('aria-label','预览位置')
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
  const options=hasPose?Object.entries(positions).map(([key,v])=>[key,'选手视角 · '+v[0]+'机位'+
    (key==='front'?'（近选手）':key==='back'?'（对面）':'')]):[]
  options.push(['absolute','白顶绿前'])
  const view=select(options,hasPose?current:'absolute',()=>refresh(true))
  view.id='exportView';view.setAttribute('aria-label','导出视角')
  const type=choice('exportFormat','文件格式',[['mp4','MP4'],['gif','GIF']],format,v=>{format=v;refresh()})
  const style=choice('exportStyle','模型显示',[['full','完整'],['shadow','阴影']],shadow?'shadow':'full',v=>{shadow=v==='shadow';refresh()})
  fields.append(stacked('视角',view),stacked('模型显示',style.node),stacked('文件格式',type.node))
  area.append(pane,fields)
  const info=el('div','export-spec'),extra=el('p','export-footnote')
  const alert=el('p','dialog-alert');alert.setAttribute('role','alert')
  const bar=el('progress','export-progress');bar.max=1;bar.hidden=true
  bar.setAttribute('aria-label','导出进度')
  const footer=el('div','export-footer')
  const state=el('span','export-state');state.setAttribute('role','status')
  const cancel=btn('取消',()=>{if(job){job.abort();cancel.disabled=true}else close()})
  const submit=btn('导出 MP4',save,'primary')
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
    submit.textContent='导出 '+format.toUpperCase()
    submit.disabled=false;alert.textContent='';state.textContent=''
    bar.hidden=true;cancel.textContent='取消'
    try{
      if(changed||!plan){
        const selected=path(view.value)
        if(view.value!=='absolute'&&!selected)throw Error('该机位无法确定起手朝向，请选择其他机位')
        plan=animationPlan(row,selected)
        slider.max=String(plan.duration)
      }
      const {size,fps}=formats[format]
      const seconds=frameSchedule(plan.duration,fps).count/fps
      const first=codeTitle({top:plan.first[0],front:plan.first[1]})
      info.textContent=[first,size+' × '+size,fps+' FPS',seconds.toFixed(2)+' 秒'].join('  ·  ')
      const notes=[row.result.ok?'首步前、复原后各保留 1 秒。':'部分复盘，首步前、末步后各保留 1 秒。']
      if(!hasPose&&!row.demo)notes.push($('measurePose')?'补识别转体后可选机位。':'没有可用的持方数据。')
      if(plan.estimated)notes.push('缺少时间戳，按匀速播放。')
      extra.textContent=notes.join('')
      draw()
    }catch(e){plan=null;info.textContent='';alert.textContent=e.message;submit.disabled=true}
  }
  function busy(on){
    for(const control of fields.querySelectorAll('button,select'))control.disabled=on||control.dataset.unsupported==='true'
    slider.disabled=submit.disabled=on
    cancel.textContent=on?'停止':ready?'完成':'取消'
    cancel.disabled=false
    bar.hidden=!on
  }
  async function save(){
    if(!plan||job||closed)return
    const name='GodsEye-'+(row.demo?'demo':row.num)+'-'+(view.value==='absolute'?'白顶绿前':positions[view.value][0]+'机位')+'-'+(shadow?'阴影':'完整')+'.'+format
    if(ready){saveFile(ready,name);return}
    const previewTime=slider.value
    job=new AbortController()
    const signal=job.signal
    alert.textContent=''
    bar.value=0;state.textContent='准备画面…'
    busy(true)
    try{
      const blob=await encodeModel(plan,{format,shadow,signal,progress:(fraction,image)=>{
        if(signal.aborted||closed)return
        bar.value=fraction;state.textContent='正在导出 '+Math.floor(fraction*100)+'%'
        slider.value=String(fraction*plan.duration);show(image)
      }})
      if(signal.aborted||closed)return
      ready=blob
      saveFile(blob,name)
      state.textContent='已生成 · '+(blob.size/1048576).toFixed(2)+' MB'
      submit.textContent='再次保存'
    }catch(e){
      if(signal.aborted)state.textContent='已停止'
      else{
        state.textContent=''
        alert.textContent=(e.message||'未能导出动画')+(format==='mp4'?'，可改用 GIF。':'')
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
    b.dataset.unsupported='true';b.disabled=true;b.title='浏览器不支持本地 H.264 编码'
    if(!job)type.set('gif')
  })
  return close
}

export function exportActions(row,cfg,relative,player){
  const menu=el('div','replay-actions')
  let dismiss=null,reset
  const label=el('span','','复制复盘')
  const copy=btn('',async()=>{
    if(!await clipboard(reconstruction(row,relative)))return
    label.textContent='已复制'
    clearTimeout(reset)
    reset=setTimeout(()=>{label.textContent='复制复盘'},1800)
  },'light')
  copy.id='copyReplay';copy.title='复制打乱公式和分段复盘';copy.append(icon('copy'),label)
  const movie=btn('',()=>{
    player?.pause()
    dismiss?.()
    dismiss=videoPanel(row,cfg,relative)
  },'primary')
  movie.id='exportModel';movie.append(icon('download'),el('span','','导出动画'))
  menu.append(copy,movie)
  $('dismiss').before(menu)
  return ()=>{clearTimeout(reset);dismiss?.();menu.remove()}
}
