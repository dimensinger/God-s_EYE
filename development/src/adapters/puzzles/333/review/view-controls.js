// 识别结果属于原记录，记法是浏览器偏好，模型始终使用同一条规范手序。
import {say} from '../../../../core/i18n.js'
import {el,btn,select,toast} from '../../../../local/ui.js'
import {codeTitle,positionOptions} from '../../../../local/labels.js'
import {FRAMES,position} from './view-math.js'
import {formatPath,relativePath} from './relative.js'

const labeled=(caption,node)=>{
  const label=el('label','view-choice',caption)
  label.append(node)
  return label
}
function toggleGroup(label,values,value,update){
  const box=el('div','mode')
  box.setAttribute('role','group')
  box.setAttribute('aria-label',label)
  function selected(v){
    for(const b of box.children)b.setAttribute('aria-pressed',String(v===b.value))
  }
  for(const [key,word] of values){
    const b=btn(word,async()=>{
      if(b.getAttribute('aria-pressed')==='true')return
      await update(key)
      selected(key)
    },'')
    b.value=key;box.append(b)
  }
  selected(value)
  return box
}
export function viewControls(content,row,store,{change,refreshLabels,measure}){
  const side=position(row.cameraSide||store.cfg.cameraSide)
  const notation=store.cfg.wideNotation==='r'?'r':'Rw'
  const wrap=el('div','view-controls')
  const trace=row.result?.viewTrace
  if(!trace&&!measure)return null
  content.append(wrap)
  if(!trace){
    const start=btn(say('view.detect'),()=>measure(start,side),'light')
    start.id='measurePose'
    start.title=say('view.detectTip')
    const hint=el('span','view-hint',say('view.oldVideo'))
    wrap.append(start,hint)
    return null
  }
  let path
  try{
    path=relativePath(row,{side,hold:row.startHold,expand:!!row.expandWide,notation})
  }catch(e){console.warn('持方校验失败',e.message)}
  if(!path){
    wrap.append(el('span','view-hint',say('view.noEvidence')))
    return null
  }
  const raw=row.absoluteView===true
  const switcher=toggleGroup(say('view.frame'),[['relative',say('view.solver')],['original',row.mode==='blind'?say('view.lettering'):say('view.wg')]],
    raw?'original':'relative',key=>change({absoluteView:key==='original'}))
  switcher.id='viewMode';wrap.append(switcher)
  if(raw)return null
  const spot=select(positionOptions(),side,async v=>{
    try{await change({cameraSide:v,startHold:''})}
    catch(e){spot.value=side;toast(e.message)}
  })
  spot.id='reviewSide';spot.setAttribute('aria-label',say('view.camera'))
  const choices=FRAMES.map(g=>[g.top+g.front,codeTitle(g)])
  const auto=choices.find(([key])=>key===path.auto)[1]
  const hold=select([['',say('view.auto',{orientation:auto})],...choices],row.startHold||'',async v=>{
    try{await change({startHold:v})}
    catch(e){hold.value=row.startHold||'';toast(e.message)}
  })
  hold.id='reviewHold';hold.setAttribute('aria-label',say('view.start'))
  hold.title=say('view.startTip')
  wrap.append(labeled(say('view.cameraShort'),spot),labeled(say('view.startShort'),hold))
  const style=toggleGroup(say('settings.wide'),[['Rw','Rw'],['r','r']],notation,async v=>{
    await store.configure({wideNotation:v})
    formatPath(path,v)
    refreshLabels()
  })
  style.id='wideNotation'
  const notationBox=el('div','view-choice',say('view.wideShort'))
  notationBox.append(style)
  const expand=el('input');expand.type='checkbox';expand.id='expandWide';expand.checked=!!row.expandWide
  expand.onchange=async()=>{
    try{await change({expandWide:expand.checked})}catch(e){expand.checked=!!row.expandWide;toast(e.message)}
  }
  const option=el('label','view-choice expand-wide')
  option.append(expand,document.createTextNode(say('view.expand')))
  option.title=say('view.expandTip')
  if(row.expandWide||path.events.some(e=>e.coupled))wrap.append(option)
  wrap.insertBefore(notationBox,option.parentElement?option:null)
  if(path.weak||path.uncertain){
    const flag=el('span','view-flag',path.hz<15?say('view.lowFps'):path.weak?say('view.checkRotations'):say('view.checkDotted'))
    flag.title=say('view.flagTip')
    wrap.append(flag)
  }
  return path
}
