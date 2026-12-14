// 识别结果属于原记录，记法是浏览器偏好，模型始终使用同一条规范手序。
import {el,btn,select,toast} from '../../../../local/ui.js'
import {FRAMES,position,positions} from './view-math.js'
import {codeTitle} from '../blind/bld-cube.js'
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
    const start=btn('补识别转体',()=>measure(start,side),'light')
    start.id='measurePose'
    start.title='从本地原片提取持方，保留已解出的原始手序和分段'
    const hint=el('span','view-hint','旧录像 · 仅补充持方，保留原手序')
    wrap.append(start,hint)
    return null
  }
  let path
  try{
    path=relativePath(row,{side,hold:row.startHold,expand:!!row.expandWide,notation})
  }catch(e){console.warn('持方校验失败',e.message)}
  if(!path){
    wrap.append(el('span','view-hint','持方证据不足 · 显示原手序'))
    return null
  }
  const raw=row.absoluteView===true
  const switcher=toggleGroup('手序坐标系',[['relative','选手视角'],['original',row.mode==='blind'?'编码视角':'白顶绿前']],
    raw?'original':'relative',key=>change({absoluteView:key==='original'}))
  switcher.id='viewMode';wrap.append(switcher)
  if(raw)return null
  const spot=select(Object.entries(positions),side,async v=>{
    try{await change({cameraSide:v,startHold:''})}
    catch(e){spot.value=side;toast(e.message)}
  })
  spot.id='reviewSide';spot.setAttribute('aria-label','相机位置')
  const choices=FRAMES.map(g=>[g.top+g.front,codeTitle(g)])
  const auto=choices.find(([key])=>key===path.auto)[1]
  const hold=select([['','自动 · '+auto],...choices],row.startHold||'',async v=>{
    try{await change({startHold:v})}
    catch(e){hold.value=row.startHold||'';toast(e.message)}
  })
  hold.id='reviewHold';hold.setAttribute('aria-label','起手朝向')
  hold.title='第一步前实际朝上的颜色和面向选手的颜色'
  wrap.append(labeled('机位',spot),labeled('起手',hold))
  const style=toggleGroup('双层记法',[['Rw','Rw'],['r','r']],notation,async v=>{
    await store.configure({wideNotation:v})
    formatPath(path,v)
    refreshLabels()
  })
  style.id='wideNotation'
  const notationBox=el('div','view-choice','双层')
  notationBox.append(style)
  const expand=el('input');expand.type='checkbox';expand.id='expandWide';expand.checked=!!row.expandWide
  expand.onchange=async()=>{
    try{await change({expandWide:expand.checked})}catch(e){expand.checked=!!row.expandWide;toast(e.message)}
  }
  const option=el('label','view-choice expand-wide')
  option.append(expand,document.createTextNode('展开'))
  option.title='将可能同时发生的双层转动拆成转体和单层动作，便于核对'
  if(row.expandWide||path.events.some(e=>e.coupled))wrap.append(option)
  wrap.insertBefore(notationBox,option.parentElement?option:null)
  if(path.weak||path.uncertain){
    const flag=el('span','view-flag',path.hz<15?'低帧率 · 转体待核':path.weak?'转体待核':'虚线待核')
    flag.title='持方由画面估计。带虚线的动作可能受遮挡、时间间隔或低帧率影响。'
    wrap.append(flag)
  }
  return path
}
