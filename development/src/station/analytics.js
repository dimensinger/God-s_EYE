import {say,sayDate,sayStored} from '../core/i18n.js'
import {$,btn,el,icon} from '../local/ui.js'
import {groups,pairs,rolling} from './trends.js'
import {drawChart} from './line-chart.js'

const seconds=ms=>Number.isFinite(ms)?(Math.floor(ms/10)/100).toFixed(2):ms===Infinity?'DNF':'—'
const pressed=(node,value)=>node.setAttribute('aria-pressed',String(value))
const value=(id,text)=>{$(id).textContent=text}

export function analysisPage({openReview,back,filter}){
  const page=$('analytics'),display=$('analysisPlots'),input=$('windowN')
  const tools=$('intervals'),tabs=$('stageGroup'),legend=$('stageLegend')
  const method=$('averageMethod'),scope=$('analysisFilter')
  let points=[],current=-1,n=5,rows=[],group='cfop',active=[],drawTotal,drawSteps
  let selectedId,priorFilter,frame=0,focusId=null,pinned=false
  const hidden=new Set()
  scope.replaceChildren(...Array.from($('filter').options,option=>option.cloneNode(true)))
  scope.onchange=()=>filter(scope.value)
  $('backTimer').onclick=back
  $('latestWindow').onclick=()=>{pinned=false;select(points.length-1)}
  $('viewSelected').onclick=()=>{if(points[current])openReview(points[current].row.record_id)}
  const setN=count=>{
    input.value=String(count)
    update()
  }
  for(const count of [5,12,50,100]){
    const button=btn(count,()=>setN(count),'')
    button.dataset.n=count
    tools.append(button)
  }
  for(const b of tabs.children)b.onclick=()=>{
    group=b.dataset.group
    for(const item of tabs.children)pressed(item,item===b)
    buildLegend()
    render()
  }
  input.oninput=()=>{
    if(input.validity.valid&&Number.isSafeInteger(input.valueAsNumber))update()
    else{
      $('windowError').hidden=false
      value('windowError',say('stats.badN',{n}))
      input.setAttribute('aria-invalid','true')
    }
  }
  input.onchange=()=>{if(input.hasAttribute('aria-invalid'))setN(n)}
  input.onkeydown=e=>{if(e.key==='Enter')input.blur()}
  method.onchange=update
  function update(){
    if(page.hidden)return
    n=Number.isSafeInteger(input.valueAsNumber)&&input.valueAsNumber>0?input.valueAsNumber:n
    input.removeAttribute('aria-invalid')
    $('windowError').hidden=true
    for(const b of tools.children)pressed(b,+b.dataset.n===n)
    const ao=method.value==='ao'&&n>=3
    value('windowKind',say(ao?'stats.every':'stats.everyMean'))
    value('windowUnit',say('stats.unit',{n}))
    const data=rolling(rows,n,method.value)
    points=data.points
    value('analysisCount',say(data.excluded?'stats.countExcluded':'stats.count',data))
    display.hidden=points.length===0
    $('analysisEmpty').hidden=!display.hidden
    if(display.hidden){
      value('emptyTitle',data.total?say('stats.short',{n:(n-data.total)}):say('stats.nothing'))
      value('emptyHint',data.total?say('stats.shortHint',{n:data.total}):
        rows.length?say('stats.excludedHint'):say('stats.emptyHint'))
      const shorter=$('shorterWindow')
      shorter.hidden=!data.total
      shorter.textContent=say('stats.viewWith',{n:data.total})
      shorter.onclick=()=>setN(data.total)
      current=-1
      return
    }
    const first=points.findIndex(p=>p.row.record_id===selectedId)
    if(first<0)pinned=false
    current=first<0?points.length-1:first
    value('methodLabel',ao?'Ao'+n:say('stats.meanMethod'))
    value('methodNote',ao?say('stats.methodAo',{n,cut:Math.ceil(.05*n)}):
      say(method.value==='ao'?'stats.methodMeanSmall':'stats.methodMean',{n}))
    const best=points.reduce((best,p)=>Math.min(best,p.value),Infinity)
    value('bestValue',Number.isFinite(best)?say('stats.bestValue',{time:seconds(best)}):'')
    buildLegend()
    render()
  }
  function buildLegend(){
    legend.replaceChildren()
    const keys=(group==='cfop'?groups:pairs).filter(([key])=>points.some(p=>p.counts[key])).map(([key,label,color])=>[key,sayStored(label),color])
    if(keys.every(([key])=>hidden.has(key)))for(const [key] of keys)hidden.delete(key)
    active=keys.map(([key,label,color])=>{
      const marker=el('i')
      marker.style.background=color
      const time=el('b'),samples=el('small')
      const button=btn('',()=>{
        if(hidden.has(key))hidden.delete(key)
        else if(active.filter(item=>!hidden.has(item.key)).length===1){
          for(const item of active)hidden.delete(item.key)
        }else hidden.add(key)
        render()
      },'legend-item')
      button.append(marker,el('span','',label),time,samples)
      button.dataset.stage=key
      legend.append(button)
      return {key,label,color,button,time,samples,get:p=>p.stages[key]}
    })
  }
  function render(){
    if(page.hidden||display.hidden)return
    const series=active.filter(item=>!hidden.has(item.key))
    for(const item of active)pressed(item.button,!hidden.has(item.key))
    drawTotal=drawChart($('totalChart'),points,[{key:'total',label:say('stats.rolling'),color:'#2255da',get:p=>p.value}],
      say('stats.allDnf'),select)
    drawSteps=drawChart($('stageChart'),points,series,
      say('stats.noSplits'),select)
    select(current)
  }
  function select(index,action){
    const p=points[index]
    if(!p||action==='hover'&&(pinned||current===index))return
    if(action==='pin')pinned=true
    if(action==='key')pinned=index!==points.length-1
    current=index
    selectedId=!pinned&&index===points.length-1?null:p.row.record_id
    $('latestWindow').hidden=!pinned&&index===points.length-1
    $('rangeLabel').classList.toggle('pinned',pinned)
    drawTotal(index);drawSteps(index)
    value('rangeLabel',n===1?say('stats.one',{num:p.row.num}):say('stats.span',{from:p.first.num,to:p.row.num}))
    value('rangeDate',sayDate(p.row.stopped_at))
    const link=$('viewSelected')
    link.replaceChildren(say('stats.open',{num:p.row.num}),icon('arrow'))
    value('windowValue',seconds(p.value))
    const delta=$('windowDelta'),prev=points[index-n]
    delta.textContent=''
    if(prev&&Number.isFinite(prev.value)&&Number.isFinite(p.value)){
      const diff=(p.value-prev.value)/1000
      delta.textContent=Math.abs(diff)<.005?say('stats.same',{n}):say(diff<0?'stats.faster':'stats.slower',{n,sec:Math.abs(diff).toFixed(2)})
      delta.dataset.direction=diff<-.005?'down':diff>.005?'up':'flat'
    }
    value('sampleCount',say('stats.withSplits',{n:p.solves,total:n}))
    for(const item of active){
      const time=seconds(item.get(p)),count=p.counts[item.key]||0
      item.time.textContent=time
      item.samples.hidden=!count||count===p.solves
      item.samples.textContent=say('stats.samples',{n:count})
      item.button.title=say('stats.legendTip',{label:item.label,n:count})
      item.button.setAttribute('aria-label',say(count?'stats.legendLabel':'stats.legendEmpty',{label:item.label,time,n:count}))
    }
  }
  const resize=new ResizeObserver(()=>{
    if(!page.hidden&&!display.hidden){
      cancelAnimationFrame(frame)
      frame=requestAnimationFrame(render)
    }
  })
  for(const id of ['totalChart','stageChart'])resize.observe($(id))
  function refresh(shown){
    if(page.hidden)return
    if(priorFilter!==$('filter').value)selectedId=null
    scope.value=priorFilter=$('filter').value
    rows=shown
    update()
  }
  return {
    refresh,
    get visible(){return !page.hidden},
    show(visible){
      page.hidden=!visible
      $('practice').hidden=visible
      pressed($('openAnalysis'),visible)
      if(visible){
        focusId=document.activeElement?.id
        page.scrollTop=0
        $('backTimer').focus({preventScroll:true})
        page.scrollIntoView({block:'nearest'})
      }else{
        cancelAnimationFrame(frame)
        points=[];rows=[];pinned=false
        selectedId=null
        const node=focusId==='trend'?$('trend'):$('openAnalysis')
        node.focus({preventScroll:true});node.blur()
        $('practice').scrollIntoView({block:'nearest'})
      }
    }
  }
}
