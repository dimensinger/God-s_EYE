import {$,btn,el,icon} from '../local/ui.js'
import {groups,pairs,rolling} from './trends.js'
import {drawChart} from './line-chart.js'

const seconds=ms=>Number.isFinite(ms)?(Math.floor(ms/10)/100).toFixed(2):ms===Infinity?'DNF':'—'
const stamp=new Intl.DateTimeFormat('zh-CN',{month:'numeric',day:'numeric',hour:'2-digit',minute:'2-digit'})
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
      value('windowError','请输入大于 0 的整数。当前曲线仍按 '+n+' 把计算。')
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
    const data=rolling(rows,n,method.value)
    points=data.points
    value('analysisCount',data.total+' 把计时 · '+data.timed+' 把有分段'+(data.excluded?' · 已排除 '+data.excluded+' 把':''))
    display.hidden=points.length===0
    $('analysisEmpty').hidden=!display.hidden
    if(display.hidden){
      value('emptyTitle',data.total?'还差 '+(n-data.total)+' 把计时':'暂无可分析的成绩')
      value('emptyHint',data.total?'当前范围有 '+data.total+' 把可用成绩，可减小平均次数。':
        rows.length?'估时和打乱错误不计入平均。请切换筛选范围或继续训练。':'完成计时后，成绩会自动出现在这里。也可以换个筛选范围。')
      const shorter=$('shorterWindow')
      shorter.hidden=!data.total
      shorter.textContent='按 '+data.total+' 把查看'
      shorter.onclick=()=>setN(data.total)
      current=-1
      return
    }
    const first=points.findIndex(p=>p.row.record_id===selectedId)
    if(first<0)pinned=false
    current=first<0?points.length-1:first
    const ao=method.value==='ao'&&n>=3
    value('methodLabel',ao?'Ao'+n:'均值')
    value('methodNote',ao?'每 '+n+' 把去掉最快和最慢各 '+Math.ceil(.05*n)+' 把，DNF 视为最慢。剩余仍有 DNF 时，曲线在该点断开。':
      (method.value==='ao'?'不足 3 把时使用算术平均。':'')+'每 '+n+' 把取一次算术平均，DNF 不计入分母。')
    const best=points.reduce((best,p)=>Math.min(best,p.value),Infinity)
    value('bestValue',Number.isFinite(best)?'最佳 '+seconds(best):'')
    buildLegend()
    render()
  }
  function buildLegend(){
    legend.replaceChildren()
    const keys=(group==='cfop'?groups:pairs).filter(([key])=>points.some(p=>p.counts[key]))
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
    drawTotal=drawChart($('totalChart'),points,[{key:'total',label:'滑动平均',color:'#2255da',get:p=>p.value}],
      '当前所有窗口均为 DNF，请调整平均次数或筛选范围。',select)
    drawSteps=drawChart($('stageChart'),points,series,
      '还没有分段时间。有完整手序和动作时间的复盘会自动加入。',select)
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
    value('rangeLabel',n===1?'第 '+p.row.num+' 把':'第 '+p.first.num+' – '+p.row.num+' 把')
    value('rangeDate',stamp.format(p.row.stopped_at))
    const link=$('viewSelected')
    link.replaceChildren('查看第 '+p.row.num+' 把',icon('arrow'))
    value('windowValue',seconds(p.value))
    const delta=$('windowDelta'),prev=points[index-n]
    delta.textContent=''
    if(prev&&Number.isFinite(prev.value)&&Number.isFinite(p.value)){
      const diff=(p.value-prev.value)/1000
      delta.textContent=Math.abs(diff)<.005?'与前一组持平':'比前 '+n+' 把'+(diff<0?'快 ':'慢 ')+Math.abs(diff).toFixed(2)+' 秒'
      delta.dataset.direction=diff<-.005?'down':diff>.005?'up':'flat'
    }
    value('sampleCount',p.solves+' / '+n+' 把有分段')
    for(const item of active){
      const time=seconds(item.get(p)),count=p.counts[item.key]||0
      item.time.textContent=time
      item.samples.hidden=!count||count===p.solves
      item.samples.textContent=count+' 把'
      item.button.title=item.label+' · '+count+' 把有数据 · 点击切换曲线'
      item.button.setAttribute('aria-label',item.label+(count?' 平均 '+time+' 秒，'+count+' 个样本':' 暂无数据'))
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
