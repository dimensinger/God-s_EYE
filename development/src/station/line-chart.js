// 原生 SVG。两个图共用相同的横坐标和当前选中的训练窗口，缩放后重新取刻度。
import {say,sayStored} from '../core/i18n.js'
const ns='http://www.w3.org/2000/svg'
function svg(name,attrs={},text){
  const node=document.createElementNS(ns,name)
  for(const [key,val] of Object.entries(attrs))node.setAttribute(key,val)
  if(text!=null)node.textContent=text
  return node
}
function range(points,series){
  let min=Infinity,max=-Infinity
  for(const point of points)for(const item of series){
    const y=item.get(point)
    if(Number.isFinite(y)){min=Math.min(min,y);max=Math.max(max,y)}
  }
  if(!Number.isFinite(min))return null
  const margin=Math.max(10,(max-min)*.08,min===max?min*.08:0)
  min=Math.max(0,min-margin)
  max+=margin
  const raw=(max-min)/4
  const order=10**Math.floor(Math.log10(raw))
  const step=[1,1.5,2,2.5,3,4,5,6,8,10].map(n=>n*order).find(n=>n>=raw)||order*10
  return {min:Math.floor(min/step)*step,max:Math.ceil(max/step)*step,step}
}

export function drawChart(host,points,series,emptyText,select){
  host.replaceChildren()
  host.onpointermove=host.onpointerdown=host.onkeydown=null
  host.removeAttribute('tabindex')
  for(const key of ['role','aria-valuemin','aria-valuemax','aria-valuenow','aria-valuetext'])host.removeAttribute(key)
  const domain=range(points,series)
  if(!domain){
    const text=document.createElement('p')
    text.className='plot-message'
    text.textContent=emptyText
    host.append(text)
    return ()=>{}
  }
  const {min,max,step}=domain
  const w=host.clientWidth,h=host.clientHeight
  const precision=step>=1000&&step%1000===0?0:step%100===0?1:step%10===0?2:3
  const tick=n=>(n/1000).toFixed(precision)
  const left=Math.max(42,11+tick(max).length*7),right=w-23,top=13,bottom=h-29
  const last=points.length-1
  const x=i=>last?left+i*(right-left)/last:(left+right)/2
  const y=value=>bottom-(value-min)*(bottom-top)/(max-min)
  const root=svg('svg',{viewBox:'0 0 '+w+' '+h,'aria-hidden':'true'})
  const line=(x1,y1,x2,y2,cls)=>svg('line',{x1,y1,x2,y2,class:cls})
  for(let value=min;value<=max+step*.001;value+=step){
    root.append(line(left,y(value),right,y(value),'axis-line'),
      svg('text',{x:left-10,y:y(value)+4,'text-anchor':'end'},tick(value)))
  }
  const divisions=Math.max(1,Math.min(last,Math.floor((right-left)/(w<420?75:105))))
  for(let j=0;j<=(last?divisions:0);j++){
    const i=Math.round(j*last/divisions)
    root.append(svg('text',{x:x(i),y:h-6,'text-anchor':'middle'},'#'+points[i].row.num))
  }
  const cursor=line(0,top,0,bottom,'plot-cursor')
  root.append(cursor)
  const markers=[]
  for(const item of series){
    const commands=[]
    let pen=false
    for(let i=0;i<=last;i++){
      const value=item.get(points[i])
      if(!Number.isFinite(value)){
        if(value===Infinity)root.append(svg('path',{d:'M'+(x(i)-3)+' '+top+'h6l-3 5Z',fill:'#be572e'}))
        pen=false
        continue
      }
      const sx=x(i).toFixed(2),sy=y(value).toFixed(2)
      commands.push((pen?'L':'M')+sx+' '+sy)
      if(last<24||!pen&&!Number.isFinite(points[i+1]&&item.get(points[i+1]))){
        root.append(svg('circle',{cx:sx,cy:sy,r:2.5,fill:item.color}))
      }
      pen=true
    }
    root.append(svg('path',{d:commands.join(''),class:'plot-path',stroke:item.color,
      'stroke-width':series.length===1?2.4:2,'data-line':item.key}))
    const dot=svg('circle',{r:4.4,'stroke-width':2,stroke:'white',fill:item.color})
    markers.push([dot,item])
  }
  root.append(...markers.map(([m])=>m))
  host.append(root)
  const scrub=(e,action)=>{
    const ratio=(e.clientX-host.getBoundingClientRect().left-left)/(right-left)
    select(Math.round(Math.max(0,Math.min(1,ratio))*last),action)
  }
  host.onpointerdown=e=>{if(e.button===0&&e.isPrimary)scrub(e,'pin')}
  host.onpointermove=e=>{
    if(e.pointerType!=='touch'||e.buttons)scrub(e,e.buttons?'pin':'hover')
  }
  host.tabIndex=0
  host.setAttribute('role','slider')
  host.setAttribute('aria-valuemin','1')
  host.setAttribute('aria-valuemax',String(points.length))
  let current
  host.onkeydown=e=>{
    const move={ArrowLeft:current-1,ArrowRight:current+1,Home:0,End:last}[e.key]
    if(move!=null){e.preventDefault();select(Math.max(0,Math.min(move,last)),'key')}
  }
  return index=>{
    current=index
    cursor.setAttribute('x1',x(index));cursor.setAttribute('x2',x(index))
    const point=points[index],spoken=[say('stats.one',{num:point.row.num})]
    for(const [dot,item] of markers){
      const value=item.get(point)
      const visible=Number.isFinite(value)
      dot.setAttribute('visibility',visible?'visible':'hidden')
      if(visible){dot.setAttribute('cx',x(index));dot.setAttribute('cy',y(value))}
      spoken.push(sayStored(item.label)+' '+(visible?say('stats.spokenSec',{n:(value/1000).toFixed(2)}):value===Infinity?'DNF':say('stats.noData')))
    }
    host.setAttribute('aria-valuenow',String(index+1))
    host.setAttribute('aria-valuetext',spoken.join(say('list.spoken')))
  }
}
