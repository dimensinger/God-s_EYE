import {say} from '../../../../core/i18n.js'
import {el} from '../../../../station/art.js'
import {clock} from '../../../../station/timing.js'

const clamp=(x,a,b)=>Math.min(b,Math.max(a,x))

// 刻度按两条原片各自的时间定位，不把章节位置或原生滑块量化到 0.1 秒。
export function timeScale(rail,range,seek){
  let duration=Number(range.max)
  const canvas=el('canvas','ll-scale'),hint=el('output','ll-hint')
  canvas.setAttribute('aria-hidden','true')
  hint.hidden=true
  rail.append(canvas,hint)
  range.setAttribute('aria-description',say('model.arrows'))
  const ctx=canvas.getContext('2d')
  function draw(){
    duration=Number(range.max)
    if(!(duration>0&&Number.isFinite(duration)))return
    const {width:w,height:h}=canvas.getBoundingClientRect()
    if(!w||!h)return
    const density=window.devicePixelRatio||1
    canvas.width=Math.round(w*density);canvas.height=Math.round(h*density)
    ctx.scale(canvas.width/w,canvas.height/h)
    const dx=w/(duration*10)
    // 以十分之一秒为整数单位，避免重复累加小数造成刻度漂移。
    const steps=[1,2,5,10,20,50,100,200,500,1000,2000,5000,10000]
    const label=steps.find(n=>n*dx>=(duration>=60?44:31))||10000
    const minor=steps.find(n=>n*dx*density>=1.5)||10000
    ctx.font='10px Menlo,Consolas,monospace'
    ctx.textAlign='center'
    for(let i=0;i<=duration*10;i+=minor){
      const x=i*dx,whole=i%10===0,half=i%5===0
      ctx.fillStyle=whole?'#73839d':half?'#929fb5':'#b9c5d7'
      ctx.fillRect(Math.round(x*density)/density,0,1,whole?8:half?6:3)
      if(i%label)continue
      const text=clock(i*100,1),pad=ctx.measureText(text).width/2
      if(i&&x+pad>w+5)continue
      ctx.fillStyle='#627087'
      ctx.fillText(text,clamp(x,pad,w-pad),h-2)
    }
  }
  const observer=new ResizeObserver(draw)
  observer.observe(canvas)
  const lengthChange=new MutationObserver(draw)
  lengthChange.observe(range,{attributes:true,attributeFilter:['max']})
  let timeout
  function show(t){
    clearTimeout(timeout)
    hint.textContent=clock(Math.round(t*10)*100,1)
    hint.hidden=false
    hint.style.left=clamp(t/duration*rail.clientWidth,23,rail.clientWidth-23)+'px'
  }
  function hide(){hint.hidden=true}
  function point(e){
    const box=canvas.getBoundingClientRect()
    const t=clamp((e.clientX-box.left)/box.width,0,1)*duration
    return clamp(Math.round(t*10)/10,0,duration)
  }
  canvas.onpointerdown=e=>{
    if(!e.isPrimary||e.button!==0)return
    e.preventDefault()
    canvas.setPointerCapture(e.pointerId)
    range.focus({preventScroll:true})
    const t=point(e)
    seek(t);show(t)
  }
  canvas.onpointermove=e=>{
    const t=point(e)
    if(canvas.hasPointerCapture(e.pointerId))seek(t)
    show(t)
  }
  canvas.onpointerleave=canvas.onlostpointercapture=range.onpointerleave=range.onblur=hide
  range.onpointermove=e=>show(point(e))
  range.onkeydown=e=>{
    if(!['ArrowLeft','ArrowRight'].includes(e.key))return
    e.preventDefault()
    const t=clamp(Number(range.value)+(e.key==='ArrowRight' ? .1 : -.1),0,duration)
    seek(t);show(t)
    timeout=setTimeout(hide,900)
  }
  return ()=>{
    observer.disconnect();lengthChange.disconnect()
    clearTimeout(timeout)
    range.onkeydown=range.onpointermove=range.onpointerleave=range.onblur=null
    canvas.remove();hint.remove()
  }
}
