import {createCube} from '../core/cube.js'
import {el,icon} from '../station/art.js'
import {renderer} from '../adapters/puzzles/333/review/model-renderer.js'

// 界面只列出一个重复单元，进度和三维状态仍按完整手序逐步计算。
function period(moves){
  for(let n=1;n<moves.length;n++)
    if(!(moves.length%n)&&moves.every((m,i)=>m===moves[i%n]))return n
  return moves.length
}
function describe(m){
  const face={U:'顶面',R:'右面',F:'前面',D:'底面',L:'左面',B:'背面'}[m[0]]
  return face+(m.endsWith('2')?'转半圈':m.endsWith("'")?'逆时针':'顺时针')
}
function action(symbol,label){
  const button=el('button')
  button.type='button'
  button.setAttribute('aria-label',label)
  button.title=label
  button.append(icon(symbol))
  return button
}
export function mountGuide(container,moves){
  const count=moves.length
  if(!count)throw Error('缺少示范手序')
  const cube=createCube({order:3,length:count}),states=[cube.home]
  for(const m of moves)states.push(cube.apply(states.at(-1),m))
  if(states.at(-1)!==cube.home)throw Error('示范手序无法回到初始状态')
  const span=period(moves),rounds=count/span
  const root=el('section','eg-guide')
  root.setAttribute('aria-label','魔方跟拧示范')
  const head=el('div','eg-head'),counter=el('span')
  head.append(el('strong','','白顶绿前，保持握姿'),counter)
  const box=el('div','eg-cube')
  const formula=el('div','eg-formula'),step=el('span'),hint=el('span')
  const caption=el('div','eg-caption')
  caption.append(hint,step)
  const tokens=moves.slice(0,span).map(m=>el('span','',m.replace("'","′")))
  formula.append(...tokens)
  if(rounds>1)formula.append(el('small','','× '+rounds))
  const bar=el('div','eg-controls'),prev=action('prev','上一步'),play=action('pause','暂停')
  const next=action('next','下一步'),reset=action('refresh','从头播放'),rate=el('select')
  rate.setAttribute('aria-label','示范速度')
  for(const speed of [.5,.75,1,1.25,1.5])rate.append(new Option(speed+'×',String(speed)))
  rate.value='1'
  bar.append(reset,prev,play,next,rate)
  root.append(head,box,formula,caption,bar)
  container.append(root)
  const scene=renderer(box),canvas=box.querySelector('canvas')
  let position=0,playing=false,frame,lastTime,once=false,done,closed=false
  let lastStep=-1,lastAmount=-1
  function draw(){
    const index=Math.min(count,Math.floor(position)),finished=index===count
    const move=moves[index]
    const t=Math.max(0,Math.min(1,(position-index-.13)/.62))
    const amount=finished?0:t*t*(3-2*t)
    if(index===lastStep&&lastAmount===amount)return
    scene.render({state:states[index],move,amount})
    lastAmount=amount
    if(lastStep===index)return
    lastStep=index
    root.dataset.step=String(index)
    counter.textContent=rounds===1?(once?'跟拧':'循环示范'):'第 '+Math.min(rounds,1+Math.floor(index/span))+' / '+rounds+' 组'
    hint.textContent=finished?'已复原':describe(move)
    step.textContent=Math.min(count,index+1)+' / '+count+' 步'
    tokens.forEach((token,i)=>token.setAttribute('aria-current',String(!finished&&index%span===i)))
  }
  function run(on){
    playing=on
    const label=on?'暂停':'播放'
    play.title=label
    play.setAttribute('aria-label',label)
    play.replaceChildren(icon(on?'pause':'play'))
    cancelAnimationFrame(frame)
    if(playing){
      lastTime=performance.now()
      frame=requestAnimationFrame(tick)
    }
  }
  function tick(now){
    if(closed||!playing)return
    position+=Math.max(0,now-lastTime)*Number(rate.value)/800
    lastTime=now
    if(once&&position>=count){
      position=count
      draw()
      run(false)
      const finish=done
      done=null
      finish?.()
      return
    }
    if(position>=count+1.6)position=0
    draw()
    frame=requestAnimationFrame(tick)
  }
  function start(single,callback){
    if(closed)return
    once=single
    done=callback
    for(const control of bar.children)control.disabled=single
    canvas.inert=single
    scene.reset('D')
    position=0
    lastStep=-1
    draw()
    run(true)
  }
  function seek(delta){
    run(false)
    position=Math.max(0,Math.min(count,Math.floor(position))+delta)
    if(position>count)position=0
    draw()
  }
  prev.onclick=()=>seek(-1)
  next.onclick=()=>seek(1)
  play.onclick=()=>{
    if(!playing&&position>=count)position=0
    run(!playing)
  }
  const restart=()=>start(false)
  reset.onclick=restart
  restart()
  return {
    restart,
    prepare(){start(true);run(false)},
    startOnce:onDone=>start(true,onDone),
    destroy(){
      if(closed)return
      closed=true
      done=null
      cancelAnimationFrame(frame)
      scene.close()
      root.remove()
    }
  }
}
