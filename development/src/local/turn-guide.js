import {el} from '../station/art.js'
import {home,identity,names,palette} from '../adapters/puzzles/333/blind/bld-cube.js'
import {relativeTurn} from '../adapters/puzzles/333/review/view-math.js'
import {renderer} from '../adapters/puzzles/333/review/model-renderer.js'

// 按镜头看到的方向，依次把右面转到前方、再把底面转到前方。
// 贴纸置换和插值动画都使用复盘播放器的右手坐标系。
const turns=['y','y','y','y','x','x','x','x']
const states=[home]
let indices=identity
for(const move of turns){
  indices=relativeTurn(indices,move)
  states.push(Array.from(indices,i=>home[i]).join(''))
}

function label(face,where){
  const tag=el('span'),dot=el('i')
  dot.style.background=palette[face]
  tag.append(dot,names[face]+where)
  return tag
}

export function mountTurnGuide(container){
  const root=el('section','turn-guide')
  const header=el('div','tg-header'),action=el('strong'),index=el('span')
  const stage=el('div','tg-stage'),target=el('div','tg-target')
  header.append(action,index)
  root.append(header,stage,target)
  root.setAttribute('aria-label','整方翻转示范')
  root.setAttribute('aria-live','polite')
  root.setAttribute('aria-atomic','true')
  container.append(root)
  const scene=renderer(stage)
  // 固定机位，防止拖动预览后示范与镜头图像的左右关系发生变化。
  stage.inert=true
  stage.setAttribute('aria-hidden','true')
  let step=-1,started=0,animation=0,last=-1,closed=false
  function animate(now){
    if(closed)return
    const time=Math.max(0,now-started)%2700
    const fraction=Math.max(0,Math.min(1,(time-350)/1500))
    // 在起点和终点停留，翻转过程中限帧，为相机推理留出时间。
    const n=Math.round(fraction*36)
    if(last!==n){
      const t=n/36
      scene.render({state:states[step-1],move:turns[step-1],amount:t*t*(3-2*t)})
      last=n
    }
    animation=requestAnimationFrame(animate)
  }
  function setStep(value){
    if(closed||step===value)return
    if(!Number.isInteger(value)||value<0||value>turns.length)throw Error('无效的整方翻转步骤')
    cancelAnimationFrame(animation)
    step=value
    root.dataset.step=String(step)
    const pose=states[step],move=turns[step-1]
    action.textContent=!step?'白顶绿前，红面在右':move==='y'?'整颗左转 90°':'整颗上翻 90°'
    index.textContent=step?step+' / '+turns.length:'起始姿势'
    target.replaceChildren(label(pose[4],'面朝上'),label(pose[22],'面朝镜头'))
    if(!step){
      scene.render({state:home})
      return
    }
    started=performance.now()
    last=-1
    animate(started)
  }
  setStep(0)
  return {setStep,destroy(){
    if(closed)return
    closed=true
    cancelAnimationFrame(animation)
    scene.close()
    root.remove()
  }}
}
