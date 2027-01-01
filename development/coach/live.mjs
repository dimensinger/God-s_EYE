import {Vision,watch} from './vision/camera.mjs'
import {TurnTracker} from './vision/turns.mjs'
import {$} from './ui.mjs'
import {fmt} from './cube.mjs'

export function livePractice({video,state,context,onMoves,onError}){
  const vision=context?.vision||new Vision()
  // The regular build keeps the production policy. An explicit bench build
  // changes only the camera tracker, never the review, model or lesson.
  const options=typeof COACH_COUPLING==='number'?{...context,coupling:COACH_COUPLING}:context
  const tracker=new TurnTracker(state,options)
  const status=$('trackStatus'),last=$('justTurned')
  let stopped=false,stopWatch,lastSeen=-Infinity,steadyAt=-Infinity,lastKnown=-Infinity
  let waitingSince=null,recoveredUntil=-Infinity
  last.textContent=''
  function show(note,kind='ok'){
    if(note===status.textContent)return
    status.textContent=note
    status.parentNode.dataset.kind=kind
  }
  const stop=()=>{
    if(stopped)return
    stopped=true;stopWatch?.();vision.close()
    document.removeEventListener('visibilitychange',onVisibility)
    video.removeEventListener('pause',onPause)
  }
  const fail=err=>{if(!stopped){stop();onError(err)}}
  function onPause(){
    if(!stopped)show('相机暂停，请重新对准魔方','warning')
  }
  function onVisibility(){
    tracker.gap()
    waitingSince=null
    lastSeen=steadyAt=lastKnown=-Infinity
    if(!document.hidden)show('重新确认魔方，请稍停','wait')
  }
  function receive(frame){
    if(stopped||document.hidden)return
    const {status:q,actions,state:next,recovered,anchored,seen}=tracker.read(frame)
    if(q==='stale')return
    const t=frame.t
    if(q==='commit'){
      if(!onMoves(actions,next,recovered)){stop();return}
      recoveredUntil=recovered?t+2:-Infinity
      last.textContent=actions.map(fmt).join(' ')
    }
    if(q==='steady'||q==='commit'){
      steadyAt=lastKnown=lastSeen=t
      waitingSince=null
      show(t<recoveredUntil?'已对齐 · 补记等效转动':'跟踪中')
      return
    }
    if(q==='lost'){
      if(t-lastSeen>.53)show('未看到魔方，请移回镜头','warning')
      return
    }
    lastSeen=t
    if(q==='limited'){
      if(t-lastKnown>.53)show('请多露出一面','warning')
      return
    }
    lastKnown=t
    waitingSince??=t
    if(t-waitingSince>8)show('仍未对齐，点「重扫」重新录入','warning')
    else if(q==='unsure'||t-waitingSince>1.45){
      last.textContent=''
      if(!anchored)show('先别拧层，露出相邻两面的中心','warning')
      else if(seen<12)show('稳住半秒，已核对 '+seen+' 格','wait')
      else show('整颗翻到另一面，停半秒','warning')
    }
    else if(t-steadyAt>.4)show('正在确认转动…','wait')
  }
  show('正在接入相机…','wait')
  document.addEventListener('visibilitychange',onVisibility)
  video.addEventListener('pause',onPause)
  Promise.all([video.play(),vision.start()]).then(()=>{
    if(stopped)return
    show('请让魔方保持在画面里','wait')
    stopWatch=watch(video,vision,receive,fail,24)
  }).catch(fail)
  return {stop}
}
