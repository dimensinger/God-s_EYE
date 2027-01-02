import {videoHealth} from '../capture/video-health.js'
import {classic,installed,puzzleOf,puzzleId,targetOf,decoderFor,visual,samePractice} from '../core/projects.js'
import {Gan} from '../adapters/puzzles/333/smart/gan.js'
import {clock,Timer,trimmed} from '../station/timing.js'
import {digits,trend} from '../station/art.js'
import {Camera} from '../capture/camera.js'
import {sourceTags} from '../capture/devices.js'
import {diagnosticSelection} from './diagnostic-export.js'
import {Ledger,SessionLedger,space,storedBytes,withJob} from '../storage/ledger.js'
import {Processor} from '../core/client.js'
import {Details,active,badge} from './details.js'
import {finish,analyze,solved} from '../adapters/puzzles/333/review/phases.js'
import {practiceModes,groupKey,editGroups} from '../storage/practice-groups.js'
import {editScramble,importPanel,settingsPanel,storagePanel,groupPanel,deleteGroupPanel} from './panels.js'
import {analysisPage} from '../station/analytics.js'
import {filtered,eligible} from '../station/trends.js'
import {Inspection,ScrambleProgress} from '../adapters/puzzles/333/vision/inspect.js'
import {ScrambleGate} from '../adapters/puzzles/333/vision/state-match.js'
import {checkText} from '../adapters/puzzles/333/vision/check.js'
import {$,el,icons,modal,toast} from './ui.js'

import {blindSetup} from '../adapters/puzzles/333/blind/bld-setup.js'
import {defaultScheme,validScheme,codeTitle,sticker,labelAt,planName} from '../adapters/puzzles/333/blind/bld-cube.js'
import {example} from '../adapters/puzzles/333/blind/bld-examples.js'
import {finishBlind} from '../adapters/puzzles/333/blind/bld-finish.js'
async function station(){
  modal.bind();icons()
  const store=await new Ledger().open().catch(()=>new SessionLedger())
  if(store.temporary){
    $('diskLabel').classList.add('temporary')
    toast('浏览器禁止存储。成绩仅在此窗口有效，刷新前请导出。')
  }
  let scheme
  try{scheme=validScheme(store.cfg.blindScheme)}catch{scheme=defaultScheme()}
  const groupPicker=$('practiceGroup'),strip=$('groupStrip')
  let groups=await store.listGroups()
  const stored=groups.find(g=>g.id===store.cfg.activeGroup)
  let currentGroup=stored&&installed(stored)?stored:groups.find(g=>g.mode===store.cfg.mode&&installed(g))||groups.find(installed)
  if(stored&&!installed(stored))toast('当前版本缺少 '+puzzleId(stored)+' 模块。成绩仍保留，已切到可用分组。')
  let switching=false,readVersion=0
  let records=[],target,mode=currentGroup.mode,lastId,frame,reporting={},size=100,finishCapture
  function showBasis(){
    $('blindBasis').textContent=codeTitle(scheme)+' · '+planName(scheme)+' · 棱 '+sticker(scheme.edgeBuffer)+' / 角 '+sticker(scheme.cornerBuffer)
    $('blindBasis').title='棱 '+labelAt(scheme,scheme.edgeBuffer)+' · 角 '+labelAt(scheme,scheme.cornerBuffer)+' · 打乱仍按白顶绿前'
  }
  $('blindSettings').onclick=()=>blindSetup(scheme,async(next,custom)=>{
    await store.configure({blindScheme:next,...(custom?{blindCustom:custom}:{})})
    scheme=next;showBasis()
  },store.cfg.blindCustom)
  const demo=dnf=>mode==='blind'?detail.draw(example(scheme,!!dnf),null):detail.sample()
  $('blindSample').onclick=()=>demo(false).catch(e=>toast(e.message))
  const progress=new Map(),inFlight=new Set(),saving=new Set()
  const channel=!store.temporary&&typeof BroadcastChannel==='function'?new BroadcastChannel('GodsEYE.modular.v1.changes'):null
  let detail,inspection,tracking,verified,gate,track,blocked=false,blockedAt=null,settling=false
  const gan=new Gan(()=>{if(mode==='smart')smartStatus()})
  const liveVision=()=>classic(currentGroup)&&visual(currentGroup)
  function showEngine(){
    const indicator=$('engineStatus'),meta=reporting
    if(!liveVision()){
      const plugin=decoderFor(currentGroup)
      indicator.dataset.state=plugin?'ready':''
      indicator.querySelector('span').textContent=mode==='smart'?'智能魔方':plugin?'录像复盘':'计时与录像'
      indicator.title=plugin?.label||'本机设置与设备信息'
      return
    }
    indicator.dataset.state=meta.loading?'busy':meta.error?'error':meta.provider?'ready':''
    indicator.querySelector('span').textContent=meta.loading?'准备模型':meta.error?'引擎异常':
      meta.provider==='webgpu'?'WebGPU · 本机':meta.provider==='wasm'?'CPU · 本机':meta.providerLabel||'本机解算'
    indicator.title=meta.error||meta.reason||meta.adapter||'本地计算设置'
  }
  const processor=new Processor({
    preference:()=>store.cfg.provider,
    status:meta=>{reporting=meta;showEngine()},
    points:data=>{
      if(!liveVision())return
      camera.showPoints(data)
      const time=performance.now()/1000
      if(inspection&&timer.phase==='inspection'){
        const stamp=data.live?timer.observation/1000+data.stamp:data.stamp
        if(stamp>=timer.observation/1000&&time-stamp<1.6)showCheck(inspection.add(data.grid,stamp))
        if(guarding()&&gate.status(stamp)==='wrong'){
          // 起表以前才拦。退出观察会连这段录像一起丢掉。
          timer.cancel();pressed=false
          refuse();display()
        }
      }else if(!data.live&&timer.phase==='idle'){
        gate?.add(data.grid,data.stamp)
        if(blocked&&['match','partial'].includes(gate.status(data.stamp)))allow()
        if(tracking){
          track=tracking.add(data.grid,data.stamp)
          // 被拦以后重新跟上了别的一步，说明已经在改或者重来。
          if(blocked&&track.step!=null&&track.step!==blockedAt)allow()
          if(!blocked)showCheck(track)
        }
      }
    },
    progress:(id,p)=>{
      progress.set(id,p)
      detail.updateProgress(id,p)
      if(timer.phase==='idle')hint()
    }
  })
  const camera=new Camera(processor,()=>store.cfg,()=>{
    $('preview').hidden=!camera.connected
    $('usb').classList.toggle('connected',!!camera.connected&&camera.kind==='usb')
    $('liveTag').textContent=sourceTags[camera.source]||'电脑'
    $('track').hidden=!camera.connected||!liveVision()
    if(!camera.connected){stopCheck();gate?.reset()}
    watchIdle();follow()
    if(timer.phase==='idle')hint()
  },cameraSide=>store.configure({cameraSide}))
  function showCheck(report){
    const box=$('verification')
    box.hidden=!report
    box.dataset.status=report?.status||''
    box.textContent=report?checkText(report,true):''
    Array.from($('formula').children).forEach((span,i)=>{
      span.classList.toggle('passed',report?.step!=null&&i<report.step)
      span.classList.toggle('upcoming',report?.step===i)
      span.classList.toggle('mistaken',report?.fault?.step===i)
    })
  }
  // 相机连着就一直看，这样按空格的那一刻已经有最近一两秒的画面可比。
  const guarding=()=>!!gate&&store.cfg.blockWrong&&liveVision()&&!!camera.connected
  function watchIdle(){camera.checking=!!tracking||!!inspection||guarding()&&timer.phase!=='running'}
  function newGate(){
    gate=target&&liveVision()?new ScrambleGate(target.initial):null
    watchIdle()
  }
  function refuse(){blocked=true;blockedAt=track?.step??null;showCheck({status:'misscramble'})}
  function allow(){blocked=false;showCheck(tracking?track??{status:'tracking'}:null)}
  function stopCheck(){
    tracking=inspection=track=null;blocked=false
    watchIdle()
    showCheck(null)
  }
  // 开关开着，相机连着又没在计时，就跟踪当前这条打乱。重复调用不会重新开始。
  function follow(){
    if(!store.cfg.track||tracking||settling||!target||!liveVision()||!camera.connected||timer.phase!=='idle')return
    tracking=new ScrambleProgress(target.scramble)
    watchIdle()
    processor.standby(store.cfg.model)
    if(!blocked)showCheck({status:'tracking'})
  }
  const showSwitch=()=>$('track').setAttribute('aria-checked',String(!!store.cfg.track))
  $('track').onclick=async()=>{
    if(!liveVision())return
    // 点完把焦点还给计时器。用键盘切换的留在原处。
    if(!$('track').matches(':focus-visible'))$('track').blur()
    try{await store.configure({track:!store.cfg.track})}
    catch(e){toast(e.message)}
    showSwitch()
    if(store.cfg.track)follow()
    else if(tracking){tracking=track=null;watchIdle();if(!blocked)showCheck(null)}
  }
  showSwitch()
  function displayTarget(value){
    stopCheck()
    if(puzzleId(value)!==puzzleId(currentGroup))throw Error('练习项目已变化，请重新输入')
    target=value
    newGate()
    $('formula').replaceChildren()
    const tokens=value.scramble.split(' ')
    for(const text of tokens)$('formula').append(el('span','',text),' ')
    $('formula').classList.toggle('long-scramble',tokens.length>=32)
    $('formula').scrollTop=0
    $('diagram').replaceChildren(puzzleOf(currentGroup).impl.render(value.initial))
    if(mode==='smart')gan.setTarget(value)
    follow()
  }
  function nextTarget(){
    settling=false
    try{displayTarget(targetOf(currentGroup))}
    catch(e){
      target=gate=null;stopCheck();$('formula').replaceChildren();$('diagram').replaceChildren()
      toast('打乱生成失败 · '+e.message+'。请点「输入」填写打乱。')
    }
  }
  function smartStatus(){
    $('connectGan').textContent=gan.conn?'断开 GAN':'连接 GAN'
    $('syncGan').disabled=$('homeGan').disabled=!gan.conn||gan.running
    $('ganStatus').textContent=gan.status()
  }
  const exporting=diagnosticSelection({store,paint,refresh,group:()=>currentGroup,
    busy:id=>inFlight.has(id)||savingMedia.has(id)})
  function paint(){
    const filter=$('filter').value
    const group=records.filter(r=>groupKey(r)===currentGroup.id)
    const shown=filtered(group,filter)
    const valid=shown.filter(eligible)
    analysis.refresh(shown)
    const clean=valid.filter(r=>!r.dnf)
    const best=clean.reduce((v,r)=>Math.min(v,r.duration_ms),Infinity)
    const mean=clean.reduce((s,x)=>s+x.duration_ms,0)/clean.length
    exporting.sync(shown,currentGroup.id,filter)
    $('count').textContent=shown.length+' 把'
    $('rows').replaceChildren()
    $('empty').hidden=shown.length>0
    $('more').hidden=shown.length<=size
    let j=0
    for(const r of shown.slice(0,size)){
      const button=el('button','score'+(r.dnf?' dnf':''))
      const title=el('span','ordinal',r.num)
      if(r.imported)title.append(el('small','','导入'))
      else if(r.result?.late_turns)title.append(el('small','late-flag','抢表'))
      else if(r.result?.tailCaution)title.append(el('small','late-flag','待核'))
      const [status,kind]=badge(r),qualified=eligible(r)
      const avg=qualified?trimmed(valid.slice(j,j+5),5):null
      if(qualified)j++
      const label=r.dnf?'DNF':r.estimated?(r.analysis==='ready'?'≈'+clock(r.duration_ms,2):'—'):clock(r.duration_ms)
      button.append(title,el('span','value',label),el('span','average',clock(avg,2)),el('span','badge '+kind,status))
      button.disabled=timer.phase!=='idle'
      button.title='第 '+r.num+' 把 · '+status
      if(exporting.active)exporting.bind(button,r)
      else button.onclick=()=>detail.show(r.record_id).catch(e=>toast(e.message))
      $('rows').append(button)
    }
    $('stats').replaceChildren()
    for(const [name,v] of [['最佳',clean.length?best:null],['平均',mean],['Ao5',trimmed(valid,5)],['Ao12',trimmed(valid,12)]]){
      const stat=el('div','stat')
      stat.append(el('span','',name),el('b','',clock(v,2)))
      $('stats').append(stat)
    }
    const graph=trend(valid)
    $('trend').replaceChildren()
    if(graph)$('trend').append(graph,el('span','','近期趋势'))
    $('trend').hidden=!graph
    $('diskLabel').textContent=store.temporary?'仅本次有效 · 请导出':space(records.reduce((s,r)=>s+storedBytes(r),0))+' / '+store.cfg.limit+' GiB'
    if(timer.phase==='idle'){hint();tick()}
  }
  async function refresh(){
    const version=++readVersion
    const [rows,list]=await Promise.all([store.read(),store.listGroups()])
    if(version!==readVersion)return
    records=rows
    for(const r of records)if(inFlight.has(r.record_id)&&r.analysis==='none')r.analysis='pending'
    if(JSON.stringify(list)!==JSON.stringify(groups)){
      groups=list
      const selected=groups.find(g=>g.id===currentGroup.id)
      if(!selected){
        currentGroup=groups.find(g=>samePractice(g,currentGroup))||
          groups.find(g=>g.mode===mode&&classic(g))||groups[0]
        mode=currentGroup.mode
        if(detail.id&&modal.active&&!records.some(r=>r.record_id===detail.id))modal.close()
        bindPractice()
        return
      }
      currentGroup=selected
      renderGroups()
    }
    paint()
  }
  async function changed(id,notify=true){
    if(notify)channel?.postMessage(id)
    await refresh()
    if(detail.id===id&&modal.active)await detail.show(id)
  }
  const savingMedia=new Set()
  async function saveMedia(id,...args){
    savingMedia.add(id)
    try{await writeMedia(id,...args)}finally{savingMedia.delete(id)}
    await changed(id)
  }
  async function writeMedia(id,file,save,expected,recordStats){
    if(!save){
      await store.update(id,{media:'released',media_note:'本把按设置不保存录像。'})
    }else{
      try{
        const blob=await file
        const health=blob?.size&&expected!=null?await videoHealth(blob,expected,recordStats):null
        await store.storeVideo(id,blob,health)
      }catch(e){
        await store.update(id,{media:'failed',media_note:'录像保存失败，请检查浏览器存储空间。'+e.message})
      }
    }
  }
  async function run(record,file,live,options,again=false){
    const id=record.record_id
    if(inFlight.has(id))return
    if(!visual(record))throw Error('该项目未安装自动复盘模块')
    inFlight.add(id)
    try{
      return await withJob(id,()=>compute(record,file,live,options,again),()=>{
        toast('另一个窗口正在处理本把')
      })
    }finally{
      progress.delete(id);inFlight.delete(id)
      await changed(id)
    }
  }
  async function compute(record,file,live,options,again){
    const id=record.record_id
    const before=performance.now()
    try{
      const patch={analysis:processor.busy?'queued':'working',options,jobStarted:Date.now(),
        cameraSide:record.cameraSide||options.cameraSide||store.cfg.cameraSide}
      if(!await store.update(id,patch))return
      if(!classic(record)){
        const task=processor.submitProject(record,file)
        changed(id).catch(e=>toast(e.message))
        const result=await task
        await store.update(id,{analysis:'ready',result})
        return
      }
      // 只把停表位置传给画面核验，不把时间传入动作搜索。
      const mark=record.mode==='blind'?{blind:true,estimated:!!record.estimated,
        at:record.sync?.start+record.duration_ms/1000,slack:record.imported?35:160}:
        record.estimated?null:{at:record.sync?.start+record.duration_ms/1000,slack:record.imported?35:160}
      if(mark)mark.manual=!!record.manualStop
      const task=processor.submit({id,initial:record.initial,file,opts:options,live,mark})
      changed(id).catch(e=>toast(e.message))
      const result=await task
      const update=record.mode==='blind'?finishBlind(record,result):await finish(record,result)
      update.perception=store.temporary?null:result.perception??null
      update.result.alternative=result.alternative
      update.result.stopMark=mark
      update.result.build=globalThis.GE_BUILD?.revision
      update.lastRetry=null
      if(again&&record.result?.ok&&!update.result.ok&&update.stopCheck?.status!=='unsolved'){
        await store.update(id,{analysis:'ready',options:record.options,
          lastRetry:{options,at:Date.now(),reason:update.result.reason,result:update.result,stopCheck:update.stopCheck}})
        toast('此次没有完整复原，已保留上次结果')
      }else{
        update.result.wait=performance.now()-before
        if(!again&&!record.imported)update.result.feedback=performance.timeOrigin+performance.now()-record.stopped_at
        await store.update(id,update)
      }
    }catch(e){
      const keep=again&&record.result?.ok
      const saved=await store.update(id,keep?{analysis:'ready',options:record.options,lastRetry:{options,at:Date.now(),reason:e.message}}:
        {analysis:'failed',perception:null,result:{ok:false,reason:e.message}})
      if(saved&&!/^录像不完整/.test(e.message))toast(e.message)
    }
  }
  detail=new Details({store,refresh,progress,processor,retry:(r,blob,o)=>run(r,blob,false,o,true),
    cancel:id=>processor.cancel(id),inFlight,canOpen:()=>timer.phase==='idle'&&!timer.armed})
  async function importMovie({file,target,estimated,start,duration,options,groupId}){
    if(groupId!==currentGroup.id||puzzleId(target)!==puzzleId(currentGroup))
      throw Error('练习分组已变化，请重新导入')
    const auto=visual({...currentGroup,imported:true})
    if(!auto&&!store.cfg.record)throw Error('当前关闭了录像保存，请先在设置中开启')
    const source=modal.revision
    const r=await store.insert({record_id:crypto.randomUUID(),groupId:currentGroup.id,mode,scheme:mode==='blind'?validScheme(scheme):undefined,
      imported:true,estimated,stopCheck:!auto||!classic(target)||estimated?null:{status:'pending'},
      stopped_at:Date.now(),sync:{start},...target,duration_ms:duration,options,cameraSide:options.cameraSide})
    $('filter').value='all'
    const display=source===modal.revision
    if(display)modal.close()
    const rev=modal.revision
    $('history').scrollTop=0
    saveMedia(r.record_id,file,store.cfg.record).catch(e=>toast(e.message))
    if(auto)run(r,file,false,options).catch(e=>toast(e.message))
    await refresh()
    if(display&&rev===modal.revision)await detail.show(r.record_id)
  }
  function hint(){
    const step=timer.phase
    const live=step!=='idle'
    const record=records.find(r=>r.record_id===lastId)
    const busy=records.find(r=>groupKey(r)===currentGroup.id&&active(r))
    $('phase').textContent=step==='inspection'?'观察':step==='running'?'计时中':timer.armed?(mode==='blind'?'松开起表':'松开进入观察'):lastId?'本次成绩':'准备就绪'
    $('hint').replaceChildren(el('kbd','',matchMedia('(pointer:coarse)').matches?'轻触':'空格'),
      el('span','',step==='inspection'?'起表':step==='running'?'停表':mode==='blind'?'起表 · 含记忆':'进入观察'))
    if(exporting.active){
      $('phase').textContent='选择成绩'
      $('hint').replaceChildren(el('kbd','','Esc'),el('span','','退出多选'))
    }
    const tip=$('captureHint')
    tip.className=''
    if(live){
      if(mode==='smart')tip.textContent=gan.status()
      else if(step==='running'&&verified?.status==='wrong'){
        tip.textContent='打乱错误 · 本把跳过解算'
        tip.className='recording'
      }else if(camera.recording){
        const rec=camera.recording
        tip.textContent=rec.warning||((rec.live?'录像与识别中':'录像中')+(step==='inspection'?' · Esc 取消':''))
        tip.className='recording'
      }else tip.textContent=step==='inspection'?'仅计时 · Esc 取消':'仅计时'
    }else if(busy){
      const p=progress.get(busy.record_id)
      tip.textContent='第 '+busy.num+' 把 · '+(p?.label||'后台计算中')+
        (p?.duration>0?' '+Math.min(100,Math.floor(p.sec/p.duration*100))+'%':'')
      tip.className='busy'
    }else if(record&&!record.wrong&&record.stopCheck?.status==='unsolved'){
      tip.textContent='拍表时未复原 · DNF'
    }else if(record?.manualStop&&!record.wrong){
      tip.textContent='停表已手动核验通过'
    }else if(record&&!record.wrong&&['pending','assumed'].includes(record.stopCheck?.status)){
      tip.textContent='按复原计 · '+(record.result?.ok?'已解出手序':'未解出完整手序')
    }else if(mode==='blind'&&record?.result?.blind?.complete)tip.textContent='已校验整段 · '+record.result.blind.total+' 组 · 点击成绩复盘'
    else if(camera.connected)tip.textContent=camera.description
    else if(!visual(currentGroup)&&mode!=='smart')tip.textContent=classic(currentGroup)?
      '未加载三阶模型 · 可计时和录像':'可计时、录像和手动复盘 · 未安装自动识别'
    else if(!classic(currentGroup))tip.textContent='停表后从录像复盘 · '+decoderFor(currentGroup).label
    else if(record)tip.textContent=badge(record)[0]
    else tip.textContent=mode==='smart'?'请先连接智能魔方':mode==='blind'?'连接相机后，起表即开始录像':'连接相机后，进入观察即开始录像'
  }
  function tick(){
    cancelAnimationFrame(frame)
    const p=timer.phase,t=performance.now()
    if(p==='inspection'){
      // 画面中断后让提示与起表时采用的核验结果同步。
      if(inspection&&$('verification').dataset.status==='wrong'&&inspection.status(t/1000).status!=='wrong')
        showCheck(inspection.status(t/1000))
      const left=Math.ceil(15-(t-timer.observation)/1000)
      digits(String(Math.max(0,left)))
      $('phase').textContent=left>0?'观察':'观察时间已到'
      document.body.classList.toggle('ending',left<=3)
    }else if(p==='running')digits(clock(t-timer.start))
    else digits(records.find(r=>r.record_id===lastId)?.dnf?'DNF':clock(timer.last||0))
    if(p!=='idle')frame=requestAnimationFrame(tick)
  }
  function display(){
    const idle=timer.phase==='idle'
    document.body.dataset.phase=timer.phase
    document.body.classList.toggle('armed',timer.armed)
    if(timer.phase!=='inspection')document.body.classList.remove('ending')
    for(const b of document.querySelectorAll('.bar button,.scramble button,.ledger button,.smart-bar button,#preview,#engineStatus,#trend'))b.disabled=!idle
    if(mode==='smart')smartStatus()
    $('filter').disabled=!idle
    lockGroups()
    hint();tick();follow()
  }
  async function saveAttempt(payload,smart,recording){
    const {snapshot,duration_ms,inspection_ms,stopped_at}=payload
    const id=snapshot.record_id
    const source={...snapshot,duration_ms,inspection_ms,stopped_at,sync:{start:inspection_ms/1000},
      verification:payload.verification}
    if(source.verification?.status==='wrong'){
      Object.assign(source,{wrong:true,check:'wrong',analysis:'skipped'})
    }
    if(smart){
      const moves=smart.moves
      source.analysis='failed'
      source.result={ok:false,reason:'智能魔方的动作未能复原。'}
      if(smart.inspection?.length){
        source.dnf=true;source.prestart={count:smart.inspection.length}
      }
      try{
        const phases=await analyze(snapshot.initial,moves,duration_ms)
        source.result={ok:true,events:moves,final:solved,phases}
        source.tps=phases.tps;source.analysis='ready'
      }catch(e){source.result.reason=e.message}
    }
    if(recording){
      if(!source.wrong&&classic(source)&&visual(source))source.stopCheck={status:'pending'}
      Object.assign(source,{options:recording.opts,camera:recording.kind,cameraSide:recording.opts.cameraSide,
        media_note:recording.warning||null})
    }
    const record=await store.insert(source)
    if(recording){
      saveMedia(id,recording.file,snapshot.keep,(inspection_ms+duration_ms)/1000,recording.recorder?.stats).catch(e=>toast(e.message))
      if(!record.wrong&&visual(record))run(record,recording.file,recording.live,recording.opts).catch(e=>toast(e.message))
    }else channel?.postMessage(id)
    await refresh()
  }
  const timer=new Timer({
    observe(t){
      if(!target)return
      if(mode==='smart'&&!gan.state.canStart){toast(gan.status());return}
      const seen=gate?.status(t/1000)
      if(guarding()&&(seen==='wrong'||seen!=='match'&&track?.status==='misscramble')){refuse();return}
      finishCapture?.()
      stopCheck()
      verified=null
      if(mode==='smart')gan.observe(t)
      else if(camera.begin(t)&&liveVision()&&mode!=='blind'){
        inspection=new Inspection(target.initial,gate??undefined)
        watchIdle()
        showCheck({status:'pending'})
      }
      return {...target,groupId:currentGroup.id,mode,scheme:mode==='blind'?validScheme(scheme):undefined,record_id:crypto.randomUUID(),keep:store.cfg.record}
    },
    run(_,t){
      verified=inspection?.status(t/1000)
      stopCheck()
      camera.checking=false
      if(verified?.status==='wrong')camera.skipAnalysis()
      if(mode==='smart')gan.start(t)
    },
    cancel(){
      stopCheck()
      if(mode==='smart')gan.cancelObservation()
      else camera.stop(true)
    },
    stop(payload,t){
      payload.verification=verified
      settling=true
      lastId=payload.snapshot.record_id
      $('filter').value='all'
      $('history').scrollTop=0
      const smart=mode==='smart'?gan.stop(t):null
      // 停表后采集还有一小段收尾。删除预览等成绩入库，不提前截断录像。
      let saved
      const pending={groupId:payload.snapshot.groupId,done:new Promise(resolve=>{saved=resolve})}
      saving.add(pending)
      const commit=()=>{
        if(commit.done)return
        commit.done=true;finishCapture=null
        const recording=smart?null:camera.stop()
        saveAttempt(payload,smart,recording).catch(e=>{if(recording?.live)processor.cancelLive();toast('保存本把失败 · '+e.message)})
          .finally(()=>{saving.delete(pending);saved()})
      }
      if(camera.recording&&payload.verification?.status!=='wrong'){
        finishCapture=commit
        setTimeout(commit,410)
      }else commit()
      setTimeout(nextTarget,0)
    }
  })
  function keyboard(e){
    return e.code==='Space'&&!e.altKey&&!e.ctrlKey&&!e.metaKey&&!modal.active&&!analysis.visible&&
      !e.target.closest('select,textarea,input,[contenteditable=true]')
  }
  let pressed=false
  function down(){
    if(pressed||switching||modal.active||analysis.visible||exporting.active)return
    pressed=true;timer.down(performance.now());display()
  }
  function up(){
    if(!pressed)return
    pressed=false;timer.up(performance.now());display()
  }
  window.addEventListener('keydown',e=>{
    if(e.code==='Escape'&&!modal.active){
      if(exporting.active){e.preventDefault();exporting.close();return}
      if(analysis.visible){e.preventDefault();analysis.show(false);return}
      if(timer.phase==='inspection'){e.preventDefault();timer.cancel();pressed=false;display()}
      return
    }
    if(!keyboard(e)||exporting.active)return
    if(e.target.closest('button')&&e.target.matches(':focus-visible')&&timer.phase==='idle')return
    e.preventDefault()
    if(!e.repeat)down()
  })
  window.addEventListener('keyup',e=>{
    if(e.code==='Space'&&pressed){e.preventDefault();up()}
  })
  window.addEventListener('blur',()=>{if(pressed){pressed=false;timer.armed=false;display()}})
  $('stage').onpointerdown=e=>{
    if(e.button!==0||!e.isPrimary)return
    $('stage').setPointerCapture(e.pointerId);e.preventDefault();down()
  }
  $('stage').onpointerup=e=>{if(e.isPrimary)up()}
  $('stage').onpointercancel=()=>{pressed=false;timer.armed=false;display()}
  $('stage').onkeydown=e=>{if(e.key==='Enter'&&!e.repeat){down();up()}}
  function applyFilter(value){
    $('filter').value=value
    size=100
    $('history').scrollTop=0
    paint()
  }
  const analysis=analysisPage({
    filter:applyFilter,back:()=>analysis.show(false),
    openReview:id=>detail.show(id).catch(e=>toast(e.message))
  })
  $('openAnalysis').onclick=$('trend').onclick=()=>{
    if(timer.phase!=='idle'||pressed||timer.armed||modal.active)return
    analysis.show(!analysis.visible)
    if(analysis.visible)paint()
  }
  $('filter').onchange=()=>{applyFilter($('filter').value);$('filter').blur()}
  $('more').onclick=()=>{size+=100;paint()}
  $('paste').onclick=()=>editScramble(target,displayTarget,currentGroup)
  $('next').onclick=()=>{nextTarget();$('next').blur()}
  $('diagram').onclick=()=>{
    if(!target)return
    const area=modal.show(puzzleOf(currentGroup).label+' 打乱展开图')
    const net=el('div','big-net')
    net.append(puzzleOf(currentGroup).impl.render(target.initial,true))
    area.append(net,el('p','note','白顶绿前 · '+target.scramble))
  }
  $('demo').onclick=()=>demo(false).catch(e=>toast(e.message))
  $('storage').onclick=()=>storagePanel(store,records,async()=>{
    await refresh()
    channel?.postMessage('@groups')
  })
  $('settings').onclick=$('engineStatus').onclick=()=>settingsPanel({store,engine:reporting,camera,group:currentGroup,processor,demo:()=>demo(false),onChange:quit=>{
    if(quit)camera.disconnect()
    if(blocked&&!store.cfg.blockWrong)allow()
    watchIdle()
    if(liveVision())processor.load(store.cfg.model).catch(e=>toast(e.message))
  }})
  function cameraPanel(){
    finishCapture?.()
    camera.show()
  }
  $('usb').onclick=$('preview').onclick=cameraPanel
  $('importVideo').onclick=()=>importPanel(target,{...store.cfg,group:currentGroup,mode},importMovie)
  document.addEventListener('dragover',e=>{if(!modal.active)e.preventDefault()})
  document.addEventListener('drop',e=>{
    if(modal.active)return
    e.preventDefault()
    const file=e.dataTransfer.files[0]
    if(file&&timer.phase==='idle'&&!switching)importPanel(target,{...store.cfg,group:currentGroup,mode},importMovie,file)
  })
  // 窄屏把同一个分组选择器移到计时器上方，避免每次切组都要滚动。
  const compact=matchMedia('(max-width:800px)')
  function placeGroups(){
    if(compact.matches)document.querySelector('.bar').after(strip)
    else document.querySelector('.ledger').prepend(strip)
  }
  compact.addEventListener('change',placeGroups)
  placeGroups()
  function lockGroups(){
    groupPicker.disabled=$('newGroup').disabled=switching||timer.phase!=='idle'||timer.armed
  }
  function renderGroups(){
    groupPicker.replaceChildren()
    for(const [key,label] of Object.entries(practiceModes)){
      const section=el('optgroup')
      section.label=label
      for(const g of groups)if(g.mode===key){
        const available=installed(g)
        const title=available?(classic(g)?g.name:puzzleOf(g).label+' · '+g.name):g.name+' · 缺少 '+puzzleId(g)+' 模块'
        const option=new Option(title,g.id)
        option.disabled=!available
        section.append(option)
      }
      groupPicker.append(section)
    }
    const actions=el('optgroup')
    actions.label='分组管理'
    actions.append(new Option('＋ 新建分组…','@new'),new Option('重命名当前分组…','@rename'),
      new Option('删除当前分组…','@delete'))
    groupPicker.append(actions)
    groupPicker.value=currentGroup.id
    groupPicker.title=currentGroup.name+' · '+puzzleOf(currentGroup).label+' · '+practiceModes[mode]
    lockGroups()
  }
  function bindPractice(){
    lastId=null;timer.last=0;size=100
    $('history').scrollTop=0
    $('filter').value='all'
    const isBlind=mode==='blind',puzzle=puzzleOf(currentGroup)
    document.body.dataset.puzzle=puzzle.id
    document.body.dataset.practice=mode
    camera.enableVision(liveVision())
    $('track').hidden=!camera.connected||!liveVision()
    showEngine()
    if(!target||puzzleId(target)!==puzzle.id)nextTarget()
    else{
      stopCheck();newGate()
      if(mode==='smart')gan.setTarget(target)
    }
    if(liveVision())processor.load(store.cfg.model).catch(e=>toast('本机解算不可用 · '+e.message))
    $('trainingMode').textContent=practiceModes[mode]
    $('blindBar').hidden=!isBlind
    $('ledgerTitle').textContent=isBlind?'盲拧记录':'训练记录'
    $('stage').setAttribute('aria-label',isBlind?'盲拧起表或停表，含记忆':'观察、起表或停表')
    $('demo').hidden=!classic(currentGroup)
    $('demo').replaceChildren(document.createTextNode(isBlind?'体验盲拧复盘':'体验模型复盘'))
    $('formula').closest('.algorithm').querySelector('h2').textContent=isBlind?'3×3 打乱 · 白顶绿前':puzzle.label+' 打乱'
    showBasis()
    $('smartBar').hidden=mode!=='smart'
    $('usb').hidden=mode==='smart'
    renderGroups();paint();display()
  }
  async function chooseGroup(item,create=false){
    if(switching||timer.phase!=='idle'||timer.armed||!item||!installed(item))return false
    if(!create&&item.id===currentGroup.id)return true
    if(create)editGroups(groups,item,true)
    const toSmart=item.mode==='smart'&&mode!=='smart'
    if(toSmart&&camera.stream&&!confirm('切换至智能魔方分组会断开摄像头。确认切换？'))return false
    switching=true;lockGroups()
    try{
      if(create){
        groups=await store.saveGroup(item,true)
        renderGroups()
        channel?.postMessage('@groups')
      }
      await store.configure({activeGroup:item.id,mode:item.mode})
      if(toSmart&&camera.stream){finishCapture?.();camera.disconnect()}
      if(item.mode!=='smart'&&gan.conn)await gan.disconnect()
      stopCheck()
      currentGroup=groups.find(g=>g.id===item.id)||item
      mode=currentGroup.mode
      bindPractice()
      return true
    }finally{switching=false;lockGroups()}
  }
  function manageGroup(create){
    if(switching||timer.phase!=='idle'||timer.armed)return
    groupPanel(currentGroup,create,async(item,adding)=>{
      if(adding)return chooseGroup(item,true)
      groups=await store.saveGroup(item,false)
      currentGroup=groups.find(g=>g.id===currentGroup.id)
      renderGroups()
      channel?.postMessage('@groups')
      return true
    })
  }
  function deleteCurrentGroup(){
    if(switching||timer.phase!=='idle'||timer.armed)return
    const group=currentGroup
    deleteGroupPanel(async()=>{
      await Promise.all([...saving].filter(p=>p.groupId===group.id).map(p=>p.done))
      return store.previewRemoval(group)
    },async preview=>{
      if(switching||timer.phase!=='idle'||timer.armed||currentGroup.id!==group.id)
        throw Error('当前分组或计时状态已变化，请重新核对')
      switching=true;lockGroups()
      try{
        const {ids}=await store.removeGroup(preview)
        for(const id of ids){
          if(inFlight.has(id))processor.cancel(id)
          if(detail.measuring.has(id))processor.cancel('pose:'+id)
        }
        channel?.postMessage('@groups')
        await refresh()
      }finally{switching=false;lockGroups()}
    })
  }
  $('newGroup').onclick=()=>manageGroup(true)
  groupPicker.onchange=async()=>{
    const id=groupPicker.value
    groupPicker.value=currentGroup.id
    groupPicker.blur()
    if(id==='@new'||id==='@rename')return manageGroup(id==='@new')
    if(id==='@delete')return deleteCurrentGroup()
    try{await chooseGroup(groups.find(g=>g.id===id))}
    catch(e){toast(e.message)}
  }
  $('connectGan').onclick=async()=>{
    try{if(gan.conn)await gan.disconnect();else await gan.connect()}
    catch(e){toast(e.message)}finally{smartStatus()}
  }
  $('syncGan').onclick=()=>gan.sync().catch(e=>toast(e.message))
  $('homeGan').onclick=()=>gan.sync(true).catch(e=>toast(e.message))
  window.addEventListener('pagehide',()=>{
    if(camera.recording)camera.stop(true)
    camera.disconnect()
    processor.reset()
    gan.disconnect().catch(()=>{})
  })
  window.addEventListener('beforeunload',e=>{
    if(timer.phase!=='idle'||finishCapture||inFlight.size||exporting.busy){e.preventDefault();e.returnValue=true}
  })
  async function recover(){
    for(const r of await store.read()){
      if(!active(r)||inFlight.has(r.record_id))continue
      await withJob(r.record_id,async supported=>{
        if(!supported&&Date.now()-(r.jobStarted||r.stopped_at)<1800000)return
        const row=await store.get(r.record_id)
        if(row&&active(row))await store.update(row.record_id,row.result?.ok?{analysis:'ready'}:
          {analysis:'failed',result:{ok:false,reason:'上次解算被中断。若录像仍在，可以重新解算。'}})
      })
    }
  }
  if(channel)channel.onmessage=e=>changed(e.data,false).catch(err=>toast(err.message))
  window.addEventListener('pageshow',e=>{
    if(!e.persisted)return
    recover().then(refresh).catch(err=>toast(err.message))
    if(liveVision())processor.load(store.cfg.model).catch(err=>toast(err.message))
  })
  await recover()
  await refresh()
  bindPractice()
}
station().catch(e=>{
  console.error(e)
  $('phase').textContent='训练台无法初始化'
  $('hint').textContent=e.message
  $('captureHint').textContent='请用 Chrome 常规窗口打开，允许本地数据存储。'
})
