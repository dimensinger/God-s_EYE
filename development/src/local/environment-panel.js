import {el,btn,modal,toast} from './ui.js'
import {mountGuide} from './environment-guide.js'
import {activeProfile,cameraKey,sequence,initial,verifySequence,moveDifference} from './environment-check.js'
import {buildDistribution} from '../adapters/puzzles/333/vision/environment.js'
import {TurnTracker} from '../adapters/puzzles/333/vision/turn-tracker.js'
import {mountTurnGuide} from './turn-guide.js'

const colors=['#fafbff','#dd3346','#109464','#ffda39','#ff8832','#286ad5']
const names='白红绿黄橙蓝'
export function environmentPanel({store,camera,processor,refresh,onClose}){
  const key=cameraKey(camera)
  if(!key||processor.busy||processor.live||camera.recording){
    toast(!key?'请先连接相机':'请等本次录像或复盘结束')
    return
  }
  const {roi:manual,model}=camera.options
  const job='env-'+Date.now()
  let running=false,closed=false,guide,capture,token=0,timeout,autoEnd,profile,home
  function stop(){
    token++
    clearTimeout(timeout)
    clearTimeout(autoEnd)
    guide?.destroy();guide=null
    if(capture&&camera.recording===capture)camera.stop(true)
    capture=null
    if(running)processor.cancel(job)
    running=false
  }
  const area=modal.show('环境校验','env-sheet',()=>{
    closed=true
    stop()
    video.srcObject=null
    clearInterval(guard)
    onClose()
    refresh()
  })
  const steps=el('div','env-steps')
  const tabs=['整方采色','跟拧测试','对照结果'].map((text,i)=>el('span','','0'+(i+1)+'  '+text))
  steps.append(...tabs)
  const preview=el('div','env-view'),video=el('video'),tag=el('span','env-tag')
  video.autoplay=video.playsInline=video.muted=true
  video.srcObject=camera.stream
  preview.append(video,tag)
  const side=el('div','env-side'),grid=el('div','env-grid')
  grid.append(preview,side)
  const status=el('p','env-status'),buttons=el('div','env-buttons'),bottom=el('div','env-bottom')
  status.setAttribute('role','status')
  bottom.append(status,buttons)
  area.append(steps,grid,bottom)
  const guard=setInterval(()=>{
    if(key!==cameraKey(camera)||store.cfg.model!==model){
      modal.close()
      toast('机位或感知模型发生变化，请重新打开环境校验')
    }
  },800)
  function message(text,type=''){
    if(status.textContent!==text)status.textContent=text
    status.dataset.type=type
  }
  function step(i,label){
    tabs.forEach((s,n)=>s.dataset.phase=n<i?'done':n===i?'now':'')
    tag.textContent=label
    preview.dataset.recording=''
    side.replaceChildren()
    buttons.replaceChildren()
    grid.dataset.stage=String(i)
  }
  function primary(text,fn){
    const b=btn(text,fn,'primary')
    b.id='environmentNext'
    return b
  }
  function swatches(){
    const box=el('div','env-swatches')
    const tiles=colors.map((hex,i)=>{
      const dot=el('i'),cell=el('div'),number=el('span')
      dot.style.background=hex
      cell.append(dot,el('strong','',names[i]),number)
      box.append(cell)
      return {cell,number,dot}
    })
    side.append(box)
    return data=>tiles.forEach(({cell,number,dot},i)=>{
      const n=Math.min(data.counts[i],data.required)
      const ready=n===data.required&&data.views[i]>=2
      cell.dataset.done=String(ready)
      number.textContent=n<data.required?n+' / '+data.required:data.views[i]+' 角度'+(ready?' ✓':'')
      if(data.profile)dot.style.background='rgb('+data.profile.colors[i].join(',')+')'
    })
  }
  function setup(){
    stop()
    profile=null
    step(0,'相机预览')
    guide=mountTurnGuide(side)
    side.append(el('p','','请用已复原的三阶魔方，像上图一样让镜头同时看到白、绿、红三面。跟着示范整颗左转四次，再上翻四次。不要单独转层。'))
    const previous=store.cfg.environmentCalibration
    const active=activeProfile(store.cfg,camera)
    side.append(el('small','',active?'正在使用本机 '+new Date(previous.savedAt).toLocaleDateString()+' 的标定。重新通过后才会替换。':
      previous?'已存的标定属于其他相机、分辨率或模型，本次未启用。':'每色至少 5 帧、2 个角度区间。每转 90° 停一下，等示范更新再继续。'))
    message('仅在本机处理。校验录像不保存，也不计入成绩。')
    if(previous){
      buttons.append(btn('清除标定',()=>{
        message('清除本机已保存的色板？已完成的复盘不受影响。')
        buttons.replaceChildren(btn('取消',setup),btn('确认清除',async e=>{
          e.currentTarget.disabled=true
          try{await store.configure({environmentCalibration:null});refresh()}
          finally{if(!closed)setup()}
        }))
      },'link'))
    }
    buttons.append(primary('开始采集',async()=>{
      const id=++token,tracker=new TurnTracker()
      const raw={...camera.options,environment:undefined,previewHz:10,session:++camera.serial}
      while(side.children.length>1)side.lastChild.remove()
      const paint=swatches()
      paint(buildDistribution([]))
      buttons.replaceChildren(btn('重新开始',setup))
      tag.textContent='采集六面'
      message('正在准备本机模型…')
      let last=-1,missed=0
      async function captureSample(){
        if(id!==token)return
        try{
          const t=camera.video.currentTime
          if(t!==last&&camera.connected){
            last=t
            const pose=await processor.worker.frame('turnSample',camera.video,raw,t)
            if(id!==token)return
            if(!manual){
              if(pose){missed=0;raw.roi??=pose.window}
              else if(++missed>=2)raw.roi=null
            }
            const report=tracker.update(pose,t)
            guide.setStep(report.done?0:report.step)
            message(report.reason,report.reset?'bad':'')
            if(report.reset){tag.textContent='跟踪中断';return}
            const data=buildDistribution(tracker.history)
            paint(data)
            tag.textContent=!report.step?'锁定起始姿势':'已确认 '+(report.step-1)+' / 8 次翻转'
            if(report.done){
              const sparse=[...names].filter((_,i)=>data.views[i]<2)
              if(!data.profile||sparse.length){
                message(!data.profile?data.reason:sparse.join('、')+'面只有一个角度区间。请稍微调整机位，缓慢翻转重采。','bad')
                return
              }
              profile=data.profile;home=tracker.home
              message('六色均已取得多个角度的样本。请保持白顶绿前，准备跟拧。','good')
              buttons.replaceChildren(btn('重采',setup,'link'),primary('查看跟拧示范',practice))
              return
            }
          }
          timeout=setTimeout(captureSample,55)
        }catch(e){if(id===token)message('采集失败 · '+e.message,'bad')}
      }
      try{await processor.load(raw.model);await captureSample()}
      catch(e){if(id===token)message(e.message,'bad')}
    }))
  }
  function practice(){
    stop()
    step(1,'循环示范 · 尚未录像')
    buttons.append(btn('重采六面',setup,'link'),primary('开始跟拧',countdown))
    guide=mountGuide(side,sequence)
    message('从复原态开始。跟随示范做六组，保持整颗魔方的朝向。可以先调整示范速度。')
  }
  function countdown(){
    guide.prepare()
    const id=++token
    buttons.replaceChildren(btn('取消',practice))
    let seconds=3
    function tick(){
      if(id!==token)return
      if(seconds>0){
        tag.textContent='准备 · '+seconds--
        message('保持白顶绿前，先不要拧。让镜头同时看到至少两面。')
        timeout=setTimeout(tick,1000)
        return
      }
      if(camera.recording||processor.busy||cameraKey(camera)!==key)return failed('相机或复盘引擎暂不可用')
      capture=camera.begin(performance.now(),true)
      if(!capture?.recorder)return failed('本机无法录制校验视频，请检查相机和浏览器的录制支持')
      preview.dataset.recording='yes'
      tag.textContent='录像中 · 停稳一秒'
      timeout=setTimeout(()=>{
        tag.textContent='录像中 · 跟随示范'
        message('跟着示范做 6 组。结束后保持复原，系统会自动核对，也可以提前点击完成。')
        guide.startOnce(()=>{
          if(id!==token)return
          let remaining=5
          const delay=btn('还没拧完',()=>{
            clearTimeout(autoEnd)
            delay.remove()
            tag.textContent='录像中 · 等待完成'
            message('已暂停自动核对。拧完后保持复原，点击「完成并核对」。')
          },'link')
          buttons.insertBefore(delay,buttons.lastChild)
          function hold(){
            if(id!==token)return
            if(remaining===0)return finish()
            tag.textContent='录像中 · '+remaining--+' 秒后自动核对'
            message('示范结束。请保持复原态，镜头内至少能看到两个面。')
            autoEnd=setTimeout(hold,1000)
          }
          hold()
        })
        buttons.append(primary('完成并核对',finish))
        timeout=setTimeout(()=>failed('本次跟拧已超过 75 秒，请重新录像'),75000)
      },1000)
    }
    tick()
  }
  function finish(){
    clearTimeout(timeout)
    clearTimeout(autoEnd)
    const id=++token
    guide.destroy();guide=null
    side.replaceChildren(el('h3','','保持复原态一秒'))
    buttons.replaceChildren()
    tag.textContent='录像中 · 保持不动'
    message('请让镜头看到两个完整色面。')
    timeout=setTimeout(async()=>{
      if(id!==token)return
      if(!capture||camera.recording!==capture)return failed('校验录像已中断')
      const record=camera.stop()
      capture=null
      if(record.warning)return failed(record.warning)
      step(2,'实时预览 · 录像已结束')
      side.append(el('h3','','正在复盘录像'),el('p','','从复原态独立识别转动，再逐步核对示范手序。'))
      message('正在读取录像…')
      buttons.append(btn('取消核对',practice))
      try{
        running=true
        const opts={...record.opts,environment:profile,environmentCheck:true,environmentHome:home}
        const result=await processor.submit({id:job,initial,opts,file:record.file,live:false,deep:true,mark:null})
        if(id!==token)return
        running=false
        const verdict=verifySequence(result)
        if(!verdict.ok)return showResult(false,verdict,result)
        if(cameraKey(camera)!==key||store.cfg.model!==model)return failed('相机或模型已变化，请重新采集')
        await store.configure({environmentCalibration:{profile,model,key,savedAt:Date.now()}})
        refresh()
        if(id!==token)return
        showResult(true,verdict,result)
      }catch(e){
        if(id===token){running=false;failed(e.message)}
      }
    },1000)
  }
  function failed(reason,moves=[]){
    stop()
    showResult(false,{reason,moves})
  }
  function showResult(ok,{reason,moves},result){
    step(2,'相机预览')
    side.append(el('h3','',ok?'环境标定完成':'本次未通过'),el('p','',reason))
    if(result?.baseline){
      const raw=result.baseline,prior=verifySequence(raw,true),colors=result.colors
      const table=el('div','env-pair')
      const line=(name,b,a)=>table.append(el('span','',name),el('b','',b),el('b','',a))
      line('同一录像 · '+result.info.frames+' 帧','标定前','标定后')
      line('校验',prior.ok?'通过':'未通过',ok?'通过':'未通过')
      const steps=r=>r.events?.length?String(r.events.length):'未解出'
      line('识别步数',steps(raw),steps(result))
      line('最少增删改',String(moveDifference(raw.events)??'—'),String(moveDifference(result.events)??'—'))
      const hit=n=>colors.total?n+' / '+colors.total:'—'
      line('首尾判色抽样',hit(colors.before),hit(colors.after))
      side.append(table,el('small','',colors.total?'按首尾白顶绿前估算，抽查 '+colors.frames+' 帧。色板改对 '+colors.gained+' 格，改错 '+colors.lost+' 格。':'首尾缺少可靠的几何对应，未统计判色。'))
      const details=el('details','env-pair-detail')
      details.append(el('summary','','对照两组手序'),el('small','','标定前 · '+prior.reason),
        el('div','env-reading',prior.moves.join(' ').replaceAll("'","′")||'未解出'),
        el('small','','标定后'),el('div','env-reading',moves.join(' ').replaceAll("'","′")||'未解出'))
      side.append(details)
    }else if(moves.length){
      side.append(el('small','','识别到 '+moves.length+' 步'),el('div','env-reading',moves.join(' ').replaceAll("'","′")))
    }
    if(ok){
      const scope=store.temporary?'本窗口内有效。':camera.environmentId.startsWith('session-')?'本次相机连接内有效。':'已在本机保存。'
      message(scope+'当前相机和模型会自动使用色板，换光线或魔方后请重采。','good')
      buttons.append(primary('完成',()=>modal.close()))
    }else{
      message('未改动已有标定。可以保留六色样本重新跟拧。','bad')
      buttons.append(btn('重采六面',setup,'link'),primary('重新跟拧',practice))
    }
  }
  setup()
  return {job,progress:p=>{if(!closed&&running)message(p.label+(p.done?' · '+p.done+(p.total?' / '+p.total:'') :''))}}
}
