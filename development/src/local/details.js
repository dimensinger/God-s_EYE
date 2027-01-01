import {classic,hasClassic,puzzleOf,visual} from '../core/projects.js'
import {projectReview} from './project-review.js'
import {example} from '../adapters/puzzles/333/blind/bld-examples.js'
import {codeTitle} from '../adapters/puzzles/333/blind/bld-cube.js'
import {manualPatch} from '../adapters/puzzles/333/vision/stop-rule.js'
import {videoHealth} from '../capture/video-health.js'
import {previewCompat} from './hevc-preview.js'
import {player} from '../adapters/puzzles/333/review/review.js'
import {cube} from '../station/art.js'
import {clock,rateText} from '../station/timing.js'
import {sourceNames} from '../capture/devices.js'
import physics from '../vendor/min2phase.js'
import {analyze,solved,tailMessage} from '../adapters/puzzles/333/review/phases.js'
import {viewControls} from '../adapters/puzzles/333/review/view-controls.js'
import {exportActions} from '../adapters/puzzles/333/review/export-panel.js'
import {relativePath} from '../adapters/puzzles/333/review/relative.js'
import {supplement} from '../adapters/puzzles/333/vision/view-evidence.js'
import {withJob} from '../storage/ledger.js'
import {$,el,btn,field,note,row,select,modal,releaseMovie,saveFile} from './ui.js'

export const active=r=>['pending','queued','working'].includes(r.analysis)
export function badge(r){
  if(r.wrong)return ['打乱错误','warning']
  if(!active(r)&&r.mode==='blind'&&r.result?.blind?.total)return [r.result.blind.total+' 组',r.dnf?'warning':'good']
  if(!active(r)&&r.stopCheck?.status==='unsolved')return ['未复原','warning']
  if(!active(r)&&!r.dnf&&r.manualStop)return ['手动通过','good']
  if(!active(r)&&!r.dnf&&['pending','assumed'].includes(r.stopCheck?.status)&&!r.result?.ok)return ['按复原计','quiet']
  if(r.dnf)return [r.prestart?.count?'抢起表':'未复原','warning']
  if(r.analysis==='ready'&&!classic(r))return [r.result?.origin==='manual'?'手录 '+r.result.events.length+' 步':r.result.events.length+' 步','good']
  if(r.analysis==='ready')return [rateText(r.tps),'good']
  if(r.analysis==='failed')return ['解算失败','warning']
  if(active(r))return [r.analysis==='queued'?'排队中':'解算中','busy']
  if(!visual(r))return [r.media==='ready'?'看录像':r.media==='failed'?'录像失败':'仅计时','quiet']
  return [r.media==='ready'?'待解算':'无录像','quiet']
}
function explain(box,record){
  const r=record.result
  const warn=(s,kind='note')=>{if(s)box.append(el('p',kind,s))}
  if(record.estimated)warn(record.mode==='blind'||!classic(record)||!record.result?.ok?'未标起停位置，按录像时长估计，不计入平均。':'未提供计时标记，按首末动作区间估时。该数值不计入训练平均。')
  if(r?.late_turns){
    const {count,ms}=r.late_turns
    warn('疑似抢表 · 停表后还有 '+count+' 步，最后一步晚了 '+Math.round(ms)+' 毫秒。分段和 TPS 算到末步，计时成绩保留。','late-alert')
  }
  const gate=record.stopCheck
  if(!active(record)&&gate?.status==='unsolved')warn('停表未复原 · '+gate.conflicts+' 帧有明显混色。原计时 '+clock(record.duration_ms)+' 秒。','late-alert')
  if(!active(record)&&record.manualStop)warn('停表已手动核验通过。'+(record.prestart?.count?'起表前动作判罚仍然有效。':''))
  if(record.dnf&&record.prestart?.count)warn('起表前检测到 '+record.prestart.count+' 个动作，判为 DNF。原成绩 '+clock(record.duration_ms)+' 秒。')
  if(record.wrong){
    if(record.manualFlag)warn('已手动标记打乱错误。')
    else if(record.analysis==='skipped')warn('观察期有多处格色与打乱冲突，已跳过解算。'+
      (record.media==='ready'?'如属误判，可撤销打乱错误，再用原片重新解算。':''))
    else warn('观察期有多处格色与打乱冲突，可对照原片核对。')
  }
  if(!r?.ok&&r?.fallback)warn(r.fallback+'，已用原片复查。')
  if(r?.tailCaution)warn(tailMessage(r.tailCaution),'late-alert')
  if(r?.events?.some(e=>e.inferred))warn('带 * 的步骤由末层手法和画面联合推断。')
  const issue=record.media==='ready'&&record.videoHealth?.issue
  if(issue)warn(issue.replace(/^录像不完整 · /,'录像缺帧 · ')+(r?.events?.length?' 已保留手序，可查看模型复盘。':''),'late-alert')
  if(!active(record)&&!(issue&&/帧率|录像不完整|有效帧/.test(r?.reason))&&
    !(gate?.status==='pending'&&/停表|拍表|未能核实/.test(r?.reason)))warn(r?.reason)
  warn(record.media_note)
}
function stats(result,health){
  const {info,method,mirror,feedback,wait,liveInfo}=result
  const detail=el('details','source-info')
  const desc=!info?'录像统计':info.provider==='webgpu'?'WebGPU · '+info.adapter:info.providerLabel||'WASM · CPU'
  const pair=(a,b)=>dl.append(el('dt','',a),el('dd','',b))
  const dl=el('dl')
  detail.append(el('summary','',!info?desc:desc+' · '+(info.model==='A'?'微调 A':'clean'+info.model)+' · '+(info.source==='live'?'实时感知':'录像解算')),dl)
  const ms=n=>(n/1000).toFixed(2)+' 秒'
  if(info)pair('输入',info.frames+' 帧 · '+info.hz.toFixed(2)+' FPS'+(info.stride>1?' · 每 '+info.stride+' 帧取一帧':''))
  if(health?.frames)pair('录像文件',health.frames+' 帧 · '+health.hz.toFixed(2)+' FPS · 最长间隔 '+Math.round(health.gap*1000)+' 毫秒')
  if(health?.capture){
    const c=health.capture
    pair('相机取帧',c.received+' 帧 · 最长间隔 '+c.inputGapMs+' 毫秒'+(c.duplicates?' · 重复时间戳 '+c.duplicates:''))
    pair('录像编码',(c.codec==='avc'?'H.264':'VP8')+(c.preference==='prefer-software'?' · 软件优先':' · 自动')+
      ' · '+c.width+' × '+c.height+' · 输出 '+c.encoded+' 帧')
    pair('录像排队','峰值 '+c.peak+' / '+c.limit+' · 跳过 '+c.drops+' 帧 · 最长提交 '+c.maxAddMs+' 毫秒')
  }
  if(!info)return detail
  if(['hevc','ffv1'].includes(info.decodeMode))pair('读片','内置 '+info.decodeMode.toUpperCase()+' 兼容解码 · 原片时间轴')
  pair('取景',(({auto:'自动跟踪',manual:'固定区域',focus:'小目标跟踪',review:'全片轨迹',geometry:'格心校准',
    active:'手中魔方',activeGeometry:'手中魔方 · 格心校准',recheck:'复用取景核对格心'})[info.locator]||'自动跟踪')+' · 平均 '+info.points.toFixed(1)+' 个格心')
  if(info.review){
    const r=info.review
    pair('原片复查',r.ok?'找到候选手序':r.issue||'重新定位后仍未复原')
    if(r.light?.retry)pair('红橙校正',(r.light.ok?'复原':'未复原')+' · '+ms(r.light.ms))
    if(r.recheck){
      const q=r.recheck
      pair('格心复查',(q.issue||(q.ok?'已采用':'保留原结果'))+' · 格心 '+q.model+' · '+ms(q.ms))
    }
    if(r.active){
      const q=r.active,used=info.locator==='active'||info.locator==='activeGeometry'
      pair('手中魔方复查',(q.issue||(used?'已采用':q.passes?'保留原结果':'取景证据不足'))+
        ' · 格心 '+q.model+' · '+ms(q.ms))
    }
    pair('分次用时','首遍 '+ms(r.firstMs)+' · 复查合计 '+ms(r.extraMs))
  }
  pair('定位与裁剪',ms(info.tracking))
  pair('感知推理',ms(info.inference)+' · '+((info.processedFrames||info.frames)*1000/Math.max(1,info.inference)).toFixed(1)+' FPS')
  if(info.gateMs!=null)pair('停表画面核验',info.gateMs.toFixed(1)+' 毫秒')
  pair('几何与搜索',ms(info.search))
  if(Number.isFinite(info.poseMs))pair('其中 · 姿态提取',info.poseMs.toFixed(1)+' 毫秒')
  pair(info.source==='live'?'全程含采集':'离线解算合计',ms(info.wall)+' · '+(info.frames*1000/Math.max(1,info.wall)).toFixed(1)+' FPS')
  if(Number.isFinite(feedback))pair('停表至结果',ms(feedback))
  else if(Number.isFinite(wait))pair('含排队与分段',ms(wait))
  if(liveInfo)pair('流式首遍',liveInfo.frames+' 帧 · '+ms(liveInfo.wall))
  if(info.source==='live')pair('识别队列跳帧',String(info.drops||0))
  if(method)pair('路径',method+(mirror?' · 镜像':''))
  return detail
}
export class Details {
  constructor({store,refresh,retry,progress,cancel,inFlight,canOpen,processor}){
    Object.assign(this,{store,refresh,retry,progress,cancel,inFlight,canOpen,processor})
    this.measuring=new Set()
  }
  close(){
    this.previewJob?.abort();this.previewJob=null
    this.closeExports?.();this.closeExports=null
    this.cleanup?.();this.cleanup=null
    this.id=this.latest=this.progressUI=null
    releaseMovie(this.url)
    this.url=null
  }
  async sample(kind='Cross'){
    const rev=modal.revision
    // 只用于演示播放控件，不写入成绩，也不会交给视觉线程。
    const seq="D' R U R' L' U' L R' U R L U L'".split(' ').slice(0,13-3*['Cross','XC','XXC','XXXC'].indexOf(kind))
    const list=seq.concat("F R U R' U' F' R U R' U' R' F R2 U' R' U' R U R' F' U'".split(' '))
    const inverse=list.slice().reverse().map(m=>m.endsWith("'")?m[0]:m.endsWith('2')?m:m+"'").join(' ')
    const initial=physics.fromScramble(inverse), events=list.map((move,i)=>({move,ms:i*290+680}))
    const duration=events.at(-1).ms+420,phases=await analyze(initial,events,duration,'D')
    if(rev!==modal.revision||!this.canOpen())return
    await this.draw({scramble:inverse,initial,analysis:'ready',demo:true,tps:phases.tps,duration_ms:duration,
      result:{ok:true,phases,events,final:solved}},null)
  }
  async show(id){
    const serial=this.request=(this.request||0)+1
    const rev=modal.revision
    const [record,blob]=await Promise.all([this.store.get(id),this.store.media(id)])
    // 旧片在打开时检查，不改写原成绩或录像。
    if(blob&&record?.camera&&!record.imported&&!record.videoHealth)
      record.videoHealth=await videoHealth(blob,((record.inspection_ms||0)+record.duration_ms)/1000)
    if(!record||serial!==this.request||rev!==modal.revision||!this.canOpen())return
    if(this.inFlight.has(id)&&record.analysis==='none')record.analysis='pending'
    await this.draw(record,blob)
  }
  updateProgress(id,p){
    if(this.id===id)this.progressUI?.(p)
    if(id==='pose:'+this.id)this.poseProgress?.(p)
  }
  async measure(record,blob,button,side){
    const id=record.record_id,job='pose:'+id
    if(this.measuring.has(id)||this.inFlight.has(id))throw Error('本把正在计算')
    this.measuring.add(id)
    button.disabled=true;button.textContent='正在识别转体…'
    try{
      const saved=await withJob(id,async()=>{
        const obs=await this.processor.submit({id:job,initial:record.initial,file:blob,poseOnly:true,
          opts:{model:'A',locator:'auto',roi:null,...record.options}})
        const trace=supplement(record.initial,record.result.events,obs,record.result.mirror)
        const preview={...record,result:{...record.result,viewTrace:trace}}
        if(!relativePath(preview,{side}))throw Error('画面不足以确认持方，已保留原手序')
        return this.store.addPose(record,trace,side)
      },()=>{throw Error('另一个窗口正在处理本把')})
      await this.refresh()
      if(this.id===id&&modal.active){
        const pos=this.cleanup?.position()
        await this.draw(saved,blob,pos?{...pos,cursor:undefined}:null)
      }
    }finally{
      this.measuring.delete(id)
      this.progress.delete(job)
      if(this.id===id)this.poseProgress?.(null)
    }
  }
  async draw(record,blob,resume,preview=null){
    const id=record.record_id,demo=record.demo
    const blind=record.mode==='blind',native=classic(record)
    const title=!native?'第 '+record.num+' 把 · '+puzzleOf(record).label+' 复盘':blind?(demo?'盲拧复盘 · 示例':'第 '+record.num+' 把 · 盲拧复盘'):demo?'模型复盘 · 示例':'第 '+record.num+' 把 · 复盘'
    const content=modal.show(title,blind?'review bld-review':'review',()=>this.close())
    this.id=id;this.latest=record
    this.poseProgress=null
    const result=record.result,events=result?.events||[]
    if(blob)this.url=URL.createObjectURL(preview||blob)
    const header=el('div','record-info')
    header.append(el('strong','',record.dnf?'DNF':(record.estimated?'≈ ':'')+clock(record.duration_ms)))
    const label=demo?'示例手序 · 不计成绩':blind?'盲拧 · '+codeTitle(record.scheme):record.mode==='smart'&&!record.imported?'智能魔方 · GAN':
      record.imported?'导入录像':sourceNames[record.camera]||'仅计时'
    header.append(el('span','',label))
    const [status,kind]=badge(record)
    header.append(el('span','badge '+kind,status))
    if(blind&&events.length)header.append(el('span','metrics',events.length+' 步'+(result.ok?' · '+rateText(record.tps):' · 正向')))
    else if(result?.ok&&native)header.append(el('span','metrics',events.length+' HTM'))
    if(demo&&blind){
      const change=btn(record.dnf?'查看完整复原':'查看未复原示例',()=>this.draw(example(record.scheme,!record.dnf),null),'link')
      change.id='switchBlindDemo';header.append(change)
    }else if(demo){
      const dropdown=select(['Cross','XC','XXC','XXXC'].map(k=>[k,k]),result.phases.chapters[0].name,v=>this.sample(v))
      dropdown.setAttribute('aria-label','切换十字示例')
      header.append(dropdown)
    }
    const scramble=el('div','review-scramble')
    scramble.append(el('small','',blind?'白顶绿前打乱':'打乱'),el('span','',record.scramble))
    const messages=el('div','review-alerts')
    explain(messages,record)
    const warn=s=>messages.append(note(s))
    if(preview)warn('正在显示本机生成的无声预览。解算、测姿和导出仍使用原片。')
    else if(native&&blob&&['hevc','ffv1'].includes(result?.info?.decodeMode)){
      const action=btn('生成兼容预览',async()=>{
        if(this.previewJob){
          this.previewJob.abort();this.previewJob=null
          action.textContent='生成兼容预览'
          return
        }
        const job=this.previewJob=new AbortController()
        action.textContent='取消生成预览'
        try{
          const proxy=await previewCompat(blob,result.info.decodeMode,job.signal,p=>{action.textContent='取消预览 · '+Math.floor(p*100)+'%'})
          if(!job.signal.aborted&&this.latest===record)
            await this.draw(record,blob,this.cleanup?.position(),proxy)
        }catch(e){
          if(!job.signal.aborted&&this.latest===record)warn(e.message)
        }finally{
          if(this.previewJob===job){this.previewJob=null;action.textContent='生成兼容预览'}
        }
      },'link')
      action.id='hevcPreview'
      header.append(action)
    }
    content.append(header,scramble,messages)
    let relative=null
    if(native&&events.length&&!record.wrong&&!active(record)&&!demo&&(record.mode!=='smart'||record.imported)){
      const canMeasure=hasClassic()&&blob&&this.processor&&this.store.addPose&&events.every(e=>Number.isFinite(e.sec))
      relative=viewControls(content,record,this.store,{
        change:async patch=>{
          const saved=await this.store.update(id,patch)
          if(!saved||this.latest!==record)return
          const pos=this.cleanup?.position()
          const scroll=$('dialog').scrollTop
          await this.draw({...record,...patch},blob,pos?{...pos,cursor:undefined}:null)
          $('dialog').scrollTop=scroll
        },
        refreshLabels:()=>{if(this.latest===record)this.cleanup?.relabel()},
        measure:canMeasure?(button,side)=>this.measure(record,blob,button,side):null
      })
      const start=$('measurePose')
      if(start){
        this.poseProgress=p=>{
          start.disabled=this.measuring.has(id)
          start.textContent=!start.disabled?'补识别转体':p?.duration>0&&Number.isFinite(p.sec)?
            '补识别中 · '+Math.min(100,Math.round(100*p.sec/p.duration))+'%':'正在识别转体…'
        }
        this.poseProgress(this.progress.get('pose:'+id))
      }
    }
    if(active(record)){
      const bar=el('progress','loader')
      const text=note('正在本地解算，可关闭窗口继续练习。')
      content.append(text,bar)
      if(this.inFlight.has(id))content.append(btn('取消计算',()=>this.cancel(id),'link'))
      else text.textContent='正在另一个训练台窗口中解算。'
      this.progressUI=p=>{
        if(!p)return
        if(!native){
          text.textContent=p.label+' · '+p.done+' 帧'
          if(p.duration>0)bar.value=p.sec/p.duration
          return
        }
        text.textContent=p.label+(p.model?' · '+(p.model==='A'?'微调 A':'clean'+p.model):'')+
          (p.sec!=null?' · '+p.done+' 帧 · '+Math.round(p.fps)+' FPS':p.total?' · '+p.done+' / '+p.total:'')
        if(p.duration>0)bar.value=p.sec/p.duration
        else if(p.total)bar.value=p.done/p.total
        else bar.removeAttribute('value')
      }
      this.progressUI(this.progress.get(id))
    }
    if(!native){
      if(blob)$('dialog').classList.add('expanded')
      this.cleanup=projectReview(content,record,this.url,this,active(record))
    }else if(blob||events.length){
      $('dialog').classList.add('expanded')
      const main=el('div','replay'),left=el('div','watch'),right=el('div','split')
      main.append(left,right);content.append(main)
      const segment=async bottom=>{
        if(active(record)){warn('解算完成后可重新选择底色。');return}
        try{
          const phases=await analyze(record.initial,events,record.duration_ms,bottom)
          if(this.latest!==record)return
          result.phases=phases
          if(!demo)await this.store.update(id,{result})
          if(this.latest===record)await this.draw(record,blob,this.cleanup?.position())
        }catch(e){warn(e.message)}
      }
      this.cleanup=player(left,right,record,this.url||false,warn,segment,resume,relative)
      if(!events.length){
        const diagram=el('div','big-net')
        diagram.append(cube(record.initial,true))
        right.append(el('h3','','打乱初态'),diagram,note('白顶绿前'))
      }
    }else{
      const net=el('div','big-net');net.append(cube(record.initial,true))
      content.append(net)
      if(!active(record)&&!record.media_note&&!result)content.append(note('本把没有录像，成绩和打乱已保留。'))
    }
    if(native&&events.length&&!active(record))this.closeExports=exportActions(record,this.store.cfg,relative,this.cleanup)
    if(demo)return
    if(result?.info||record.videoHealth?.capture)content.append(stats(result||{},blob&&record.videoHealth))
    if(active(record))return
    const tools=el('div','record-tools')
    if(native&&hasClassic()&&!record.wrong&&(record.mode!=='smart'||record.imported)&&(record.stopCheck||record.camera||record.imported)){
      const manual=btn(record.manualStop?'撤销手动核验':'手动核验通过',async()=>{
        manual.disabled=true
        try{
          const current=await this.store.get(id)
          if(!current||active(current)||this.inFlight.has(id))return
          const patch=manualPatch(current)
          await this.store.update(id,patch)
          const row={...current,...patch}
          await this.refresh()
          if(patch.manualStop&&blob&&!current.result?.ok&&row.initial){
            await this.retry(row,blob,row.options||{model:'A',locator:'auto',roi:null})
          }else if(this.id===id&&modal.active)await this.show(id)
        }finally{manual.disabled=false}
      },'light')
      manual.id='manualStop'
      manual.style.cssText='margin-left:auto;padding:6px 11px;font-size:13px;white-space:nowrap'
      manual.title='只更改停表判定。原片可用时会重新尝试解算。'
      header.append(manual)
    }
    if(!native&&blob&&visual(record)&&!record.wrong)
      tools.append(btn('重新解算',()=>this.retry(record,blob,record.options||{})))
    if(native&&hasClassic()&&blob&&(record.mode!=='smart'||record.imported)&&!(record.wrong&&record.analysis==='skipped')){
      const model=select(['A','B','C'].map(m=>[m,m==='A'?'微调 A':'clean'+m]),record.options?.model||'A')
      const locator=select([['auto','自动跟踪'],['focus','小目标'],...(record.options?.roi?[['manual','固定框']]:[])],
        record.options?.roi?'manual':record.options?.locator||'auto')
      model.setAttribute('aria-label','重算模型');locator.setAttribute('aria-label','定位方法')
      tools.append(model,locator,btn('重新解算',async()=>{
        const options={model:model.value,locator:locator.value==='focus'?'focus':'auto',roi:locator.value==='manual'?record.options.roi:null}
        if(record.options?.model===model.value&&record.options.environment)options.environment=record.options.environment
        await this.retry(record,blob,options)
      }))
    }
    if(blob&&(record.mode!=='smart'||record.imported)){
      tools.append(btn(record.videoHealth?.issue&&record.videoHealth.frames!=null?'导出原始残片':'导出录像',()=>saveFile(blob,'GodsEye-'+record.num+
        (blob.type.includes('webm')?'.webm':blob.type.includes('quicktime')?'.mov':'.mp4')),'link'))
    }
    if(events.length)tools.append(btn('复制手序',async e=>{
      await navigator.clipboard.writeText(relative?.formula||events.map(x=>x.display||x.move).join(' '))
      e.target.textContent='已复制'
    },'link'))
    tools.append(btn(record.wrong?'撤销打乱错误':'标记打乱错误',async()=>{
      await this.store.update(id,{wrong:!record.wrong,manualFlag:true});await this.refresh();await this.show(id)
    },'link'))
    tools.append(btn('删除本把',async()=>{
      if(!confirm('删除这把成绩、录像和复盘？此操作无法撤销。'))return
      await this.store.remove(id);modal.close();await this.refresh()
    },'link remove'))
    content.append(tools)
  }
}
