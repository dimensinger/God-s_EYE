import {say,sayStored,sayPuzzle} from '../core/i18n.js'
import {classic,hasClassic,puzzleOf,visual} from '../core/projects.js'
import {projectReview} from './project-review.js'
import {example} from '../adapters/puzzles/333/blind/bld-examples.js'
import {codeTitle,modelName,stepName} from './labels.js'
import {manualPatch} from '../adapters/puzzles/333/vision/stop-rule.js'
import {videoHealth} from '../capture/video-health.js'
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
  if(r.wrong)return [say('badge.misscramble'),'warning']
  if(!active(r)&&r.mode==='blind'&&r.result?.blind?.total)return [say('badge.algs',{n:r.result.blind.total}),r.dnf?'warning':'good']
  if(!active(r)&&r.stopCheck?.status==='unsolved')return [say('badge.unsolved'),'warning']
  if(!active(r)&&!r.dnf&&r.manualStop)return [say('badge.marked'),'good']
  if(!active(r)&&!r.dnf&&['pending','assumed'].includes(r.stopCheck?.status)&&!r.result?.ok)return [say('badge.assumed'),'quiet']
  if(r.dnf)return [r.prestart?.count?say('badge.falseStart'):say('badge.unsolved'),'warning']
  if(r.analysis==='ready'&&!classic(r))return [r.result?.origin==='manual'?say('badge.manual',{n:r.result.events.length}):say('badge.moves',{n:r.result.events.length}),'good']
  if(r.analysis==='ready')return [rateText(r.tps),'good']
  if(r.analysis==='failed')return [say('badge.failed'),'warning']
  if(active(r))return [r.analysis==='queued'?say('badge.queued'):say('badge.working'),'busy']
  if(!visual(r))return [r.media==='ready'?say('badge.watch'):r.media==='failed'?say('badge.videoFailed'):say('hint.timingOnly'),'quiet']
  return [r.media==='ready'?say('badge.waiting'):say('badge.noVideo'),'quiet']
}
function explain(box,record){
  const r=record.result
  const warn=(s,kind='note')=>{if(s)box.append(el('p',kind,s))}
  if(record.estimated)warn(record.mode==='blind'||!classic(record)||!record.result?.ok?say('detail.fullLength'):say('detail.estimated'))
  if(r?.late_turns){
    const {count,ms}=r.late_turns
    warn(say('detail.earlyStop',{n:count,ms:Math.round(ms)}),'late-alert')
  }
  const gate=record.stopCheck
  if(!active(record)&&gate?.status==='unsolved')warn(say('detail.unsolvedStop',{n:gate.conflicts,time:clock(record.duration_ms)}),'late-alert')
  if(!active(record)&&record.manualStop)warn(say(record.prestart?.count?'detail.markedSolvedPrestart':'detail.markedSolved'))
  if(record.dnf&&record.prestart?.count)warn(say('detail.falseStart',{n:record.prestart.count,time:clock(record.duration_ms)}))
  if(record.wrong){
    if(record.manualFlag)warn(say('detail.flagged'))
    else if(record.analysis==='skipped')warn(say(record.media==='ready'?'detail.wrongSkippedVideo':'detail.wrongSkipped'))
    else warn(say('detail.wrongCheck'))
  }
  if(!r?.ok&&r?.fallback)warn(say('detail.fallback',{reason:sayStored(r.fallback)}))
  if(r?.tailCaution)warn(tailMessage(r.tailCaution),'late-alert')
  if(r?.events?.some(e=>e.inferred))warn(say('detail.inferred'))
  const issue=record.media==='ready'&&record.videoHealth?.issue
  if(issue){
    const incomplete=/^录像不完整 · /
    const text=incomplete.test(issue)?say('detail.videoGap',{detail:sayStored(issue.replace(incomplete,''))}):sayStored(issue)
    warn(r?.events?.length?say('detail.withMoves',{detail:text}):text,'late-alert')
  }
  if(!active(record)&&!(issue&&/帧率|录像不完整|有效帧/.test(r?.reason))&&
    !(gate?.status==='pending'&&/停表|拍表|未能核实/.test(r?.reason)))warn(sayStored(r?.reason))
  warn(sayStored(record.media_note))
}
function stats(result,health){
  const {info,method,mirror,feedback,wait,liveInfo}=result
  const detail=el('details','source-info')
  const desc=!info?say('stats.video'):info.provider==='webgpu'?'WebGPU · '+info.adapter:sayStored(info.providerLabel)||'WASM · CPU'
  const pair=(a,b)=>dl.append(el('dt','',a),el('dd','',b))
  const dl=el('dl')
  detail.append(el('summary','',!info?desc:desc+' · '+modelName(info.model)+' · '+(info.source==='live'?say('stats.live'):say('stats.offline'))),dl)
  const ms=n=>say('unit.sec',{n:(n/1000).toFixed(2)})
  if(info)pair(say('stats.input'),say('stats.frames',{n:info.frames})+' · '+info.hz.toFixed(2)+' FPS'+(info.stride>1?' · '+say('stats.stride',{n:info.stride}):''))
  if(health?.frames)pair(say('stats.file'),[say('stats.frames',{n:health.frames}),health.hz.toFixed(2)+' FPS',
    say('stats.longestGap',{ms:Math.round(health.gap*1000)})].join(' · '))
  if(health?.capture){
    const c=health.capture
    pair(say('stats.camera'),say('stats.frames',{n:c.received})+' · '+say('stats.longestGap',{ms:c.inputGapMs})+
      (c.duplicates?' · '+say('stats.duplicates',{n:c.duplicates}):''))
    pair(say('stats.encoding'),[c.codec==='avc'?'H.264':'VP8',say(c.preference==='prefer-software'?'stats.software':'stats.autoEncoder'),
      c.width+' × '+c.height,say('stats.written',{n:c.encoded})].join(' · '))
    pair(say('stats.queue'),[say('stats.peak',{peak:c.peak,limit:c.limit}),say('stats.skipped',{n:c.drops}),
      say('stats.slowest',{ms:c.maxAddMs})].join(' · '))
  }
  if(!info)return detail
  pair(say('stats.framing'),say('stats.framing.'+info.locator)+' · '+say('stats.pointsAverage',{n:info.points.toFixed(1)}))
  if(info.review){
    const r=info.review
    pair(say('stats.recheck'),r.ok?say('stats.recheckFound'):sayStored(r.issue)||say('stats.recheckNone'))
    if(r.light?.retry)pair(say('stats.redOrange'),say(r.light.ok?'stats.didSolve':'stats.notSolved')+' · '+ms(r.light.ms))
    pair(say('stats.passes'),say('stats.firstPass',{time:ms(r.firstMs)})+' · '+say('stats.extraPasses',{time:ms(r.extraMs)}))
  }
  pair(say('stats.crop'),ms(info.tracking))
  pair(say('stats.detection'),ms(info.inference)+' · '+((info.processedFrames||info.frames)*1000/Math.max(1,info.inference)).toFixed(1)+' FPS')
  if(info.gateMs!=null)pair(say('stats.stopCheck'),say('stats.ms',{n:info.gateMs.toFixed(1)}))
  pair(say('stats.search'),ms(info.search))
  if(Number.isFinite(info.poseMs))pair(say('stats.pose'),say('stats.ms',{n:info.poseMs.toFixed(1)}))
  pair(info.source==='live'?say('stats.wallLive'):say('stats.wall'),ms(info.wall)+' · '+(info.frames*1000/Math.max(1,info.wall)).toFixed(1)+' FPS')
  if(Number.isFinite(feedback))pair(say('stats.feedback'),ms(feedback))
  else if(Number.isFinite(wait))pair(say('stats.wait'),ms(wait))
  if(liveInfo)pair(say('stats.livePass'),say('stats.frames',{n:liveInfo.frames})+' · '+ms(liveInfo.wall))
  if(info.source==='live')pair(say('stats.liveDrops'),String(info.drops||0))
  if(method)pair(say('stats.path'),sayStored(method)+(mirror?' · '+say('stats.mirrored'):''))
  return detail
}
export class Details {
  constructor({store,refresh,retry,progress,cancel,inFlight,canOpen,processor}){
    Object.assign(this,{store,refresh,retry,progress,cancel,inFlight,canOpen,processor})
    this.measuring=new Set()
  }
  close(){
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
    if(this.measuring.has(id)||this.inFlight.has(id))throw Error(say('job.running'))
    this.measuring.add(id)
    button.disabled=true;button.textContent=say('view.detecting')
    try{
      const saved=await withJob(id,async()=>{
        const obs=await this.processor.submit({id:job,initial:record.initial,file:blob,poseOnly:true,
          opts:{model:'A',locator:'auto',roi:null,...record.options}})
        const trace=supplement(record.initial,record.result.events,obs,record.result.mirror)
        const preview={...record,result:{...record.result,viewTrace:trace}}
        if(!relativePath(preview,{side}))throw Error(say('view.unsure'))
        return this.store.addPose(record,trace,side)
      },()=>{throw Error(say('job.elsewhere'))})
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
  async draw(record,blob,resume){
    const id=record.record_id,demo=record.demo
    const blind=record.mode==='blind',native=classic(record)
    const title=!native?say('detail.titlePuzzle',{num:record.num,puzzle:sayPuzzle(puzzleOf(record).label)}):blind?(demo?say('detail.titleBlindDemo'):say('detail.titleBlind',{num:record.num})):demo?say('detail.titleDemo'):say('detail.title',{num:record.num})
    const content=modal.show(title,blind?'review bld-review':'review',()=>this.close())
    this.id=id;this.latest=record
    this.poseProgress=null
    const result=record.result,events=result?.events||[]
    if(blob)this.url=URL.createObjectURL(blob)
    const header=el('div','record-info')
    header.append(el('strong','',record.dnf?'DNF':(record.estimated?'≈ ':'')+clock(record.duration_ms)))
    const label=demo?say('detail.sourceDemo'):blind?say('detail.sourceBlind',{orientation:codeTitle(record.scheme)}):record.mode==='smart'&&!record.imported?say('detail.sourceSmart'):
      record.imported?say('detail.sourceImport'):sayStored(sourceNames[record.camera])||say('hint.timingOnly')
    header.append(el('span','',label))
    const [status,kind]=badge(record)
    header.append(el('span','badge '+kind,status))
    if(blind&&events.length)header.append(el('span','metrics',result.ok?say('badge.moves',{n:events.length})+' · '+rateText(record.tps):say('detail.movesForward',{n:events.length})))
    else if(result?.ok&&native)header.append(el('span','metrics',events.length+' HTM'))
    if(demo&&blind){
      const change=btn(record.dnf?say('demo.solved'):say('demo.unsolved'),()=>this.draw(example(record.scheme,!record.dnf),null),'link')
      change.id='switchBlindDemo';header.append(change)
    }else if(demo){
      const dropdown=select(['Cross','XC','XXC','XXXC'].map(k=>[k,stepName(k)]),result.phases.chapters[0].name,v=>this.sample(v))
      dropdown.setAttribute('aria-label',say('demo.cross'))
      header.append(dropdown)
    }
    const scramble=el('div','review-scramble')
    scramble.append(el('small','',blind?say('detail.scrambleBlind'):say('detail.scramble')),el('span','',record.scramble))
    const messages=el('div','review-alerts')
    explain(messages,record)
    const warn=s=>messages.append(note(s))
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
          start.textContent=!start.disabled?say('view.detect'):p?.duration>0&&Number.isFinite(p.sec)?
            say('view.detectPercent',{percent:Math.min(100,Math.round(100*p.sec/p.duration))}):say('view.detecting')
        }
        this.poseProgress(this.progress.get('pose:'+id))
      }
    }
    if(active(record)){
      const bar=el('progress','loader')
      const text=note(say('detail.working'))
      content.append(text,bar)
      if(this.inFlight.has(id))content.append(btn(say('detail.cancelJob'),()=>this.cancel(id),'link'))
      else text.textContent=say('detail.workingElsewhere')
      this.progressUI=p=>{
        if(!p)return
        if(!native){
          text.textContent=say('progress.labelFrames',{label:sayStored(p.label),n:p.done})
          if(p.duration>0)bar.value=p.sec/p.duration
          return
        }
        text.textContent=sayStored(p.label)+(p.model?' · '+modelName(p.model):'')+
          (p.sec!=null?' · '+say('stats.frames',{n:p.done})+' · '+Math.round(p.fps)+' FPS':p.total?' · '+p.done+' / '+p.total:'')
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
        if(active(record)){warn(say('detail.waitColor'));return}
        try{
          const phases=await analyze(record.initial,events,record.duration_ms,bottom)
          if(this.latest!==record)return
          result.phases=phases
          if(!demo)await this.store.update(id,{result})
          if(this.latest===record)await this.draw(record,blob,this.cleanup?.position())
        }catch(e){warn(sayStored(e.message))}
      }
      this.cleanup=player(left,right,record,this.url||false,warn,segment,resume,relative)
      if(!events.length){
        const diagram=el('div','big-net')
        diagram.append(cube(record.initial,true))
        right.append(el('h3','',say('detail.scrambled')),diagram,note(say('view.wg')))
      }
    }else{
      const net=el('div','big-net');net.append(cube(record.initial,true))
      content.append(net)
      if(!active(record)&&!record.media_note&&!result)content.append(note(say('detail.noVideo')))
    }
    if(native&&events.length&&!active(record))this.closeExports=exportActions(record,this.store.cfg,relative,this.cleanup)
    if(demo)return
    if(result?.info||record.videoHealth?.capture)content.append(stats(result||{},blob&&record.videoHealth))
    if(active(record))return
    const tools=el('div','record-tools')
    if(native&&hasClassic()&&!record.wrong&&(record.mode!=='smart'||record.imported)&&(record.stopCheck||record.camera||record.imported)){
      const manual=btn(record.manualStop?say('stop.undo'):say('stop.mark'),async()=>{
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
      manual.title=say('stop.tip')
      header.append(manual)
    }
    if(!native&&blob&&visual(record)&&!record.wrong)
      tools.append(btn(say('detail.again'),()=>this.retry(record,blob,record.options||{})))
    if(native&&hasClassic()&&blob&&(record.mode!=='smart'||record.imported)&&!(record.wrong&&record.analysis==='skipped')){
      const model=select(['A','B','C'].map(m=>[m,modelName(m)]),record.options?.model||'A')
      const locator=select([['auto',say('locator.auto')],['focus',say('locator.focusShort')],...(record.options?.roi?[['manual',say('locator.fixed')]]:[])],
        record.options?.roi?'manual':record.options?.locator||'auto')
      model.setAttribute('aria-label',say('detail.model'));locator.setAttribute('aria-label',say('detail.locator'))
      tools.append(model,locator,btn(say('detail.again'),async()=>{
        const options={model:model.value,locator:locator.value==='focus'?'focus':'auto',roi:locator.value==='manual'?record.options.roi:null}
        await this.retry(record,blob,options)
      }))
    }
    if(blob&&(record.mode!=='smart'||record.imported)){
      tools.append(btn(record.videoHealth?.issue&&record.videoHealth.frames!=null?say('detail.exportPartial'):say('detail.exportVideo'),()=>saveFile(blob,'GodsEye-'+record.num+
        (blob.type.includes('webm')?'.webm':blob.type.includes('quicktime')?'.mov':'.mp4')),'link'))
    }
    if(events.length)tools.append(btn(say('detail.copyMoves'),async e=>{
      await navigator.clipboard.writeText(relative?.formula||events.map(x=>x.display||x.move).join(' '))
      e.target.textContent=say('common.copied')
    },'link'))
    tools.append(btn(record.wrong?say('detail.unflag'):say('detail.flag'),async()=>{
      await this.store.update(id,{wrong:!record.wrong,manualFlag:true});await this.refresh();await this.show(id)
    },'link'))
    tools.append(btn(say('detail.delete'),async()=>{
      if(!confirm(say('detail.confirmDelete')))return
      await this.store.remove(id);modal.close();await this.refresh()
    },'link remove'))
    content.append(tools)
  }
}
