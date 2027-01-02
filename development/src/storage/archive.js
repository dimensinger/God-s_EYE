import {zh} from '../core/stored-text.js'
import {checkedGroups,checkMembership,defaultGroups} from './practice-groups.js'
import {analyzeBlind} from '../adapters/puzzles/333/blind/bld-groups.js'
import {validScheme,notation} from '../adapters/puzzles/333/blind/bld-cube.js'
import {classic,compatible,targetOf} from '../core/projects.js'
import {verifyReplay} from '../core/replay.js'
import {analyze,solved,faces} from '../adapters/puzzles/333/review/phases.js'
import {readPose} from '../adapters/puzzles/333/vision/view-evidence.js'
import {FRAMES,positions} from '../adapters/puzzles/333/review/view-math.js'

const assert=(value,message)=>{if(!value)throw Error(message)}

// 原始手序经独立校验后才读取可选复盘信息。损坏的姿态不能妨碍恢复成绩。
function restoreView(row,source){
  if(Object.hasOwn(positions,source.cameraSide))row.cameraSide=source.cameraSide
  if(FRAMES.some(g=>g.top+g.front===source.startHold))row.startHold=source.startHold
  if(source.absoluteView===true)row.absoluteView=true
  if(source.expandWide===true)row.expandWide=true
  const trace=source.result?.viewTrace
  const events=row.result?.events,original=source.result?.events
  if(!events?.length||!readPose(trace)||events.length>original.length)return
  if(events.some((e,i)=>{
    const a=original[i]
    return !Number.isFinite(a.sec)||a.sec<0||a.sec>42949||a.move!==e.move||
      (i>0&&(a.sec<original[i-1].sec||Math.abs((a.sec-original[0].sec)*1000-(e.ms-events[0].ms))>2))
  }))return
  events.forEach((e,i)=>e.sec=original[i].sec)
  row.result.viewTrace={version:1,n:trace.n,packed:trace.packed}
}

// 仅用于用户选择的离线成绩备份。手序不会传给视觉线程，不接受备份里的代码、视频、路径或计算配置。
async function recover(source,sub=false){
  const id=source.record_id
  assert(typeof id==='string'&&/^[a-f\d]{8}-(?:[a-f\d]{4}-){3}[a-f\d]{12}$/i.test(id),zh('backup.badId'))
  assert(typeof source.scramble==='string',zh('backup.noScramble'))
  compatible(source)
  const initial=targetOf(source,source.scramble)
  assert(!source.initial||initial.initial===source.initial,zh('backup.badState'))
  const {duration_ms,stopped_at}=source
  assert(Number.isFinite(duration_ms)&&duration_ms>=0&&duration_ms<=Number.MAX_SAFE_INTEGER,zh('backup.badTime'))
  assert(Number.isFinite(stopped_at)&&Number.isFinite(new Date(stopped_at).getTime()),zh('backup.badDate'))
  assert(['smart','standard','blind'].includes(source.mode),zh('backup.badMode'))
  const row={record_id:id,...initial,duration_ms,stopped_at,mode:source.mode,
    imported:!!source.imported,estimated:!!source.estimated,restored:true,analysis:'none',bytes:0,media:'none',
    media_note:zh('backup.restored'),wrong:!!source.wrong,manualFlag:!!source.manualFlag}
  if(['usb','computer','builtin','external','phone'].includes(source.camera))row.camera=source.camera
  if(Number.isFinite(source.inspection_ms))row.inspection_ms=source.inspection_ms
  if(!classic(source)){
    if(source.result?.ok){
      const r=source.result
      row.result=verifyReplay(row,r.events,{origin:r.origin,driver:r.driver,seconds:r.seconds})
      row.analysis='ready'
    }else if(source.analysis==='failed'){
      row.analysis='failed'
      row.result={ok:false,reason:zh('backup.noChecked')}
    }
    return row
  }
  const gate=source.stopCheck
  if(['pending','assumed','unsolved','match','manual'].includes(gate?.status))
    row.stopCheck={status:gate.status==='pending'?'assumed':gate.status,
      seen:Number.isInteger(gate.seen)?Math.max(0,Math.min(54,gate.seen)):0,partial:!!gate.partial,
      conflicts:Number.isSafeInteger(gate.conflicts)?Math.max(0,gate.conflicts):0}
  if(source.manualStop&&!sub&&source.stopBefore){
    const v=source.stopBefore
    const old=await recover({...source,manualStop:false,stopBefore:null,result:v.result,analysis:v.analysis,
      dnf:v.dnf,stopCheck:v.stopCheck,prestart:v.prestart},true)
    row.manualStop=true;row.stopCheck={status:'manual'}
    const {result,dnf,stopCheck,analysis,tps,prestart}=old
    row.stopBefore={result,dnf,stopCheck,analysis,tps,prestart}
  }
  if(source.dnf&&source.prestart?.count){
    assert(Number.isSafeInteger(source.prestart.count)&&source.prestart.count>0,zh('backup.badPrestart'))
    row.dnf=true;row.prestart={count:source.prestart.count}
  }
  if(source.mode==='blind'){
    row.scheme=validScheme(source.scheme)
    row.dnf=!!row.prestart||row.stopCheck?.status==='unsolved'
    const moves=source.result?.events
    if(Array.isArray(moves)&&moves.length){
      assert(moves.length<=7200,zh('backup.blindLong'))
      const valid=moves.map(({move,ms,frame,quarter,quarterGap,midFrame},i)=>{
        assert(typeof move==='string'&&notation.test(move),zh('backup.blindMove'))
        assert(Number.isFinite(ms)&&Math.abs(ms)<1e8&&(!i||ms>=moves[i-1].ms),zh('backup.moveTime'))
        const v={move,ms,frame:Number.isSafeInteger(frame)&&frame>=0?frame:i}
        if(typeof quarter==='string'&&notation.test(quarter)&&quarter[1]!=='2'&&quarter[0]===move[0]&&move[1]==='2'){
          v.quarter=quarter
          if(Number.isFinite(quarterGap)&&quarterGap>0&&quarterGap<=.126)v.quarterGap=quarterGap
          if(Number.isSafeInteger(midFrame)&&midFrame>=0&&midFrame<v.frame)v.midFrame=midFrame
        }
        return v
      })
      const complete=source.result.ok===true&&row.stopCheck?.status!=='unsolved'
      row.result=analyzeBlind(row.initial,valid,row.scheme,{complete})
      restoreView(row,source)
      row.analysis=complete?'ready':row.result.events.length?'partial':'failed'
      if(complete)row.tps=duration_ms?valid.length*1000/duration_ms:null
      const early=valid.filter(e=>e.ms<0).length
      if(early){row.dnf=true;row.prestart={count:early}}
    }else if(source.result){
      row.analysis='failed';row.result={ok:false,reason:zh('backup.noMoves')}
    }
    return row
  }
  if(row.stopCheck?.status==='unsolved'){
    row.analysis='skipped';row.dnf=true
    row.result={ok:false,reason:zh('backup.unsolved')}
    return row
  }
  if(source.dnf&&!row.manualStop)assert(row.prestart?.count,zh('backup.dnfReason'))
  if(source.result?.ok===true){
    const moves=source.result.events
    assert(Array.isArray(moves)&&moves.length&&moves.length<=14400,zh('backup.moveCount'))
    const events=moves.map(({move,ms,frame,shared,inferred},i)=>{
      assert(typeof move==='string'&&/^[URFDLB](2|')?$/.test(move),zh('backup.badMove'))
      assert(Number.isFinite(ms)&&Math.abs(ms)<=Number.MAX_SAFE_INTEGER&&(!i||ms>=moves[i-1].ms),zh('backup.moveTime'))
      return {move,ms,...(Number.isSafeInteger(frame)&&frame>=0?{frame}:{}),shared:!!shared,inferred:!!inferred}
    })
    const ph=source.result.phases
    const face=ph?.manual&&typeof ph.bottom==='string'&&ph.bottom.length===1&&faces.includes(ph.bottom)?ph.bottom:null
    const phases=await analyze(row.initial,events,duration_ms,face)
    row.tps=phases.tps
    row.analysis='ready'
    row.result={ok:true,events,phases,final:solved}
    restoreView(row,source)
    const before=events.filter(e=>e.ms<0).length
    if(before){row.dnf=true;row.prestart={count:before}}
    const late=events.at(-1).ms-duration_ms
    if(late>160)row.result.late_turns={count:events.filter(e=>e.ms>duration_ms).length,ms:late}
  }else if(source.analysis==='failed'||source.result?.ok===false){
    row.analysis='failed';row.result={ok:false,reason:zh('backup.notFound')}
  }else if(source.analysis==='skipped'&&row.wrong){
    row.analysis='skipped';row.check='wrong'
  }
  return row
}

export async function parseBackup(text){return (await parseArchive(text)).rows}
export async function parseArchive(text){
  let data
  try{data=JSON.parse(text)}catch{throw Error(zh('backup.notJson'))}
  assert(data?.version===1&&Array.isArray(data.records)&&(data.records.length||data.groups?.length),zh('backup.empty'))
  const groups=data.groups==null?defaultGroups():checkedGroups(data.groups)
  const modes=new Map(groups.map(g=>[g.id,g]))
  const rows=[],ids=new Set()
  for(const record of data.records){
    try{
      const row=await recover(record)
      row.groupId=checkMembership(record,modes)
      const num=record.groupNum??record.num
      if(Number.isSafeInteger(num)&&num>0&&num<1e10)row.groupNum=num
      assert(!ids.has(row.record_id),zh('backup.dupId'))
      ids.add(row.record_id);rows.push(row)
    }catch(e){throw Error(zh('backup.row',{n:(rows.length+1),reason:e.message}))}
    if(!(rows.length%40))await new Promise(done=>setTimeout(done,0))
  }
  return {groups,rows:rows.sort((a,b)=>a.stopped_at-b.stopped_at||(a.groupNum||0)-(b.groupNum||0))}
}
