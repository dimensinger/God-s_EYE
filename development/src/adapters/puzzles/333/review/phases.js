import {say} from '../../../../core/i18n.js'
import {zh} from '../../../../core/stored-text.js'
import {stopVerdict} from '../vision/stop-rule.js'
import physics from '../../../../vendor/min2phase.js'

export const faces='URFDLB'
export const solved=Array.from(faces,f=>f.repeat(9)).join('')
const opposite=f=>faces[(faces.indexOf(f)+3)%6]
export function canonical(moves){
  const stack=[]
  for(const move of moves){
    const f=faces.indexOf(move[0]),axis=f%3,j=f<3?1:2
    if(stack.at(-1)?.[0]!==axis)stack.push([axis,0,0])
    const row=stack.at(-1)
    row[j]=(row[j]+(move[1]==='2'?2:move[1]==="'"?3:1))%4
    if(!row[1]&&!row[2])stack.pop()
  }
  return stack.flatMap(([axis,p,q])=>[p,q].flatMap((v,k)=>v?[faces[axis+3*k]+['','','2',"'"][v]]:[]))
}
async function matches(family,events,top,tables){
  if(!events.length||events.some(e=>e.inferred))return false
  const samples=tables.layouts[top].maps.map(map=>{
    const word=canonical(events.map(e=>map[e.move]))
    while(word[0]?.startsWith('U'))word.shift()
    while(word.at(-1)?.startsWith('U'))word.pop()
    return word.join(' ')
  })
  const hash=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(samples.sort()[0]))
  const key=Array.from(new Uint8Array(hash,0,16),x=>x.toString(16).padStart(2,'0')).join('')
  return tables.cases[family].includes(key)
}
function milestones(states,moves,bottom,layout){
  const top=opposite(bottom),names=Object.keys(layout.pairs)
  const good=(s,ids)=>ids.every(j=>s[j]===solved[j])
  const rows=states.map(s=>{
    const edges=layout.cross.filter(piece=>good(s,piece)).length
    const pairs=names.map(k=>good(s,layout.pairs[k]))
    const f2l=edges===4&&pairs.every(Boolean)
    return {edges,pairs,f2l,ori:f2l&&good(s,layout.face),
      eo:f2l&&good(s,layout.face.filter((_,i)=>i%2))}
  })
  let auf=moves.length
  while(auf&&moves[auf-1][0]===top)auf--
  const f=rows.findIndex(o=>o.f2l)
  const aligned=rows.flatMap((row,i)=>row.edges===4&&i<=f?[i]:[])
  let x=aligned.at(-1)
  for(let j=0;j<aligned.length-1;j++){
    const a=aligned[j],b=aligned[j+1]
    if(b===a+1||a===0){x=a;break}
    if(moves[a-1][0]===moves[a][0]||rows.slice(a+1,b).some(r=>r.edges<=2))continue
    if(b-a<=8&&(rows[b].pairs.some(Boolean)||b<f)){x=a;break}
  }
  const anchors=aligned.filter(i=>i>=x)
  const included=[]
  const slots=names.map((slot,index)=>{
    const lost=anchors.findLastIndex(i=>!rows[i].pairs[index])
    const end=anchors[lost+1]
    let note=''
    if(end===x){
      if(rows.slice(0,x+1).every(r=>r.pairs[index]))note=zh('phase.scrambled')
      else{note=zh('phase.withCross');included.push(slot)}
    }
    return {slot,end,note}
  }).sort((a,b)=>a.end-b.end)
  const oll=rows.findIndex((o,i)=>i>=f&&o.ori)
  const score=1.6*x+slots.reduce((sum,s)=>sum+s.end,0)+f-.1*(anchors.length-1)
  return {top,bottom,x,f,oll,auf,slots,included,score,eo:rows[f].eo}
}

// 分段只使用已经通过 54 格复原校验的手序。与原训练台共用槽位表和 ZB 手序指纹。
export async function analyze(initial,events,duration,bottom=null,tables=globalThis.GE_PHASES){
  const states=[initial], moves=events.map(e=>e.move)
  if(!events.length||!(duration>=0))throw Error(zh('phase.noMoves'))
  for(const move of moves)states.push(physics.applyMove(states.at(-1),move))
  if(initial===solved||states.at(-1)!==solved)throw Error(zh('phase.unsolved'))
  const choices=Array.from(faces,b=>milestones(states,moves,b,tables.layouts[b])).sort((a,b)=>a.score-b.score)
  const c=choices.find(o=>o.bottom===bottom)||choices[0]
  const {x,f,oll,auf,top,included,slots}=c
  const chapters=[]
  const timed=events.every((e,i)=>Number.isFinite(e.ms)&&e.ms>=(events[i-1]?.ms??0))
  const total=timed?Math.max(duration,events.at(-1).ms):null
  const time=i=>i?events[i-1].ms:0
  function add(name,start,end,note='',extra={}){
    const steps=end-start
    if(steps<0)throw Error(zh('phase.order'))
    let ms=(timed&&steps)?time(end)-time(start):null
    if(timed&&name===zh('phase.stop'))ms=total-time(end)
    chapters.push({name,start,end,steps,note:!steps&&!note?'Skip':note,ms,
      tps:ms&&steps?1000*steps/ms:null,moves:moves.slice(start,end).join(' '),
      approximate:events.slice(start,end).some(e=>e.inferred),...extra})
  }
  add(['Cross','XC','XXC','XXXC'][included.length]||'Cross',0,x,
      included.length?zh('phase.crossWith',{slots:included.join('、')}):x?'':zh('phase.scrambled'))
  let prev=x
  for(let i=0;i<4;i++){
    const {end,slot}=slots[i]
    let tag='',note=slots[i].note||(prev===end?zh('phase.withPair'):'')
    if(i===3&&end>prev&&c.eo){
      if(await matches('zbls',events.slice(prev,end),top,tables))tag='ZBF2L / ZBLS'
      else note=zh('phase.eo')
    }
    add('F2L '+(i+1),prev,end,note,{slot,tag})
    prev=end
  }
  const single=f<oll&&oll===auf&&c.eo
  if(single&&await matches('zbll',events.slice(f,auf),top,tables))add('ZBLL',f,auf,zh('phase.matched'))
  else{add('OLL',f,oll,single?zh('phase.oneLook'):'');add('PLL',oll,auf)}
  add('AUF',auf,moves.length,auf===moves.length?zh('phase.noAuf'):'')
  add(zh('phase.stop'),moves.length,moves.length,zh('phase.toStop'))
  if(chapters.reduce((sum,q)=>sum+q.steps,0)!==moves.length)throw Error(zh('phase.count'))
  return {chapters,bottom:c.bottom,htm:moves.length,timed,duration_ms:total,manual:!!bottom,
    ambiguous:!bottom&&(choices[1].score-choices[0].score<2||x>Math.max(16,moves.length*.56)),
    tps:total?1000*moves.length/total:null,templates:tables.cases.version}
}

export function inspection(times,support,start){
  if(!times||!support||!(start>0))return 'unknown'
  // 不依据一个失配帧或缺乏证据判错。只在观察期清晰地拍到了连续复原面时给出矛盾提示。
  let first=null,disagree=0,positive=0,span=0
  for(let i=0;i<times.length&&times[i]<start-.1;i++){
    const [mass,fit,uniform]=support.subarray(i*3,i*3+3)
    if(mass>5&&fit>.84)positive++
    if(mass>8&&fit<.66&&uniform>.94){
      first??=times[i];disagree++;span=Math.max(span,times[i]-first)
    }else if(mass>4)first=null
  }
  if(positive>=3)return 'match'
  return disagree>=7&&span>.45?'wrong':'unknown'
}
// 搜索要求终态能复原，但最后一步可能位于录像末端，没有足够画面复核。
// 只对有原始观测时间轴的视觉结果提示，不影响手序、分段、计时和成绩。
export function tailCaution(frames,end,last){
  if(!Number.isInteger(frames)||!Number.isFinite(end)||!Number.isInteger(last?.frame)||
    !Number.isFinite(last?.sec)||last.frame<0||last.frame>=frames||last.sec>end+.001)return null
  const remaining=frames-last.frame-1,span=Math.max(0,end-last.sec)
  if(remaining>=3&&span+.000001>=.1)return null
  return {remaining,ms:Math.round(span*1000)}
}
export function tailMessage(check){
  if(!check)return ''
  return check.remaining?say('detail.tail',{n:check.remaining,ms:check.ms}):say('detail.tailLast')
}

export async function finish(row,answer){
  const {info,ok,reason,attempts,method,mirror,fallback,liveInfo}=answer
  const output={info,ok,reason,attempts,method,mirror,fallback,liveInfo}
  const recorded={videoSeconds:info.videoSeconds,analysis:ok?'ready':'failed',
    result:output,tps:null,prestart:null,dnf:false}
  const events=(answer.events||[]).map(e=>({...e}))
  let start=row.sync?.start
  let duration=row.duration_ms
  if(row.estimated){
    start=events[0]?.sec||0
    duration=events.length?Math.max(1,(events.at(-1).sec-start)*1000):info.videoSeconds*1000
    recorded.duration_ms=duration
    recorded.sync={start,estimated:true}
  }else{
    recorded.check=row.verification?.status||inspection(answer.times,answer.support,start)
    if(!ok&&!row.manualFlag&&recorded.check==='wrong')recorded.wrong=true
  }
  if(!row.estimated){
    const gate=recorded.stopCheck=stopVerdict(answer.stopCheck,row.manualStop)
    if(gate.status==='unsolved'){
      recorded.dnf=true
      recorded.analysis='skipped'
      output.ok=false
      output.reason=zh('phase.mixed')
      if(!row.wrong)recorded.wrong=false
      return recorded
    }
  }
  if(!ok)return recorded
  for(let i=0;i<events.length;i++){
    const e=events[i]
    e.ms=(e.sec-start)*1000
    e.shared=e.frame===events[i-1]?.frame||e.frame===events[i+1]?.frame
  }
  const check=tailCaution(answer.times?.length,answer.times?.at(-1),events.at(-1))
  if(check)output.tailCaution=check
  output.events=events
  if(events.length&&answer.viewTrace)output.viewTrace=answer.viewTrace
  output.final=solved
  output.phases=await analyze(row.initial,events,duration)
  recorded.tps=output.phases.tps
  if(!row.estimated){
    const count=events.filter(e=>e.ms<0).length
    if(count){recorded.prestart={count};recorded.dnf=true}
    const late=events.filter(e=>e.ms>duration)
    if(late.length&&events.at(-1).ms>duration+160)
      output.late_turns={count:late.length,ms:events.at(-1).ms-duration}
  }
  return recorded
}
