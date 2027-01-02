// 文字使用当前复盘的记法。导出视角只影响临时路径，不写回成绩和相机偏好。
import {say} from '../../../../core/i18n.js'
import {zh} from '../../../../core/stored-text.js'
import {relativePath} from './relative.js'
import {FRAMES,spinWords,relativeTurn,fixedSequence,position} from './view-math.js'
import {initialIds,faceOf,walk,cellPiece,pieces,BLOCKS,aligned} from '../blind/bld-cube.js'
import {stepName} from '../../../../local/labels.js'
import {groupTitle} from '../blind/bld-groups.js'
import {replayPath} from '../blind/bld-replay.js'
import {replayTimes,timedPose,shading} from './model-state.js'

function caption(ch,blind){
  if(blind)return groupTitle(ch)
  if(ch.name==='Cross')return 'cross'
  const pair=/^F2L\s+(\d+)$/.exec(ch.name)
  if(pair)return 'F2L pair-'+pair[1]+(ch.tag?' · '+ch.tag:'')
  return stepName(ch.name)
}

export function reconstruction(row,relative=null){
  const {events,blind,phases}=row.result
  const lines=[row.scramble.trim()+' //scramble','']
  let setup=relative?.setup||[]
  if(!relative&&blind){
    const pose=FRAMES.find(g=>g.front===row.scheme.front&&g.top===row.scheme.top)
    if(pose)setup=spinWords(pose)
  }
  if(setup.length)lines.push(setup.join(' ')+' //'+say(blind?'export.setupBlind':'export.setup'))
  const chapters=relative?.chapters||(blind||phases)?.chapters||[]
  const words=relative?relative.events.map(e=>e.label||e.move):events.map(e=>e.display||e.move)
  let cursor=relative?.setup.length||0
  const part=(end,label)=>{
    if(end<=cursor)return
    lines.push(words.slice(cursor,end).join(' ')+' //'+label)
    cursor=end
  }
  for(const ch of chapters){
    if(ch.end<=ch.start)continue
    part(ch.start,'moves')
    part(ch.end,caption(ch,blind))
  }
  part(words.length,'moves')
  if(blind&&!blind.complete)lines.push('//'+say('export.partial'))
  return lines.join('\n')
}

export function cameraPath(row,cfg,side){
  if(side==='absolute')return null
  return relativePath(row,{side,hold:side===position(row.cameraSide||cfg.cameraSide)?row.startHold:'',
    expand:!!row.expandWide,notation:cfg.wideNotation})
}

// 盲拧使用编码所属的贴纸跟踪块。归位块保留原色，当前组高亮，其余块置灰。
function blindShades(row,events,states,chapters,lead){
  const raw=walk(row.initial,row.result.events,row.scheme)
  const highlights=new Map()
  for(const ch of chapters){
    const frame=raw.frames[ch.sourceStart??ch.start]
    highlights.set(ch,new Set(ch.touched.map(s=>cellPiece[frame[pieces[s][0]]])))
  }
  const scheme=FRAMES.find(g=>g.top===row.scheme.top&&g.front===row.scheme.front).reverse
  return i=>{
    const ch=chapters.find(ch=>ch.start<=i+lead&&ch.end>i+lead)
    if(!ch||i>=events.length)return null
    const active=highlights.get(ch)
    const state=states[i],normal=aligned(state)
    return BLOCKS.map(({cells})=>{
      if(cells.length===1)return 1
      const id=state[cells[0].index]
      if(active.has(cellPiece[scheme[id]]))return 2
      return pieces[cellPiece[id]].every(j=>normal[j]===j)?1:0
    })
  }
}

export function animationPlan(row,relative=null){
  const {result}=row,blind=!!result.blind,lead=relative?.setup.length||0
  const chapters=relative?.chapters||(result.blind||result.phases)?.chapters||[]
  const phases=relative&&result.phases?{...result.phases,chapters}:result.phases
  let events,states
  if(relative){
    events=relative.events.slice(lead)
    states=relative.states.slice(lead)
  }else{
    // 白顶绿前开始，中层转动后继续按物理中心的方向解释后续手序。
    if(blind){
      const neutral=replayPath({...row,scheme:{...row.scheme,top:'U',front:'F'}})
      events=neutral.events
    }else{
      const fixed=fixedSequence(result.events)
      events=result.events.map((e,i)=>({...e,move:fixed[i].move}))
    }
    states=[initialIds(row.initial)]
    for(const e of events)states.push(relativeTurn(states.at(-1),e.move))
  }
  // 复原后放下魔方的换握不延长片尾。
  while(events.at(-1)?.kind==='rotation'){events.pop();states.pop()}
  if(!events.length)throw Error(zh('export.noMoves'))
  const nets=states.map(st=>Array.from(st,faceOf).join(''))
  if(result.ok&&!nets.at(-1).match(/^(?:(.)\1{8}){6}$/))throw Error(zh('export.unsolved'))
  const timeline=replayTimes(events,true,row.sync?.start,row.duration_ms/1000)
  // 视频以完成转层的时刻作锚点。整体平移后即使首步在第零帧也能显示完整转层。
  const times=timeline.times.map(t=>t-timeline.times[0]+Math.max(1,events.length*.16))
  const sample=timedPose(events,times)
  const span=sample.end-sample.begin
  if(!(span>0&&Number.isFinite(span)))throw Error(zh('export.badTime'))
  const levels=blind?blindShades(row,events,states,chapters,lead):
    i=>shading(nets[i],i+lead,phases,events.length+lead).levels
  const masks=new Map()
  function frame(seconds,shadow=false){
    const [i,amount]=seconds<1?[0,0]:seconds>=1+span?[events.length,0]:sample(sample.begin+seconds-1)
    const event=events[i]
    if(shadow&&!masks.has(i))masks.set(i,levels(i))
    return {index:i,state:nets[i],levels:shadow?masks.get(i):null,move:event?.move,amount,
      reverseHalf:!!event?.displayQuarter?.endsWith("'")}
  }
  return {duration:span+2,frame,estimated:timeline.estimated,steps:events.length,first:nets[0][4]+nets[0][22]}
}
