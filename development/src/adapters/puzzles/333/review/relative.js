// 复盘后处理。不写回绝对事件、分段边界、判罚或 TPS。
import {zh} from '../../../../core/stored-text.js'
import {FACES,initialIds,identity,turn,faceOf} from '../blind/bld-cube.js'
import {FRAMES,relativeTurn,transform,permutation,delta,spinWords,
  motion,onFace,compose,transpose,mul} from './view-math.js'
import {estimateGrip} from './view-track.js'

const eq=(x,y)=>x.every((s,i)=>s===y[i])
const key=ids=>Array.from(ids).join(',')
const equiv=new Map()
for(const head of ['Rw','Lw','Uw','Dw','Fw','Bw','M','E','S'])for(const suffix of ['',"'","2"]){
  const word=head+suffix
  equiv.set(key(permutation(word)),word)
}
function single(words){
  return equiv.get(key(words.reduce(relativeTurn,identity)))
}
const holdTag=g=>g.top+g.front
// 只更改显示层，始终以带 w 的记法进行置换和时间轴计算。
export function displayMove(word,notation){
  return notation==='r'&&/^[URFDLB]w(?:2|')?$/.test(word)?word[0].toLowerCase()+word.slice(2):word
}
export function formatPath(path,notation='Rw'){
  if(!path)return null
  const words=path.events.map(e=>e.label=displayMove(e.move,notation))
  path.formula=words.join(' ')
  for(const ch of path.chapters)ch.moves=words.slice(ch.start,ch.end).join(' ')
  return path
}
const secOf=(t,e)=>Number.isFinite(e.ms)?e.ms+(t-e.sec)*1000:undefined
function associate(runs,events,fixed,cuts,hz){
  const matches=new Map()
  let minIndex=0
  for(let k=0;k<runs.length;k++){
    const r=runs[k],turns=spinWords(delta(r.from,r.to))
    if(turns.length!==1)continue
    const half=turns[0].endsWith('2')
    const gap=Math.max(.060,Math.min(.107,1.65/hz))
    let winner
    const previous=runs[k-1]?.t??-Infinity,next=runs[k+1]?.t??Infinity
    for(let i=minIndex;i<events.length;i++){
      const e=events[i]
      if(e.sec<r.t-(half?.19:gap)||e.sec<previous||e.inferred)continue
      if(e.sec>r.t+(half?.19:gap)||e.sec>=next)break
      const a=onFace(fixed[i].move,r.from)
      if(!FACES.includes(a[0]))continue
      const choose=(moves,j,bonus)=>{
        const word=single([...turns,...moves])
        if(!word)return
        const dt=Math.abs((e.sec+events[j-1].sec)/2-r.t)
        if(dt>gap+(half?.045:0))return
        const score=dt-bonus
        if(!winner||score<winner.score)winner={score,i,j,word,r,dt}
      }
      choose([a],i+1,0)
      const f=events[i+1]
      if(!f||cuts.has(i+1)||f.inferred||f.sec>=next||f.sec-e.sec>(half?.16:.066))continue
      const b=onFace(fixed[i+1].move,r.from)
      if(a[0]===b[0]&&(!half||a!==b))continue
      choose([a,b],i+2,.036)
    }
    if(winner){matches.set(r,winner);minIndex=winner.j}
  }
  return matches
}
export function compileRelative(initial,events,grip,chapters=[],expand=false){
  const {runs,initial:first,fixed,hz}=grip
  if(!events.length||fixed.length!==events.length)throw Error(zh('view.noStart'))
  const cuts=new Set(chapters.flatMap(ch=>[ch.start,ch.end]))
  const matches=expand?new Map():associate(runs,events,fixed,cuts,hz)
  let i=0,j=0,frame=first,raw=initialIds(initial)
  // 由标准打乱持方（白顶绿前）到起手。只表示坐标变换，不推造动作时间或并入第一段。
  const setup=spinWords(first)
  const states=[raw],steps=[],offset=[setup.length]
  for(const move of setup){
    steps.push({move,kind:'rotation',setup:true,from:0,end:0})
    states.push(relativeTurn(states.at(-1),move))
  }
  verify()
  function append(move,t,end,flags={}){
    const from=i,last=events[Math.min(events.length-1,Math.max(i,end-1))]
    const prior=steps.at(-1)?.sec??0
    const sec=Math.max(t,prior)
    const spin=end===i
    const k=motion(move).kind
    const e={...(!spin?last:{}),move,sec,ms:secOf(sec,last),from,end,kind:k,...flags}
    if(!spin&&last.quarter&&end-i===1){
      const q=onFace(onFace(last.quarter,fixed[i].before),frame)
      e.displayQuarter=k==='wide'?move.slice(0,2)+q.slice(1):q
    }
    if(k==='wide'||k==='slice'&&end-i>1){
      delete e.displayQuarter;delete e.quarterGap
    }
    states.push(relativeTurn(states.at(-1),move))
    steps.push(e)
    for(;i<end;i++){
      raw=turn(raw,fixed[i].move)
      offset[i+1]=steps.length
    }
  }
  function verify(){
    if(!eq(transform(raw,frame.indices),states.at(-1)))throw Error(zh('view.mismatch'))
  }
  while(i<events.length||j<runs.length){
    const r=runs[j],match=matches.get(r)
    if(r&&(match?i===match.i:!events[i]||r.t<=events[i].sec)){
      if(r.from!==frame)throw Error(zh('view.gap'))
      if(match){
        append(match.word,events[match.j-1].sec,match.j,{coupled:true,uncertain:r.uncertain||match.dt>.047||hz<15})
      }else{
        const list=spinWords(delta(frame,r.to),r.through)
        const end=Math.min(events[i]?.sec??Infinity,r.t)
        for(let n=0;n<list.length;n++){
          append(list[n],end-(list.length-1-n)*.055,i,{uncertain:r.uncertain||list.length>1||hz<15})
        }
      }
      frame=r.to;j++;verify()
      continue
    }
    if(!events[i])throw Error(zh('view.time'))
    const move=onFace(fixed[i].move,frame)
    const a=events[i],b=events[i+1]
    // 两个紧邻同向转动显示为半转。保留中间时间和旋向，绝不跨分段或跨换握合并。
    const pair=b&&!cuts.has(i+1)&&!a.inferred&&!b.inferred&&b.sec>a.sec&&
      (match?match.i>i+1:!r||r.t>b.sec)
    const adj=pair?onFace(fixed[i+1].move,frame):null
    if(pair&&a.move[1]!=='2'&&move===adj&&b.sec-a.sec<=.131){
      append(move[0]+'2',b.sec,i+2,{quarterGap:b.sec-a.sec,displayQuarter:move,halfStart:a.sec,midFrame:a.frame})
    }else if(!expand&&pair&&b.sec-a.sec<=Math.min(.048,1.1/hz)&&
      ('MES'.includes(move[0])||'MES'.includes(adj[0]))&&single([move,adj])?.includes('w')){
      append(single([move,adj]),b.sec,i+2,{coupled:true,uncertain:true})
    }else append(move,a.sec,i+1)
    verify()
  }
  // 转体放在所引入的阶段开头；最后一个动作以后的转体属于结尾。
  offset[events.length]=steps.length
  const mapped=chapters.map(ch=>{
    const start=offset[ch.start],end=offset[ch.end]
    return {...ch,start,end,sourceStart:ch.start,sourceEnd:ch.end,
      moves:steps.slice(start,end).map(e=>e.move).join(' ')}
  })
  const tokens=steps.map(e=>e.move)
  const nets=states.map(st=>Array.from(st,faceOf).join(''))
  return {events:steps,setup,chapters:mapped,nets,states,offset,first:holdTag(first),last:holdTag(compose(frame,fixed.at(-1).after)),
    formula:tokens.join(' '),rotations:steps.filter(e=>e.kind==='rotation'&&!e.setup).length,
    wide:steps.filter(e=>e.kind==='wide').length,uncertain:steps.filter(e=>e.uncertain).length,
    quality:grip.quality,weak:grip.weak,hz,err:grip.err}
}
// 指定首步持方表示相机存在额外的固定偏航或翻转。后续的换握随之共轭换轴。
export function relativePath(row,{side,hold='',expand=false,notation='Rw'}={}){
  const r=row.result,events=r?.events
  if(!events?.length||!r.viewTrace)return null
  const blind=!!r.blind
  const bottom=!blind&&!r.phases?.ambiguous?r.phases?.bottom:null
  const g=estimateGrip(r.viewTrace,events,{side:side||row.cameraSide,bottom,blind})
  if(!g)return null
  const auto=holdTag(g.initial)
  const start=FRAMES.find(f=>holdTag(f)===hold)
  if(start&&start!==g.initial){
    const m=delta(g.initial,start)
    g.initial=start
    for(const s of g.runs){
      s.from=compose(m,s.from);s.to=compose(m,s.to)
      s.through=mul(mul(m.rows,s.through),transpose(m.rows))
    }
  }
  const out=compileRelative(row.initial,events,g,(r.blind||r.phases)?.chapters||[],expand)
  return formatPath({...out,auto},notation)
}
