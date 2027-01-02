// 物理坐标固定为 URFDLB。每一步按色块组合重新找到棱块、角块本身，拿法不改变它的身份。
import {zh} from '../../../../core/stored-text.js'
export const FACES='URFDLB'
export const NORMAL=[[0,1,0],[1,0,0],[0,0,1],[0,-1,0],[-1,0,0],[0,0,-1]]
export const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
export const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
export const add=(a,b,k=1)=>a.map((x,i)=>x+k*b[i])
export const scale=(a,k)=>a.map(x=>x*k)
export function rotate(v,n,a){
  const c=Math.cos(a)
  return add(add(scale(v,c),cross(n,v),Math.sin(a)),n,dot(n,v)*(1-c))
}
export function turnAngle(move){
  return move[1]==='2'?-Math.PI:move[1]==="'"?Math.PI/2:-Math.PI/2
}
export const FACELETS=Array.from({length:54},(_,i)=>{
  const f=Math.floor(i/9),n=NORMAL[f],up=NORMAL[FACES.indexOf('BUUFUU'[f])]
  const pos=add(add(n,cross(up,n),i%3-1),up,1-Math.floor(i%9/3))
  return {n,pos,face:FACES[f],index:i}
})
export const BLOCKS=[]
for(let x=-1;x<=1;x++)for(let y=-1;y<=1;y++)for(let z=-1;z<=1;z++){
  if(!x&&!y&&!z)continue
  const center=[x,y,z]
  const cells=FACELETS.filter(cell=>cell.pos.every((v,j)=>v===center[j]))
  BLOCKS.push({center,cells})
}
export const identity=colors=>[...colors].sort().join('')
export function firstSlot(phases){
  const rows=phases?.chapters?.filter(ch=>ch.name.startsWith('F2L')&&ch.slot)||[]
  return (rows.find(ch=>ch.end>ch.start)||rows.find(ch=>ch.note===zh('phase.withCross'))||rows[0])?.slot
}
export function slotYaw(bottom,slot){
  const up=scale(NORMAL[FACES.indexOf(bottom)],-1)
  const front=Math.abs(up[2])?[0,1,0]:[0,0,1]
  if(!slot||slot.length!==2)return Math.PI/4
  const [a,b]=[...slot].map(f=>NORMAL[FACES.indexOf(f)])
  if(!a||!b||dot(a,b)||dot(a,up)||dot(b,up))return Math.PI/4
  const slotCenter=add(a,b)
  return Math.atan2(dot(slotCenter,cross(up,front)),dot(slotCenter,front))
}
const pieces=(slot,bottom)=>[identity(slot),identity(slot+bottom)]
const isPair=ch=>!!ch.slot&&ch.name.startsWith('F2L')

// 0 为灰，1 为原色，2 为高光。下一组只提前一组恢复原色，当前组始终优先。
export function shading(state,step,phases,count){
  const chapters=phases?.chapters||[]
  const next=chapters.find(ch=>ch.start<=step&&step<ch.end)
  // 阴影只在十字和 F2L 生效。末层（含跳步、ZBLL 和 AUF）不随块的位置改变原色。
  const crossStage=next&&/^(Cross|X{1,3}C)$/.test(next.name)
  const bottom=phases?.bottom
  if(step>=count||!bottom||!next||(!crossStage&&!isPair(next))){
    return {levels:BLOCKS.map(()=>1),next}
  }
  const pairs=chapters.filter(isPair)
  const top=FACES[(FACES.indexOf(bottom)+3)%6]
  const normal=new Set(),bright=new Set()
  const mark=(slot,set)=>pieces(slot,bottom).forEach(id=>set.add(id))
  let upcoming
  for(const face of FACES){
    if(face!==top&&face!==bottom)(crossStage?bright:normal).add(identity(face+bottom))
  }
  for(const p of pairs){
    if(p.end<=step||p.note===zh('phase.scrambled'))mark(p.slot,normal)
    if(p===next || (crossStage&&p.note===zh('phase.withCross')))mark(p.slot,bright)
  }
  if(!crossStage||next.name==='Cross'){
    // 跳过初态已有槽与零步同步槽，按复盘实际顺序预告下一对。
    upcoming=pairs.find(p=>p.start>=next.end&&p.end>p.start)
    if(upcoming)mark(upcoming.slot,normal)
  }
  const levels=BLOCKS.map(block=>{
    const {cells}=block
    if(cells.length===1)return 1
    const id=identity(cells.map(c=>state[c.index]))
    return bright.has(id)?2:normal.has(id)?1:0
  })
  return {levels,next,upcoming}
}

// 录像以录制起点为零，纯手序以起表为零。抢起表的转动也要留在可播放区间内。
export function replayTimes(events,media,start,duration){
  const ordered=key=>events.every((e,i)=>Number.isFinite(e[key])&&(!i||e[key]>=events[i-1][key]))
  const seconds=ordered('sec'),ms=ordered('ms')
  const synced=!!media&&(seconds||(Number.isFinite(start)&&ms))
  const base=synced?Math.max(0,start||0):0
  const length=Number.isFinite(duration)&&duration>0?duration:events.length*.25
  if(!events.length)return {times:[],base,total:length+base,synced,estimated:false}
  let times
  if(seconds&&media)times=events.map(e=>e.sec)
  else if(ms)times=events.map(e=>base+e.ms/1000)
  else if(seconds)times=events.map(e=>e.sec-(start??events[0].sec))
  else times=events.map((_,i)=>length*(i+1)/events.length)
  const shift=times[0]<0?-times[0]+.15:0
  if(shift)times=times.map(t=>t+shift)
  return {times,base,total:Math.max(length+base+shift,times.at(-1)),synced,estimated:!ms&&!seconds}
}

// 时间戳是转层完成点。同一帧中的多个动作在其前一个时间窗内均分，逐步定位则严格取整步。
export function motionTimeline(events,times){
  const controls=[]
  for(let i=0;i<events.length;){
    let j=i+1
    while(j<events.length&&times[j]===times[i])j++
    const end=times[i]
    const length=Math.min(Math.max(0,end-(times[i-1]??0)),(j-i)*.145)
    for(let k=i;k<j;k++){
      controls.push({begin:end-length*(j-k)/(j-i),end:end-length*(j-k-1)/(j-i)})
    }
    i=j
  }
  return controls
}
export function pose(controls,t,force){
  if(force!=null)return [force,0]
  let lo=0,hi=controls.length
  while(lo<hi){
    const mid=(lo+hi)>>1
    if(controls[mid].end<=t+.00001)lo=mid+1
    else hi=mid
  }
  const c=controls[lo]
  if(!c||t<=c.begin||c.end===c.begin)return [lo,0]
  const amount=(t-c.begin)/(c.end-c.begin)
  return [lo,amount*amount*(3-2*amount)]
}

// 有两个观测时间的半转按原来的两段播放。点击步号仍按合并后的整步定位。
export function timedPose(events,times){
  const keys=[],stamps=[]
  const first=events.findIndex(e=>!e.setup)
  events.forEach((e,i)=>{
    if(e.setup)return
    const end=times[i],gap=e.quarterGap
    if(e.displayQuarter&&gap>0&&gap<=.131&&end-gap>(i===first?0:times[i-1]??0)){
      stamps.push(end-gap,end)
      keys.push([i,0,.5],[i,.5,.5])
    }else{
      stamps.push(end)
      keys.push([i,0,1])
    }
  })
  const controls=motionTimeline(keys,stamps)
  const sample=(t,force)=>{
    // 手动步进和起手动画独立于录像时钟，保留首步原本的时间窗。
    if(Array.isArray(force))return force
    if(force!=null)return [force,0]
    if(first>0&&t<times[0]-.00001)return [0,0]
    const [j,v]=pose(controls,t)
    if(j===keys.length)return [events.length,0]
    const [i,base,factor]=keys[j]
    return [i,base+v*factor]
  }
  // 导出与播放器共用首个动画的真实起点，兼容同帧动作及带中间观测的半转。
  sample.begin=controls[0]?.begin??0
  sample.end=controls.at(-1)?.end??0
  return sample
}
