// 仅在搜索结束后解开无色机身的 24 重朝向歧义。此模块不参与搜索打分和复原判定。
import {zh} from '../../../../core/stored-text.js'
import {FACES,FACELETS,applyNormalized} from '../blind/bld-cube.js'
import {FRAMES,mul,corr} from '../review/view-math.js'
const clip=a=>Math.min(1,Math.max(0,a))
const reflect=v=>[-v[0],v[1],v[2]]
const ref=FACELETS.map(({pos,n})=>FACELETS.findIndex(c=>
  String(c.pos)===String(reflect(pos))&&String(c.n)===String(reflect(n))))
const charts=[false,true].map(mirror=>FRAMES.map(f=>({
  indices:mirror?ref.map(i=>f.indices[i]):f.indices,
  axes:f.rows.map((x,j)=>mirror&&j<3?-x:x)
})))
const digits=s=>Uint8Array.from(s,c=>FACES.indexOf(c))
const bestIndex=a=>{
  let j=0
  for(let i=1;i<a.length;i++)if(a[i]>a[j])j=i
  return j
}
function camera(cam,idx,mirror){
  const j=idx*14,h=mirror?-1:1
  return [h*cam[j],h*cam[j+3],h*cam[j+6],-cam[j+1],-cam[j+4],-cam[j+7],cam[j+2],cam[j+5],cam[j+8]]
}
export function estimatePose(initial,events,cam,local,n,hz,mirror=false){
  if(!events?.length||cam.length!==14*n||local.length!==324*n||n>7200)return null
  const table=charts[+!!mirror]
  let state=initial
  const states=[digits(initial)]
  for(const e of events){
    state=applyNormalized(state,e.move)
    states.push(digits(state))
  }
  const gain=new Float32Array(n*24),mass=new Float32Array(n)
  const hist=new Uint8Array(n*24),prev=new Float32Array(24),next=new Float32Array(24)
  const path=new Uint8Array(n)
  const close=Math.max(1,Math.round(.029*hz))
  let prevCam=null,index=0
  const visible=new Int16Array(54)
  for(let t=0;t<n;t++){
    const base=t*324,off=24*t
    let count=0
    for(let i=0;i<54;i++){
      const j=base+i*6
      let w=0
      for(let k=j;k<j+6;k++)if(local[k]>w)w=local[k]
      if(w<.035)continue
      visible[count++]=i
      mass[t]+=w*(i%9===4?2.1:1)
    }
    while(index<events.length&&events[index].frame<=t)index++
    const st=states[index]
    const before=index&&t-events[index-1].frame<=close?states[index-1]:null
    const after=index<events.length&&events[index].frame-t<=close?states[index+1]:null
    const obs=camera(cam,t,mirror)
    const change=prevCam?Math.max(0,3-corr(obs,prevCam)):0
    const penalty=(.95+1.55*clip(cam[14*t+13]/6))*Math.min(1.5,Math.max(.85,hz/36))*
      (1-.52*clip(change))
    const p=bestIndex(prev)
    for(let v=0;v<24;v++){
      const map=table[v].indices
      let val=0,lo=0,hi=0
      for(let a=0;a<count;a++){
        const i=visible[a],j=base+6*i,l=map[i],w=i%9===4?2.1:1
        val+=w*local[j+st[l]]
        if(before)lo+=w*local[j+before[l]]
        if(after)hi+=w*local[j+after[l]]
      }
      val=Math.max(val,lo-.26,hi-.26)
      gain[off+v]=val
      const swap=prev[v]<prev[p]-penalty
      hist[off+v]=swap?p:v
      next[v]=(swap?-penalty:prev[v]-prev[p])+val
    }
    prev.set(next);prevCam=obs
  }
  let p=bestIndex(prev)
  for(let t=n-1;t>=0;t--){path[t]=p;p=hist[t*24+p]}
  const poses=new Float32Array(n*10)
  for(let t=0;t<n;t++){
    const a=path[t],match=gain[t*24+a]
    let second=0
    for(let v=0;v<24;v++)if(v!==a)second=Math.max(second,gain[t*24+v])
    const fit=match/Math.max(1,mass[t])
    const w=clip((mass[t]-.8)/6)*clip((fit-.37)/.45)*clip((cam[t*14+13]-.45)/3.3)
    const value=w*(.27+.73*clip((match-second+.45)/2.6))
    poses.set(mul(camera(cam,t,mirror),table[a].axes),t*10)
    poses[t*10+9]=value
  }
  return poses
}
// 只保存量化的姿态、质量和原片时间戳，不存格心或额外录像。改机位可复用，无需再推理。
export function packPose(poses,times){
  const n=poses.length/10
  if(!n||!Number.isInteger(n)||n>7200||times.length<n)return
  const bytes=new Uint8Array(n*14),v=new DataView(bytes.buffer)
  for(let t=0;t<n;t++){
    if(!(times[t]>=0&&times[t]<42949)||t&&times[t]<times[t-1])return
    v.setUint32(t*14,Math.round(times[t]*100000),true)
    for(let k=0;k<9;k++)bytes[t*14+4+k]=Math.round(127*Math.max(-1,Math.min(1,poses[t*10+k])))+127
    bytes[t*14+13]=Math.round(255*clip(poses[t*10+9]))
  }
  let raw=''
  for(let i=0;i<bytes.length;i+=8192)raw+=String.fromCharCode(...bytes.subarray(i,i+8192))
  return {version:1,n,packed:btoa(raw)}
}
export function readPose(data){
  if(!data||data.version!==1||!Number.isSafeInteger(data.n)||data.n<4||data.n>7200||
    typeof data.packed!=='string'||data.packed.length!==Math.ceil(14*data.n/3)*4)return null
  let bytes
  try{bytes=Uint8Array.from(atob(data.packed),c=>c.charCodeAt(0))}catch{return null}
  if(bytes.length!==data.n*14)return null
  const rows=[],v=new DataView(bytes.buffer)
  for(let i=0;i<data.n;i++){
    const t=v.getUint32(14*i,true)/1e5
    if(i&&t<rows.at(-1).t)return null
    const mat=Array.from(bytes.subarray(i*14+4,i*14+13),x=>(x-127)/127)
    const weight=bytes[14*i+13]/255
    if(weight&&Math.abs(corr(mat,mat)-3)>.065)return null
    rows.push({t,mat,weight,i})
  }
  return rows
}
// 用原片的展示时间戳重定位，严禁把实时采集的帧号当作导出录像中的帧号。
export function supplement(initial,events,observation,mirror){
  const {cam,local,times,hz}=observation
  if(!events.length||!times?.length||events.some((e,i)=>!Number.isFinite(e.sec)||i&&events[i-1].sec>e.sec))
    throw Error(zh('vision.noStamps'))
  let idx=0
  const anchors=events.map(e=>{
    while(idx+1<times.length&&Math.abs(times[idx+1]-e.sec)<Math.abs(times[idx]-e.sec))idx++
    return {frame:idx,move:e.move}
  })
  const poses=estimatePose(initial,anchors,cam,local,times.length,hz,mirror??observation.mirror)
  if(!poses)throw Error(zh('vision.noPose'))
  return packPose(poses,times)
}
