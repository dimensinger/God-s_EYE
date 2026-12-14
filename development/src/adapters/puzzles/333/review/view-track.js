// 将连续彩色机身朝向分解成相机安装偏差、手腕摆动与离散持方。动作时间只在解算后使用。
import {dot,cross,scale} from './model-state.js'
import {FRAMES,I,HOME,transpose,mul,corr,viewBasis,closest,angle,opposite,
  fixedSequence,delta,spinWords,compose,undo,position} from './view-math.js'
import {readPose} from '../vision/view-evidence.js'
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x))
const unit=v=>scale(v,1/Math.max(.001,Math.sqrt(dot(v,v))))
const degrees=180/Math.PI
const normalize=m=>{
  const x=unit(m.slice(0,3)),z=unit(cross(x,m.slice(3,6)))
  return x.concat(cross(z,x),z)
}
function neutral(samples,side,bottom,pitch=27){
  const seed=viewBasis(side,pitch),prior=transpose(seed)
  let center=seed
  // 相邻帧可见面会变动，安装角基本不变。将 24 个对称姿态折回同一象限再迭代。
  for(let pass=0;pass<7;pass++){
    const prev=transpose(center)
    const sum=seed.map(x=>x*samples.length*.068)
    for(const s of samples){
      if(s.weight<.065)continue
      const m=mul(prev,s.adjusted)
      let q=closest(m)
      if(bottom&&s.stage>.22){
        let score=corr(m,q.rows)+(s.top(q)===opposite(bottom)?.47:0)
        for(const f of FRAMES)if(s.top(f)===opposite(bottom)&&corr(m,f.rows)+.47>score){
          score=corr(m,f.rows)+.47;q=f
        }
      }
      const b=mul(s.adjusted,transpose(q.rows))
      const e=Math.max(0,3-corr(b,center))
      const w=s.weight*s.weight*(.6+.4*s.dt)/(.44+e*1.6)
      for(let i=0;i<9;i++)sum[i]+=b[i]*w
    }
    center=normalize(sum)
  }
  // 极侧角拍摄下，不以弱证据跨过 45° 的象限边界。
  if(closest(mul(prior,center))!==HOME)return seed
  return center
}
const changes=FRAMES.map(a=>FRAMES.map(b=>{
  const v=delta(a,b)
  if(v===HOME)return 0
  return spinWords(v).length>1?2.15:corr(I,v.rows)<0?1.67:1
}))
const bestIndex=a=>{let j=0;for(let i=1;i<a.length;i++)if(a[i]>a[j])j=i;return j}
function decode(samples,anchor,bottom,amount,priorTop){
  const base=transpose(anchor),n=samples.length
  const history=new Uint8Array(n*24)
  const prev=new Float64Array(24),next=new Float64Array(24)
  for(let i=0;i<n;i++){
    const s=samples[i]
    s.os=mul(base,s.adjusted)
    const w=s.weight*s.dt
    const step=i?Math.max(0,3-corr(s.os,samples[i-1].os)):0
    const penalty=amount*(1-.25*clamp(step,0,1))
    for(let g=0;g<24;g++){
      let from=g,score=prev[g]
      if(i)for(let v=0;v<24;v++){
        const val=prev[v]-changes[v][g]*penalty
        if(val>score){from=v;score=val}
      }
      history[i*24+g]=from
      const f=FRAMES[g],dist=Math.max(0,3-corr(s.os,f.rows))
      // 柔性先验仅在近似并列时帮助选择相邻持方。大幅离开后仍允许 x、z 转体。
      const top=bottom&&s.stage>.22&&s.top(f)===opposite(bottom)?.20:0
      const grip=priorTop&&s.stage>.05&&f.top===priorTop?.08:0
      next[g]=score+w*(top+grip-2.8*dist/(2.8+dist))
    }
    prev.set(next)
  }
  const grips=[]
  let k=bestIndex(prev)
  for(let i=n-1;i>=0;i--){grips[i]=FRAMES[k];k=history[24*i+k]}
  return grips
}
function transition(rows,lo,k,end,first,second,hz){
  const d=angle(first.rows,second.rows)
  const minHold=Math.min(.15,1.35/hz)
  let start=k-1,stop=k
  function around(to,inc,target){
    const anchor=rows[to].t
    let j=to
    for(;j>=lo&&j<end&&Math.abs(rows[j].t-anchor)<.26;j+=inc){
      if(rows[j].weight>.26&&angle(rows[j].os,target.rows)<d*.33)break
    }
    return clamp(j,lo,end-1)
  }
  start=around(start,-1,first);stop=around(stop,1,second)
  const a=rows[start],b=rows[stop]
  const ratio=i=>clamp((angle(rows[i].os,first.rows)-angle(rows[i].os,second.rows))/d,-1,1)
  let cut=k
  for(let i=start+1;i<=stop;i++)if(ratio(i-1)<=0&&ratio(i)>=0)cut=i
  const u=ratio(cut-1),v=ratio(cut)
  const l=rows[cut-1],r=rows[cut]
  const t=l.t+(r.t-l.t)*(v>u?clamp(-u/(v-u),.1,.9):.5)
  const uncertain=[a,b].some(s=>s.weight<.28)||r.t-l.t>.19||b.t-a.t>.42||
    (stop-start<1)||rows[k-1].t-rows[lo].t<minHold*.3||rows[end-1].t-rows[k].t<minHold*.3
  const through=mul(rows[Math.floor((start+stop)/2)].os,transpose(first.rows))
  return {from:first,to:second,t,lo:a.t,hi:b.t,uncertain,through}
}
export function estimateGrip(viewTrace,events,{side='left',bottom,blind=false,pitch=27}={}){
  const data=readPose(viewTrace)
  if(!data||!events.length||events.some((e,i)=>!Number.isFinite(e.sec)||i&&events[i-1].sec>e.sec))return null
  const a=events[0].sec,b=events.at(-1).sec
  const hz=(data.length-1)/Math.max(.01,data.at(-1).t-data[0].t)
  if(!(hz>=3&&hz<=160))return null
  const fixed=fixedSequence(events),rows=[]
  let idx=0
  for(const o of data){
    if(o.t<a-.235||o.t>b+.135)continue
    while(idx<events.length&&events[idx].sec<=o.t)idx++
    const current=fixed[idx]?.before||fixed.at(-1).after
    let weight=o.weight
    for(const j of [idx-1,idx]){
      if(fixed[j]&&fixed[j].after!==fixed[j].before&&Math.abs(o.t-events[j].sec)<.047)weight*=.15
    }
    const dt=clamp(15*((data[o.i+1]?.t??o.t)-(data[o.i-1]?.t??o.t)),.23,2.4)
    const stage=(o.t-a)/Math.max(b-a,.01)
    rows.push({...o,dt,stage,weight,adjusted:mul(o.mat,transpose(current.rows)),top:g=>compose(g,current).top})
  }
  const seen=rows.filter(s=>s.weight>.28)
  const coverage=seen.length/Math.max(rows.length,1)
  if(seen.length<3||coverage<.19||seen.at(-1).t-seen[0].t<.50*(b-a))return null
  const anchor=neutral(rows,side,bottom,pitch)
  const k=hz<15?1.37:1.46
  const first=decode(rows,anchor,bottom,k)
  const mass={}
  for(let i=0;i<rows.length;i++){
    const top=first[i].top
    mass[top]=(mass[top]||0)+rows[i].weight
  }
  const common=Object.keys(mass).sort((a,b)=>mass[b]-mass[a])[0]
  const g=decode(rows,anchor,bottom,k,mass[common]>.55*Object.values(mass).reduce((a,b)=>a+b)?common:null)
  const cuts=[0]
  for(let i=1;i<g.length;i++)if(g[i]!==g[i-1])cuts.push(i)
  cuts.push(g.length)
  const switches=[]
  for(let j=1;j<cuts.length-1;j++){
    const i=cuts[j],item=transition(rows,cuts[j-1],i,cuts[j+1],g[i-1],g[i],hz)
    switches.push(item)
  }
  // 相邻两个同向四分之一转只在中间几乎没有稳定持方时视为半转。
  const runs=[]
  for(const s of switches){
    const last=runs.at(-1)
    if(last&&s.t-last.t<.225&&s.lo-last.hi<.066&&
        delta(last.from,last.to)===delta(s.from,s.to)&&last.from!==s.to){
      last.to=s.to;last.t=(last.t+s.t)/2;last.hi=s.hi
      last.uncertain||=s.uncertain
    }else runs.push({...s})
  }
  let initial=g[0]
  while(runs.length&&runs[0].t<a-.115)initial=runs.shift().to
  if(runs.at(-1)?.t>b+.085)runs.pop()
  const errors=rows.map((s,i)=>angle(s.os,g[i].rows)*degrees).sort((a,b)=>a-b)
  const err=errors[Math.floor(errors.length*.5)]
  const quality=Math.round(coverage*100)
  return {initial,runs,fixed,anchor,quality,hz,err,side:position(side),weak:err>39||coverage<.52||hz<15}
}
