import {zh} from '../core/stored-text.js'
import {trimmed} from './timing.js'

// 和成绩表共用筛选范围，计算时始终按停表时间从早到晚排列。
export function filtered(rows,filter,today=new Date().setHours(0,0,0,0)){
  return rows.filter(r=>filter==='all'||(filter==='today'?r.stopped_at>=today:
    filter==='import'?r.imported:filter==='timed'?!r.imported:r.mode===filter&&!r.imported))
}
export const eligible=r=>!r.estimated&&!r.wrong&&Number.isFinite(r.duration_ms)&&r.duration_ms>=0
export const groups=[
  ['cross','Cross','#00826f'],['f2l','F2L','#2255da'],['oll','OLL','#c26a14'],['pll','PLL','#7543bc'],
  ['zbll','ZBLL','#c13d70'],['auf','AUF','#147da1'],['stop',zh('phase.stop'),'#64738d']
]
export const pairs=[
  ['f1','F2L 1','#2255da'],['f2','F2L 2','#00826f'],['f3','F2L 3','#c26a14'],['f4','F2L 4','#7543bc']
]
const all=[...groups,...pairs].map(([key])=>key)
const names=new Map([...groups,...pairs].map(([key,label])=>[label,key]))
for(const name of ['XC','XXC','XXXC'])names.set(name,'cross')

// 只有带计时的真实分段才能产生数值。明确跳过、随十字完成或同步完成的段不额外耗时。
// ZBLL 保持独立，不人为拆出 OLL 和 PLL。抢表的分段时长沿用复盘里的实际动作时间。
export function phaseTimes(row){
  const phases=row.result?.phases
  if(!eligible(row)||row.dnf||!row.result?.ok||!phases?.timed||!Array.isArray(phases.chapters))return null
  const values={}
  for(const chapter of phases.chapters){
    const key=names.get(chapter.name)
    if(!key)continue
    if(Number.isFinite(chapter.ms)&&chapter.ms>=0)values[key]=chapter.ms
    else if(chapter.steps===0&&key!=='stop'&&chapter.ms==null)values[key]=0
  }
  if(pairs.every(([k])=>k in values))values.f2l=values.f1+values.f2+values.f3+values.f4
  return Object.keys(values).length?values:null
}

// 长窗口不用每往前移动一把就重新排序。按时间值排一次序，再用树状数组求最短 k 把之和。
function largeAverage(rows,n){
  const sorted=rows.filter(r=>!r.dnf).sort((a,b)=>a.duration_ms-b.duration_ms)
  const ranks=new Map(sorted.map((r,i)=>[r,i+1]))
  const count=new Int32Array(sorted.length+1),sum=new Float64Array(sorted.length+1)
  const cut=Math.ceil(.05*n)
  const change=(row,sign)=>{
    if(row.dnf)return
    for(let i=ranks.get(row);i<count.length;i+=i&-i){
      count[i]+=sign
      sum[i]+=sign*row.duration_ms
      if(!count[i])sum[i]=0
    }
  }
  function shortest(k){
    let pos=0,total=0
    for(let step=2**Math.floor(Math.log2(count.length));step;step>>=1){
      const i=pos+step
      if(i<count.length&&count[i]<=k){pos=i;k-=count[i];total+=sum[i]}
    }
    return k?Infinity:total
  }
  return {change,average:finished=>finished<n-cut?Infinity:(shortest(n-cut)-shortest(cut))/(n-2*cut)}
}

// 滑动区间按成绩计数。每段单独维护样本数，没复盘、DNF 和未使用该技术的记录不补零。
export function rolling(rows,n,method='ao'){
  if(!Number.isSafeInteger(n)||n<1)throw RangeError(zh('stats.badWindow'))
  const ordered=rows.filter(eligible).sort((a,b)=>a.stopped_at-b.stopped_at||a.num-b.num)
  const steps=ordered.map(phaseTimes)
  const points=[],sums={},counts={}
  const ao=method==='ao'&&n>=3
  const tree=ao&&n>50&&n<=ordered.length?largeAverage(ordered,n):null
  let finished=0,total=0,solves=0
  const change=(i,sign)=>{
    tree?.change(ordered[i],sign)
    if(!ordered[i].dnf){finished+=sign;total+=sign*ordered[i].duration_ms}
    if(!steps[i])return
    solves+=sign
    for(const [key,ms] of Object.entries(steps[i])){
      sums[key]=(sums[key]||0)+sign*ms
      counts[key]=(counts[key]||0)+sign
      if(!counts[key])sums[key]=0
    }
  }
  for(let i=0;i<ordered.length;i++){
    change(i,1)
    if(i>=n)change(i-n,-1)
    if(i+1<n)continue
    const start=i-n+1
    const value=tree?tree.average(finished):ao?trimmed(ordered.slice(start,i+1),n):
      finished?Math.max(0,total/finished):Infinity
    const stages={}
    for(const k of all)if(counts[k])stages[k]=Math.max(0,sums[k]/counts[k])
    points.push({row:ordered[i],first:ordered[start],value,stages,counts:{...counts},solves,finished})
  }
  return {points,total:ordered.length,timed:steps.filter(Boolean).length,excluded:rows.length-ordered.length}
}
