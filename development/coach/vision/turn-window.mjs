// Causal, bounded-lag motion search. The observation has already been
// coloured once. No candidate may repaint it or contribute to calibration.
import {permutation,angle} from '../../src/adapters/puzzles/333/review/view-math.js'
import {moves} from './recovery.mjs'
const width=56,lag=.58
const identity=Uint8Array.from({length:54},(_,i)=>i)
const perms=[identity,...moves.map(permutation)]
const axis=m=>Math.floor((m-1)/3)
const warm=k=>k===1||k===4
const stamp=a=>String.fromCharCode(...a)
const sort=(a,b)=>a.cost-b.cost

// The warm pair carries less evidence than a change of colour family.
// Measurement costs depend on pixels and geometry only, never on a path.
function measure({views,cells},t){
  const n=cells.length
  const costs=new Float64Array(n*6)
  let mass=0
  for(let j=0;j<n;j++){
    const {p,w,d=0}=cells[j],peak=Math.max(...p)
    const weight=w*(d>.17?.67:1)
    const hot=p[1]+p[4]
    for(let i=0;i<6;i++){
      const b=warm(i)&&hot>.7?.54:1
      costs[j*6+i]=weight*Math.max(0,peak-p[i])*b
    }
    mass+=peak*weight
  }
  const charts=views.map((view,k)=>{
    const slot=Uint8Array.from(cells,q=>view.ids[q.i])
    const at=Array(54)
    for(let i=0;i<n;i++)at[slot[i]]=cells[i]
    // The extra centre evidence from scoredViews has no orientation prior
    // here. A separate prior is evaluated for *each* parent below.
    return {k,view,slot,at,t,center:1.38*(view.weight-view.hit)}
  })
  return {charts,cells,costs,mass,n,t}
}
// A short direct comparison between neighbouring observations. Without
// sufficient common surface it contributes zero. No guessed state is used.
function bonus(previous,chart,cells){
  const delta=new Float64Array(19)
  if(!previous||chart.t-previous.t>.225)return delta
  const {at}=previous,{slot}=chart
  for(let m=0;m<19;m++){
    const map=perms[m]
    let score=0
    for(let i=0;i<slot.length;i++){
      const a=at[map[slot[i]]]
      if(!a)continue
      const b=cells[i],u=a.p,v=b.p
      let dot=0
      for(let c=0;c<6;c++)dot+=u[c]*v[c]
      dot+=.40*(u[1]*v[4]+u[4]*v[1])
      score+=Math.min(a.w,b.w)*(dot-.45)
    }
    delta[m]=score
  }
  const base=delta[0]
  for(let m=0;m<19;m++)delta[m]=Math.min(1.1,Math.max(-1,(delta[m]-base)*.27))
  return delta
}
function orientations(record,prior){
  const dt=prior?record.t-prior.t:Infinity
  const stability=dt>=.46?0:Math.min(1,(.46-dt)/.30)
  const list=record.charts.map(chart=>{
    const d=stability?angle(prior.view.r,chart.view.r):0
    return {chart,cost:chart.center+2.45*stability*Math.min(1,Math.max(0,d-.17)/1.07)}
  }).sort(sort)
  const bound=list[0].cost+1.72
  const viable=list.filter((q,i)=>i<2||q.cost<=bound)
  for(const x of viable)x.delta=bonus(prior,x.chart,record.cells)
  return viable
}
function evaluate(node,poses,record,decay,choices){
  const {n,costs,t}=record,{labels,last}=node
  const elapsed=t-node.at
  for(let m=0;m<19;m++){
    const map=perms[m]
    let transition=0
    if(m){
      transition=1.60+(m%3===0?.36:0)
      if(last){
        if(axis(m)===axis(last)&&elapsed<.126)continue
        if(axis(m)===axis(last))transition+=Math.max(0,.38-elapsed)*3
        if(elapsed<.075)transition+=(.075-elapsed)*16
      }
    }
    const base=node.cost*decay+transition
    let first=Infinity,second=Infinity,a,b,raw,alt
    for(let v=0;v<poses.length;v++){
      const pose=poses[v],indices=pose.chart.slot
      let loss=0
      for(let c=0;c<n;c++)loss+=costs[c*6+labels[map[indices[c]]]]
      const value=pose.cost+loss/(1+.055*loss)-pose.delta[m]
      if(value<first){
        second=first;b=a;alt=raw;first=value;a=pose.chart;raw=loss
      }else if(value<second){second=value;b=pose.chart;alt=loss}
    }
    choices.push({cost:first+base,parent:node,chart:a,m,loss:raw})
    if(second<first+.85)choices.push({cost:second+base,parent:node,chart:b,m,loss:alt})
  }
}
function root(labels,chart=null){
  return {labels,key:stamp(labels),chart,cost:0,path:[],last:0,at:-Infinity,trace:[]}
}
// Check every proposed prefix against the counterfactual in which just
// that action is absent. A layer hidden on the current frame can have
// multiple independent witnesses in the short preceding interval.
function evidence(best,start,skip,t){
  const action=best.path[skip],ids=new Set()
  let yes=start,no=start,map=identity,at=skip,gain=0,seen=0,last=-Infinity
  let firstFit=false,planes=0
  for(const {u,slots,costs,mass} of best.trace){
    if(u<action.t)continue
    while(at<best.path.length&&best.path[at].t<=u){
      const p=perms[best.path[at].m]
      yes=p.map(i=>yes[i])
      if(at!==skip){
        no=p.map(i=>no[i])
        map=p.map(i=>map[i])
      }
      at++
    }
    let score=0,loss=0
    for(let j=0;j<slots.length;j++){
      const k=slots[j],cost=costs[6*j+yes[k]]
      const delta=costs[6*j+no[k]]-cost
      if(delta>.19)ids.add(map[k])
      loss+=cost;score+=delta;planes|=1<<Math.floor(k/9)
    }
    const fit=loss<.23*mass&&mass>=3.1
    if(fit&&score>.38){
      if(u<(best.path[skip+1]?.t??Infinity))firstFit=true
      last=u;seen++
    }
    gain+=score
  }
  const distinct=!!(planes&(planes-1))
  if(!distinct&&best.path.length>skip+1)return false
  return ids.size>=2&&seen>=1&&t-last<=.32&&gain>1.05&&
    (firstFit||seen>=2&&gain>1.9||gain>3.3)
}
function continuations(record,nodes,previous){
  const proposals=[],byPose=new Map()
  const decay=Math.exp(-Math.min(.32,record.t-previous)*.88)
  for(const node of nodes){
    if(!byPose.has(node.chart))byPose.set(node.chart,orientations(record,node.chart))
    evaluate(node,byPose.get(node.chart),record,decay,proposals)
  }
  proposals.sort(sort)
  const accepted=[],seen=new Set(),best=proposals[0].cost
  for(const {cost,parent,chart,m,loss} of proposals){
    if(accepted.length===width||cost-best>8.5)break
    let {labels,key,path,at,last}=parent
    if(m){
      const old=labels,src=perms[m]
      labels=new Uint8Array(54)
      for(let j=0;j<54;j++)labels[j]=old[src[j]]
      key=stamp(labels)
    }
    // Retain competing first actions even if later commuting turns reach
    // the same state. Unobservable order must not be decided by array order.
    const signature=key+String.fromCharCode(chart.k,path[0]?.m||m)
    if(seen.has(signature))continue
    seen.add(signature)
    if(m){
      at=record.t;last=m
      path=path.concat({m,t:record.t})
    }
    const trace=parent.trace.filter(row=>record.t-row.u<=lag)
    trace.push({u:record.t,slots:chart.slot,costs:record.costs,mass:record.mass})
    accepted.push({labels,key,chart,path,at,last,cost:cost-best,loss,trace})
  }
  return accepted
}
export class TurnWindow{
  constructor(){this.clear()}
  clear(){
    this.nodes=null;this.last=-Infinity;this.chart=null
  }
  steady(data,view,t){
    this.clear()
    this.last=t
    const at=Array(54)
    for(const p of data.cells)at[view.ids[p.i]]=p
    this.chart={view,at,t}
  }
  add(data,t,labels){
    if(t-this.last>.42||t<=this.last)this.clear()
    const record=measure(data,t)
    if(!this.nodes)this.nodes=[root(labels,this.chart)]
    let next=continuations(record,this.nodes,this.last)
    this.last=t
    const best=next[0],first=best.path[0]
    const match=1-best.loss/Math.max(.01,record.mass)
    const view=best.chart.view
    const result={view,match}
    // Expire *every* old rival, even if it is not currently the winner.
    if(first&&t-first.t>lag){this.clear();return result}
    this.nodes=next.filter(q=>!q.path.length||t-q.path[0].t<=lag)
    if(!first){
      // A motionless hypothesis close to all observed stickers wins.
      if(match>.91&&next.every(q=>!q.path.length||q.cost>1.1)){
        this.nodes=null;this.chart=best.chart
      }
      return result
    }
    if(match<.715||record.mass<3||view.bad>=2)return {...result,waiting:true}
    const actions=[]
    let agreed=this.nodes,start=labels
    for(let i=0;i<Math.min(best.path.length,3);i++){
      const step=best.path[i],age=t-step.t
      // Expiring a rival is not a reason to count a transition as proven.
      const alternative=next.find(q=>q.path[i]?.m!==step.m)
      const margin=alternative?.cost??8.5
      const strong=match>.9&&margin>2.2&&record.mass>=5
      if(age<(strong?.074:.135)||margin<(age>.31?.92:1.38))break
      if(!evidence(best,start,i,t))break
      actions.push(moves[step.m-1])
      agreed=agreed.filter(q=>q.path[i]?.m===step.m)
      start=perms[step.m].map(k=>start[k])
    }
    if(!actions.length)return {...result,waiting:true}
    this.nodes=agreed.map(q=>({...q,path:q.path.slice(actions.length)}))
    this.chart=best.chart
    return {...result,actions,arrival:first.t}
  }
}
