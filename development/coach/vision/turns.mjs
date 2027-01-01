import {FACES,play} from '../cube.mjs'
import {scoredViews} from './evidence.mjs'
import {FollowColours} from './follow-colours.mjs'
import {moves,Recovery} from './recovery.mjs'
import {ConfirmedColours} from './confirmed-colours.mjs'
import {TurnWindow} from './turn-window.mjs'
export {moves}

// Camera path is causal. The hidden state is the last confirmed cube in fixed
// center colors. No supplied solve, recommended move, final state or timers.
function branch(s,path){
  const state=play(s,path)
  return {state,path,labels:Uint8Array.from(state,c=>FACES.indexOf(c))}
}
const bestFirst=(a,b)=>b.score-a.score
const sharp=p=>Math.max(...p)
function prepare(frame,prev,observed){
  const points=observed.filter(p=>p.w>=.19&&sharp(p.p)>.425)
  const views=scoredViews(frame,points,prev)
  const cells=points.filter(p=>p.i%9!==4)
  const mass=cells.reduce((a,b)=>a+b.w,0)
  const ceiling=cells.reduce((a,b)=>a+b.w*sharp(b.p),0)
  return {cells,views,mass,ceiling}
}
// Keep every possible orientation through the sticker comparison. Let visible
// non-center stickers override a bad center, without observing a hidden face.
function rank(pool,{cells,views,mass,ceiling}){
  for(const node of pool){
    const labels=node.labels
    node.score=-Infinity
    for(const view of views){
      const ids=view.ids
      let hits=0
      for(let j=0;j<cells.length;j++){
        const pt=cells[j]
        hits+=pt.w*pt.p[labels[ids[pt.i]]]
      }
      const score=hits+.47*view.score
      if(score>node.score){
        node.score=score;node.view=view;node.fraction=hits/mass;node.agreement=hits/ceiling
      }
    }
  }
  return pool.slice().sort(bestFirst)
}
function contrast(node,other,cells){
  let gained=0,lost=0,votes=0,aligned=0
  for(const {i,w,p,d=0} of cells){
    const at=node.view.ids[i]
    const jump=p[node.labels[at]]-p[other.labels[at]]
    if(jump>.42){gained+=w*jump;votes++;if(d<.15&&w>.34)aligned++}
    if(jump<-.42)lost-=w*jump
  }
  return {gain:gained-lost,votes,aligned}
}
const beats=(a,b,by)=>a.score-b.score>by
// An exact match to many moderately confident observations can be stronger
// than a few saturated predictions. Keep the absolute contrast checks too.
function disagrees(node,data){
  if(node.view.good<2)return false
  let reliable=0,wrong=0
  for(const {i,p,w,d=0} of data.cells){
    if(w<.42||d>.14||sharp(p)<.81)continue
    reliable++
    if(p[node.labels[node.view.ids[i]]]<.10)wrong++
  }
  // A partial one-turn explanation after a gap can otherwise be committed
  // and become a false baseline for all subsequent views.
  return wrong>=3&&wrong*8>=reliable
}
const matches=(node,data,threshold)=>!disagrees(node,data)&&(node.fraction>threshold||
  data.mass>=6.4&&node.view.good>=2&&node.fraction>.58&&node.agreement>.965)
export class TurnTracker{
  last=-Infinity
  count=0
  constructor(initial,{reference,prior,multiLight,stickerMemory,coupling=0}={}){
    if(![0,1,2,3].includes(coupling))throw Error('未知的跟练策略')
    if(coupling===3)this.window=new TurnWindow()
    this.coupling=coupling
    this.reference=reference
    this.colours=new FollowColours({multiLight,stickerMemory})
    this.tint=this.colours.tint
    this.initialView=prior?.r
    this.setState(initial)
  }
  setState(s,path,carry=false){
    if(!carry)this.window?.clear()
    if(this.coupling){
      if(path)this.confirmed.commit(path)
      else this.confirmed=new ConfirmedColours(s,this.coupling)
    }
    this.state=s
    this.pool=[branch(s,[]),...moves.map(m=>branch(s,[m]))]
    this.pairs=null
    this.recovery=null
    this.pending=null
    this.since=null
    this.clearAt=new Float64Array(54).fill(-Infinity)
    this.trace=null
  }
  gap(){
    this.window?.clear()
    this.colours.clear()
    this.confirmed?.clear()
    this.observed=[]
    this.recovery=null
    this.prev=null;this.pending=null;this.since=null;this.initialView=null
    this.clearAt.fill(-Infinity);this.trace=null
  }
  // A back-layer move can expose only one changing sticker at a time. Require
  // the exact same position to be seen before and after, with the camera
  // orientation anchored. Never decide from a persistent wrong label alone.
  sparse(lead,idle,second,data,t){
    const v=lead.view
    if(lead===idle||lead.fraction<.85||!v.good||v.distance==null||v.distance>.48||
       !beats(lead,second,.34)||!beats(lead,idle,.4))return false
    const direct=new Set()
    let strength=0
    for(const {i,p,w,d=0} of data.cells){
      const j=v.ids[i],next=lead.labels[j],old=idle.labels[j]
      if(next===old||w<.36||d>.15)continue
      if(p[old]>.70)return false
      if(p[next]>.8&&t-this.clearAt[j]<1.1){
        strength+=w*(p[next]-p[old]);direct.add(j)
      }
    }
    if(!direct.size)return false
    let trail=this.trace
    if(!trail||trail.state!==lead.state||t-trail.last>.17){
      this.trace=trail={state:lead.state,first:t,score:0,hits:0,cells:new Set()}
    }
    trail.last=t
    for(const j of direct)trail.cells.add(j)
    trail.hits++;trail.score+=Math.min(1,strength)
    return trail.hits>=4&&trail.score>=2.25&&t-trail.first>=.17&&
      (trail.cells.size>=2||trail.hits>=5&&v.good>=2)
  }
  read(frame){
    const {t}=frame
    const out=(status,actions=[])=>({status,actions,state:this.state})
    if(!Number.isFinite(t)||t<=this.last)return out('stale')
    if(this.initialView){this.prev={r:this.initialView,t:t-.10};this.initialView=null}
    const interval=t-this.last
    if(Number.isFinite(this.last)&&interval>1.2)this.gap()
    this.last=t
    this.observed=[]
    // Two consecutive good pictures can arrive more than 240 ms apart on
    // a slower device. Distinguish this from a run of intervening bad frames.
    if(this.pending&&t-this.pending.last>Math.max(.24,interval+.025))this.pending=null
    if(!frame.r||!frame.points?.length)return out('lost')
    const live=this.colours.read(frame,this.reference)
    this.observed=this.confirmed?.apply(frame,this.reference,live)??live
    const data=prepare(frame,this.prev,this.observed)
    if(data.mass<2.35||data.cells.length<4)return out('limited')
    const all=rank(this.pool,data),idle=this.pool[0],lead=all[0]
    let chosen=null
    let windowResult
    if(this.window){
      if(!this.window.nodes&&lead===idle&&idle.agreement>.95&&matches(idle,data,.72)){
        this.window.steady(data,idle.view,t)
      }else{
        windowResult=this.window.add(data,t,idle.labels)
        if(windowResult.actions){
          const path=windowResult.actions
          this.prev={r:windowResult.view.r,t}
          this.count+=path.length
          this.setState(play(this.state,path),path,true)
          return {...out('commit',path),observedAt:windowResult.arrival}
        }
      }
    }
    const corroborated=!disagrees(lead,data)&&this.sparse(lead,idle,all[1],data,t)
    if(corroborated)chosen=lead
    if((!this.window||interval>.42)&&lead!==idle&&matches(lead,data,.735)&&beats(lead,idle,1.00)&&beats(lead,all[1],.56)){
      const evidence=contrast(lead,idle,data.cells)
      if(evidence.gain>1&&evidence.votes>=2&&data.mass>=3.15)chosen=lead
    }
    if(!chosen&&!windowResult?.waiting&&matches(idle,data,.72)&&!beats(lead,idle,.46)){
      if(idle.fraction>.8||idle===lead){
        this.prev={r:idle.view.r,t}
        this.since=null
        this.recovery=null
        if(idle===lead&&idle.fraction>.84){
          this.pending=null
          for(const {i,w,p,d=0} of data.cells){
            const j=idle.view.ids[i]
            if(w>.34&&d<.15&&p[idle.labels[j]]>.8)this.clearAt[j]=t
          }
        }
        return out('steady')
      }
    }
    this.since??=t
    // A short obstruction may hide one whole move. A two-move catch-up must
    // beat *every* one-move explanation and both constituent turns must matter.
    // Do not manufacture the order of two commuting moves.
    if(!chosen&&t-this.since>=.11&&(lead.fraction<.82||disagrees(lead,data))&&data.mass>=6.4){
      this.pairs??=moves.flatMap(a=>moves.filter(b=>a[0]!==b[0]).map(b=>branch(this.state,[a,b])))
      const [pair,second]=rank(this.pairs,data)
      if(matches(pair,data,.865)&&beats(pair,lead,1.47)&&beats(pair,second,1.04)&&
         pair.path.every(m=>contrast(pair,this.pool[1+moves.indexOf(m)],data.cells).gain>1.42)){
        chosen=pair
      }
    }
    if(!chosen){
      if(lead.fraction>.69&&lead.view.good>0&&lead.view.distance!=null&&lead.view.distance<.55)this.prev={r:lead.view.r,t}
      const elapsed=t-this.since
      this.recovery??=new Recovery()
      const hit=this.recovery.observe(data,t,idle.labels,elapsed>=.6)
      if(hit){
        this.prev={r:hit.view.r,t}
        this.count+=hit.path.length
        this.setState(play(this.state,hit.path),hit.path)
        return {...out('commit',hit.path),recovered:true}
      }
      return {...out(elapsed>1.1?'unsure':'moving'),elapsed,anchored:this.recovery.anchored,seen:this.recovery.count}
    }
    // Check spatial support before updating. Two successive quarters and one
    // half turn are equivalent. Do not wait for a potential second quarter.
    const settled=contrast(chosen,idle,data.cells).aligned>=2
    const prior=this.pending
    if(!prior||prior.state!==chosen.state){
      this.pending={state:chosen.state,first:t,last:t,n:1,settled:0}
    }else{
      prior.last=t;prior.n++
    }
    const pair=chosen.path.length>1,checks=this.pending
    const span=t-checks.first
    if(settled)checks.settled++
    const hold=pair ? .17 : .074
    if(!corroborated&&(checks.n<(pair?3:2)||span<hold||
       (checks.settled<2||!settled)&&span<.23))return out('checking')
    this.prev={r:chosen.view.r,t}
    this.count+=chosen.path.length
    this.setState(chosen.state,chosen.path)
    return out('commit',chosen.path.slice())
  }
}
