// 打乱跟踪的逐帧判断。候选是每一步应有的局面，和转错、多转、漏转之后还照着往下转的局面。
// 另外直接看画面和所有应有的局面差多少，都对不上就是错了，不必说得出错在哪一步。
// 持法不靠中心块。中心可能印着标志或反光，所以 24 种摆法都试，由外圈和整面一起决定，中心只算很轻的一票。
import physics from '../../../../vendor/min2phase.js'
import {faces,solved} from '../review/phases.js'
import {distances,limits} from './state-match.js'

const axis=m=>faces.indexOf(m[0])%3
const amount=m=>m[1]==='2'?2:m[1]?3:1
const spell=(face,n)=>face+['',"2","'"][n-1]
const all=Array.from(faces,f=>[1,2,3].map(n=>spell(f,n))).flat()
const same=(a,b)=>a.type===b.type&&a.step===b.step&&a.move===b.move
const twist=(state,m)=>physics.applyMove(state,m)

// 同一条轴上相邻的几步可以换先后，180 度可以分两下转。这些中间样子都不算错。
function partial(moves,k){
  let end=k
  while(end<moves.length&&axis(moves[end])===axis(moves[k]))end++
  let ways=['']
  for(const m of moves.slice(k,end)){
    const parts=amount(m)===2?['',m[0],m[0]+"'",m]:['',m]
    ways=ways.flatMap(w=>parts.map(p=>w+' '+p))
  }
  return ways.map(w=>w.trim().split(/ +/).filter(Boolean))
}
export function hypotheses(moves){
  // 正常打乱 20 步左右，全程都推。手工粘贴的长公式只往后推几步，免得候选太多。
  const nodes=[],index=new Map(),reach=moves.length>100?2:moves.length>25?8:moves.length
  const put=(text,node)=>{
    const old=index.get(text)
    if(old)return old
    const made={text,cells:Uint8Array.from(text,x=>faces.indexOf(x)),next:new Set(),...node}
    index.set(text,made);nodes.push(made)
    return made
  }
  const path=[solved]
  for(const m of moves)path.push(twist(path.at(-1),m))
  const main=path.map((text,step)=>put(text,{kind:'right',step}))
  main.forEach((n,i)=>{if(main[i+1])n.next.add(main[i+1])})
  for(let k=0;k<moves.length;k++){
    if(k&&axis(moves[k-1])===axis(moves[k]))continue
    for(const way of partial(moves,k)){
      const half=way.some(m=>!moves.slice(k,k+way.length+1).includes(m))
      const node=put(way.reduce(twist,path[k]),{kind:'middle',half,step:k})
      if(node.kind==='middle'){main[k].next.add(node);node.next.add(main[k+1]);if(main[k+2])node.next.add(main[k+2])}
    }
  }
  // 先放刚转错的那一下，再放转错以后往下照做的，靠前的解释优先。
  const first=[]
  for(let k=0;k<=moves.length;k++)for(const x of all){
    if(x===moves[k])continue
    const text=twist(path[k],x),fault=k<moves.length?{type:'wrong',step:k,move:x}:{type:'extra',step:k,move:x}
    const node=put(text,{kind:'error',fault,depth:0})
    if(node.kind==='error'){main[k].next.add(node);node.next.add(main[k])}
    first.push([k,x,text,node])
  }
  const follow=(text,node,from,fault)=>{
    for(let i=from;i<Math.min(moves.length,from+reach);i++){
      text=twist(text,moves[i])
      const next=put(text,{kind:'error',fault,depth:i-from+1})
      // 两种说法都走到同一个局面。漏一步和在旁边多转一下反方向是一回事，照漏一步说，其余的说不准。
      if(next.kind==='error'&&next.depth&&!same(next.fault,fault)&&!(fault.type==='extra'&&next.fault.type!=='wrong'&&next.fault.move[0]===fault.move[0]))
        next.unsure=true
      if(next!==node)node.next.add(next)
      node=next
    }
  }
  for(let k=0;k+1<moves.length;k++)
    if(moves[k][0]!==moves[k-1]?.[0])follow(path[k],main[k],k+1,{type:'missed',step:k,move:moves[k]})
  for(const type of ['wrong','extra'])for(const [k,x,text,node] of first){
    // 和上一步同一面的，等于上一步转错了角度，已经在上一步里算过。
    if(k===moves.length||k&&x[0]===moves[k-1][0])continue
    if(type==='wrong')follow(text,node,k+1,{type,step:k,move:x})
    else if(x[0]!==moves[k][0])follow(text,node,k,{type,step:k,move:x})
  }
  nodes.forEach((n,i)=>{n.id=i})
  return nodes
}

const defaults={noise:.1,center:.25,temper:.5,stay:.8,leap:2e-3,slip:.02,back:.04,far:1e-5,junk:.22,least:3.4,cap:9,remote:4}
export class Follower{
  constructor(moves,rotations=globalThis.GE_PHASES.rotations,options={}){
    this.set={...defaults,...options}
    this.rotations=rotations
    this.nodes=hypotheses(moves)
    const n=this.nodes.length
    this.right=this.nodes.filter(x=>x.kind==='right').length
    this.wrong=this.nodes.findIndex(x=>x.kind==='error')
    const {stay,leap,slip,far,back}=this.set,edges=[]
    for(const node of this.nodes){
      const good=[...node.next].filter(x=>x.kind!=='error'),bad=[...node.next].filter(x=>x.kind==='error')
      const fault=node.kind==='error'
      for(const x of good)edges.push([node.id,x.id,(1-stay)*(fault?back:1-slip)/good.length])
      for(const x of bad)edges.push([node.id,x.id,(1-stay)*(fault?1-back:slip)/bad.length])
    }
    this.from=Uint32Array.from(edges,e=>e[0]);this.to=Uint32Array.from(edges,e=>e[1]);this.share=Float64Array.from(edges,e=>e[2])
    this.jump=Float64Array.from(this.nodes,x=>x.kind==='error'?far/(n-this.wrong):leap/this.wrong)
    this.belief=Float64Array.from(this.nodes,x=>x.kind==='right'?(x.step?.3/this.right:.7):x.kind==='middle'?.01/n:1e-3/n)
    this.pose=null;this.last=0
    this.due=this.nodes.slice(0,this.wrong)
  }
  // 和应有的局面最少差多少。180 度转了一半先不算错，所以分开给：all 把它当应有的，strict 不当。
  // reach 给出离已确认的那一步最多能差几步，太远的局面就算碰巧像也不认。
  distance(grid,from=null,reach=Infinity){
    const seen=distances(grid,this.due.map(n=>n.cells),this.rotations)
    if(!seen)return null
    if(from!=null)seen.off=seen.off.map((off,i)=>Math.abs(this.due[i].step-from)>reach?off+this.set.remote:off)
    const least=list=>list.length?Math.min(...list):Infinity
    return {mass:seen.mass,sides:seen.sides,off:seen.off,all:least(seen.off),strict:least(seen.off.filter((_,i)=>!this.due[i].half))}
  }
  // 已经知道停在哪几个局面之一，从那里接着跟。
  settle(ids){
    this.belief.fill(1e-6/this.nodes.length)
    for(const i of ids)this.belief[i]=1/ids.length
    this.pose=null
  }
  // 返回这一帧能不能用，以及最像的错误局面比所有正确局面好多少。
  add(grid){
    const {nodes,set,rotations}=this,n=nodes.length
    const was=this.belief,now=new Float64Array(n)
    for(let i=0;i<n;i++)now[i]=was[i]*set.stay+this.jump[i]
    for(let j=0;j<this.to.length;j++)now[this.to[j]]+=was[this.from[j]]*this.share[j]
    this.belief=now
    const seen=[],cost=new Float64Array(324)
    let mass=0
    const amounts=new Float64Array(6)
    if(grid)for(let i=0;i<54;i++){
      let sum=0
      for(let c=0;c<6;c++)sum+=grid[6*i+c]
      if(sum<.15)continue
      const weight=Math.min(1,sum)*(i%9===4?set.center:1)
      if(i%9!==4)mass+=weight
      amounts[Math.floor(i/9)]+=weight
      seen.push(i)
      for(let c=0;c<6;c++)cost[6*i+c]=-weight*Math.log((1-set.noise)*grid[6*i+c]/sum+set.noise/6)
    }
    if(mass<set.least)return this.normal(null)
    const sides=Array.from(amounts,(m,f)=>[m,f]).sort((a,b)=>b[0]-a[0]).filter(x=>x[0]>1.5)
    const loss=new Float64Array(n).fill(Infinity),turn=new Uint8Array(n)
    const count=seen.length,at=new Uint8Array(count),base=Uint16Array.from(seen,i=>6*i)
    // 上一帧的摆法先算，其余摆法比它差太多就不用算完。
    const look=rot=>sides.slice(0,2).map(x=>Math.floor(rot[x[1]*9]/9))
    const order=[this.last,...rotations.keys()].filter((r,i)=>!i||r!==this.last)
    let limit=Infinity
    for(const r of order){
      const rot=rotations[r]
      for(let j=0;j<count;j++)at[j]=rot[seen[j]]
      // 摆法一般不会突然变，换个看得见的面要多付一点。
      const extra=this.pose&&!this.near(this.pose,look(rot))?2.5:0
      for(let k=0;k<n;k++){
        const cells=nodes[k].cells
        let sum=extra
        for(let j=0,most=Math.min(loss[k],limit);j<count&&sum<most;j++)sum+=cost[base[j]+cells[at[j]]]
        if(sum<loss[k]&&sum<limit){loss[k]=sum;turn[k]=r;limit=Math.min(limit,sum+2*set.cap)}
      }
    }
    for(let k=0;k<n;k++)if(loss[k]>limit)loss[k]=limit
    let best=0,right=0,wrong=this.wrong
    for(let k=1;k<n;k++){
      if(loss[k]<loss[best])best=k
      if(k<this.wrong&&loss[k]<loss[right])right=k
      if(k>this.wrong&&loss[k]<loss[wrong])wrong=k
    }
    // 转到一半、手挡着的画面和谁都不像，整帧不用。
    const rot=rotations[this.last=turn[best]]
    let miss=0
    for(const i of seen){
      if(i%9===4)continue
      let sum=0
      for(let c=0;c<6;c++)sum+=grid[6*i+c]
      miss+=Math.min(1,sum)*(1-grid[6*i+nodes[best].cells[rot[i]]]/sum)
    }
    if(miss>set.junk*mass)return this.normal(null)
    const floor=loss[best]
    for(let k=0;k<n;k++)now[k]*=Math.exp(-set.temper*(loss[k]-floor))
    this.pose=look(rot)
    return this.normal({margin:loss[right]-loss[wrong],best,right,wrong,loss,miss:miss/mass,mass})
  }
  // 只露一面时，和上次看见的两面之一相同就算没换。
  near(a,b){return a.length<b.length?a.every(x=>b.includes(x)):b.every(x=>a.includes(x))}
  normal(frame){
    let sum=0,top=0,error=0
    const p=this.belief
    for(let k=0;k<p.length;k++)sum+=p[k]
    for(let k=0;k<p.length;k++){p[k]/=sum;if(p[k]>p[top])top=k;if(k>=this.wrong)error+=p[k]}
    return {frame,top:this.nodes[top],p:p[top],error}
  }
}

// 错误局面要连着几帧都比所有正确局面明显更像才报。手挡住的几帧不算数，也不打断。
// near 是和应有局面的差距至少多少，一格读错约 4，不够。half 是停在 180 度一半多久才算错。
const rules={margin:1.6,frames:5,hold:.6,sure:.99,gap:2.5,label:.95,back:2,half:2.5,alike:.8,near:4.6,steps:2,pace:4,fit:2.5,seen:3,first:1.5,lost:3,rest:2}
export class MistakeWatch{
  constructor(moves,options={}){
    this.rule={...rules,...options.rule}
    this.follower=new Follower(moves,options.rotations,options.filter)
    this.run=[];this.good=0;this.fault=null;this.odd={all:[],strict:[]}
    this.from=null;this.loose=0;this.sure=null
    this.disarm()
  }
  // 看到还原好的魔方或者任何一个该有的局面，才算开始打乱。在那以前他可能还在复原，什么都不报。
  disarm(){this.armed=this.moving=false;this.wrong=false;this.fault=this.origin=null;this.run=[];this.odd={all:[],strict:[]};this.spots=[];this.climb=[];this.astray=this.rested=0}
  arm(far,now){
    // 两面都对得上就够。只露一面容易碰巧，要一步步跟上几步才算。
    const fits=far.sides>1&&far.mass>=7&&far.strict<this.rule.fit
    const ids=fits?far.off.flatMap((v,i)=>v<this.rule.fit?[i]:[]):[]
    this.spots=fits?this.spots.length?this.spots.map(([id,n])=>[id,n+1]).filter(([id])=>ids.includes(id)):ids.map(id=>[id,1]):[]
    const steady=this.spots.filter(([,n])=>n>=this.rule.seen).map(([id])=>id)
    if(steady.length){
      this.follower.settle(steady)
      const steps=steady.map(id=>this.follower.nodes[id].step)
      this.armed=true;this.moving=Math.min(...steps)>0;this.from=Math.min(...steps);this.loose=0;this.sure=null
      return
    }
    if(now!=null&&now===this.sure&&far.strict<this.rule.fit){
      if(this.climb.at(-1)>now)this.climb=[]
      if(this.climb.at(-1)!==now)this.climb.push(now)
      if(this.climb.length>=3)this.armed=this.moving=true
    }
  }
  // step 是这一帧能确定的进度，看不清时为空。wrong 为真时 fault 指出哪一步，说不准时为空。
  add(grid,stamp){
    const {rule}=this,view=this.follower.add(grid),{frame,top,error}=view,far=this.follower.distance(grid,this.from,rule.steps+rule.pace*this.loose)
    // 画面停着就没在转，不会多走。看不清或在动的时间才算进能走多远。
    const gone=this.last?stamp-this.last.stamp:0
    const still=far&&this.last&&this.alike(this.last.grid,grid)
    // 转一步只动几格，要比得更严才看得出来。
    const turned=this.wrong&&far&&this.last&&!this.alike(this.last.grid,grid,.88)
    if(this.seen!=null&&!still)this.loose+=Math.min(3,stamp-this.seen)
    this.seen=stamp
    if(far)this.last={grid,stamp}
    const now=frame&&top.kind==='right'&&view.p>.9?top.step:null
    if(now!=null&&now===this.sure){this.from=now;this.loose=0}
    if(frame)this.sure=now
    // 复原到最后也会有一两面先拼好，但很快又会转开。还原好的魔方稳稳看了一阵，才是要开始打乱。
    if(!this.moving&&far?.mass>=4.5){
      if(far.off[0]<rule.fit)this.rested+=Math.min(.3,gone)
      else if(far.off[0]>=limits.off)this.rested=0
      if(this.rested>=rule.rest){
        if(!this.armed){this.follower.settle([0]);this.from=0;this.loose=0}
        this.armed=this.moving=true
      }
    }
    if(!this.armed){
      if(far)this.arm(far,now)
      return {wrong:false,fault:null,step:null,view}
    }
    if(now>0)this.moving=true
    if(this.run.length&&stamp-this.run.at(-1).stamp>rule.gap)this.run=[]
    if(frame){
      if(error>rule.sure&&frame.margin>rule.margin&&far?.all>=rule.near)this.run.push({stamp,fault:this.explain()})
      else if(error<.9||frame.margin<-rule.margin)this.run=[]
      this.good=top.kind==='right'&&view.p>.9&&frame.margin<rule.margin?this.good+1:0
    }
    // 还没走出第一步就和谁都不像，多半是还在复原，重新等。第一步转错的要停得久一点才报。
    if(far&&this.stray(far,still,stamp)){
      if(this.moving)this.wrong=true
      else if(!this.run.length){this.disarm();return {wrong:false,fault:null,step:null,view}}
    }
    if(this.run.length>=rule.frames&&stamp-this.run[0].stamp>=(this.moving?rule.hold:rule.first))this.wrong=true
    // 报错以后转了好一阵，既没回到该有的局面，也不是照着那个错误接着打乱，就是在复原重来，不再红着。
    if(this.wrong&&far){
      const said=frame&&error>rule.sure?this.explain():null
      // 转了一阵才冒出来的说法多半是碰巧。
      if(this.astray<1)this.origin??=this.fault
      if(this.good&&far.mass>=7||said&&this.origin&&same(said,this.origin))this.astray=0
      else if(turned&&far.all>=limits.off)this.astray+=Math.min(1,gone)
      if(this.astray>=rule.lost){this.disarm();return {wrong:false,fault:null,step:null,view}}
    }
    if(this.wrong){
      // 是哪一步也要稳住几帧才标红，之后看得更清楚可以改。
      const last=this.run.slice(-3).map(r=>r.fault)
      if(last.length===3&&last.every(f=>f&&same(f,last[0])))this.fault=last[0]
      if(this.good>=rule.back){this.wrong=false;this.fault=this.origin=null;this.astray=0;this.run=[];this.odd={all:[],strict:[]}}
    }
    return {wrong:!!this.wrong,fault:this.fault,step:now,view}
  }
  // 画面停稳，却和所有应有的局面都对不上。尺度和进观察前的核对一样，转动中前后帧不一样就重新数。
  stray(far,still,stamp){
    let hit=false
    for(const [kind,wait] of [['all',limits.span],['strict',this.rule.half]]){
      const list=this.odd[kind],last=list.at(-1),off=far[kind]
      if(off<(far.mass>limits.wide?limits.wideOff:limits.off)){list.length=0;continue}
      if(last&&(stamp-last.stamp>this.rule.gap||!still))list.length=0
      list.push({stamp,off:Math.min(limits.cap,off)})
      if(list.length>=limits.frames&&stamp-list[0].stamp>=wait&&list.reduce((a,r)=>a+r.off,0)>=limits.total)hit=true
    }
    return hit
  }
  alike(a,b,least=this.rule.alike){
    for(const rot of this.follower.rotations){
      let same=0,all=0
      for(let i=0;i<54;i++){
        if(i%9===4)continue
        let sa=0,sb=0,both=0
        for(let c=0;c<6;c++){const x=a[6*rot[i]+c],y=b[6*i+c];sa+=x;sb+=y;both+=x*y}
        if(sa<.3||sb<.3)continue
        all++;same+=both/(sa*sb)
      }
      if(all>=4&&same>=least*all)return true
    }
    return false
  }
  explain(){
    const {nodes,wrong,belief}=this.follower,groups=new Map()
    let sum=0
    for(let k=wrong;k<nodes.length;k++){
      sum+=belief[k]
      if(nodes[k].unsure||belief[k]<1e-4)continue
      const f=nodes[k].fault,key=f.type+f.step+f.move,g=groups.get(key)||{f,p:0}
      g.p+=belief[k];groups.set(key,g)
    }
    const best=[...groups.values()].sort((a,b)=>b.p-a.p)[0]
    return best&&best.p>this.rule.label*sum?best.f:null
  }
}
