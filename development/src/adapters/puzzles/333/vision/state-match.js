// 画面和给定局面差多少。24 种摆法都试，外圈和整面一起决定，中心块不算，因此标志和反光骗不了它。
// 只看见一面也能比，不要求知道看见的是哪一面。
const pairs=new Set(['14','41','03','30'])
const rules={noise:.1,least:3.4,close:.45}
// 差距的单位是对数似然。一格清楚地读成别的颜色约 4，红橙、白黄容易混，算一半不到。
// 返回每个局面的差距，画面里能用的格子太少时返回 null。
export function distances(grid,states,rotations=globalThis.GE_PHASES.rotations,options=rules){
  const seen=[],{noise,least,close}={...rules,...options}
  let mass=0
  const faces=new Float64Array(6)
  if(grid)for(let i=0;i<54;i++){
    if(i%9===4)continue
    let sum=0,top=0
    for(let c=0;c<6;c++){sum+=grid[6*i+c];if(grid[6*i+c]>grid[6*i+top])top=c}
    if(sum<.15)continue
    const weight=Math.min(1,sum),score=c=>Math.log((1-noise)*grid[6*i+c]/sum+noise/6)
    mass+=weight;faces[Math.floor(i/9)]+=weight
    seen.push([i,Array.from({length:6},(_,c)=>weight*(score(top)-score(c))*(pairs.has(''+top+c)?close:1))])
  }
  if(mass<least)return null
  const turns=[]
  const off=states.map(cells=>{
    let best=Infinity,turn
    for(const rot of rotations){
      let sum=0
      for(const [i,cost] of seen){sum+=cost[cells[rot[i]]];if(sum>=best)break}
      if(sum<best){best=sum;turn=rot}
    }
    turns.push(turn)
    return best
  })
  // misses 是第 n 个局面里读得清楚却对不上的位置。
  const misses=n=>seen.filter(([i,cost])=>cost[states[n][turns[n][i]]]>1.5).map(([i])=>turns[n][i])
  return {mass,sides:faces.filter(m=>m>=3).length,off,cells:seen.length,misses}
}

// 打乱完以后，魔方是不是该有的样子。连着几帧都明显不对才算错，单独一两格读错不算。
export const limits={off:5,cap:12,total:40,frames:4,span:.4,gap:.8,fit:2.5,fits:3,back:6,doubt:2,stale:2,hold:.6,wide:8,wideOff:6.5}
export class ScrambleGate{
  constructor(initial,options={}){
    this.rule={...limits,...options}
    this.states=[Uint8Array.from(initial,x=>'URFDLB'.indexOf(x))]
    this.reset()
  }
  reset(){this.run=[];this.good=this.both=0;this.verdict='unclear';this.erred=false;this.at=-Infinity;this.cells=0;this.conflicts=[]}
  add(grid,stamp){
    const {rule}=this,seen=distances(grid,this.states)
    if(!seen)return this.status(stamp)
    const off=seen.off[0]
    if(this.run.length&&stamp-this.run.at(-1).stamp>rule.gap)this.run=[]
    if(off>=(seen.mass>rule.wide?rule.wideOff:rule.off))this.run.push({stamp,off:Math.min(rule.cap,off)})
    else this.run=[]
    this.good=off<rule.fit&&seen.mass>=4.5?this.good+1:0
    this.both=this.good?this.both+(seen.sides>1):0
    if(this.run.length>=rule.frames&&stamp-this.run[0].stamp>=rule.span&&this.run.reduce((a,r)=>a+r.off,0)>=rule.total){
      this.verdict='wrong';this.erred=true;this.at=stamp;this.conflicts=seen.misses(0);this.cells=seen.cells
    }
    else if(this.good>=(this.erred?rule.back:rule.fits)){
      // 错过一次的要多看几帧才算改对。
      // 只看过一面对得上，另外几面仍可能错，不能算打乱正确。
      this.verdict=this.both>=rule.fits?'match':'partial';this.erred=false;this.at=stamp;this.conflicts=[];this.cells=seen.cells
    }else if(this.verdict==='wrong'&&this.good>=rule.doubt)this.verdict='unclear'
    return this.status(stamp)
  }
  // 运算或相机停顿时，按键也要检查证据时间，不能等下一帧来清掉旧错误。
  blocks(stamp,track){
    const state=this.status(stamp)
    if(state==='wrong')return true
    return state!=='match'&&track?.status==='misscramble'&&stamp-track.evidenceAt<=this.rule.hold
  }
  // wrong 明确不对，match 至少两面都对，partial 只有一面对得上，unclear 没看清或者太久没看见。
  // 打乱的最后一步转完马上就会按空格。那以前的画面当然不对，所以“不对”的结论只管很短一会儿，
  // 一看到对得上的画面也立刻作废。
  status(stamp){return stamp-this.at>(this.verdict==='wrong'?this.rule.hold:this.rule.stale)?'unclear':this.verdict}
}
