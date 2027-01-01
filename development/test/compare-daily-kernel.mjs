// node test/compare-daily-kernel.mjs [原版.wasm] [新内核.wasm]
// 通过自生成的遮挡、干扰色和缺口，逐项检查普通、快速和阶段搜索的返回值。
import {wasm} from './observations.mjs'
import {turn,identity,invert} from '../src/adapters/puzzles/333/blind/bld-cube.js'
import {Arena} from '../src/adapters/puzzles/333/vision/engine.js'
import assert from 'node:assert/strict'

const kernels=[]
for(const path of [process.argv[2]||'assets/private/engine.wasm',process.argv[3]||'assets/compiled/engine.wasm']){
  process.env.GE_WASM=path;kernels.push(await wasm())
}
let seed=56789
const rand=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)
const run=(w,init,v,p)=>{
  const n=v.length/324,a=new Arena(w)
  try{
    const start=a.alloc(54),local=a.alloc(v.length*4),params=a.alloc(108),events=a.alloc((n*2+3)*4),stat=a.alloc(32)
    a.u8(start,54).set(init)
    a.f32(local,v.length).set(v)
    a.f32(params,p.length).set(p)
    a.f32(stat,8).fill(0);a.i32(events,1).fill(0)
    const t=performance.now()
    const kind=w.search_clip(start,local,n,30,params,events,stat)
    const ms=performance.now()-t
    assert.ok(kind>=0)
    const count=a.i32(events,1)[0]
    return {ms,data:[kind,...a.i32(events,1+2*count),...a.f32(stat,8)]}
  }finally{a.free()}
}
const profiles=[
  [96,0,3.1,.75,.077,1.35,.05,1,.56,1.58,5,4,6.5,.83,0,0,0,0,-1,0,0,0,7,2,0,0,0],
  [144,0,2.35,.5,.057,.8,.05,1,.54,1.7,3,4,7.3,.83,0,0,0,0,-1,0,0,0,7,2,0,.43,.23],
  [296,0,1.1,.29,.057,.76,.05,1,.39,1.04,8,3,6.1,.83,1.3,.17,.62,.1,-1,0,18,0,7,2,0,.42,.23]
]
const results=profiles.map(()=>({ms:[0,0],ok:0,runs:0}))
for(let round=-1;round<8;round++){
  const actions=Array.from({length:28},()=>'URFDLB'[Math.floor(rand()*6)]+['','2',"'"][Math.floor(rand()*3)])
  const state=[...actions].reverse().map(invert).reduce(turn,identity)
  const init=state.map(i=>Math.trunc(i/9))
  let curr=init
  const signal=[],level=(round+1)%5
  for(let j=-1;j<actions.length;j++){
    if(j>-1)curr=turn(curr,actions[j])
    for(let f=0;f<(j===-1?9:j===actions.length-1?12:4);f++){
      const v=new Float32Array(324)
      for(let k=0;k<27;k++)if(rand()>.1+.13*level){
        if(level>1&&j===8)continue
        const c=rand()<level*.10?(curr[k]+1+Math.floor(rand()*5))%6:curr[k]
        for(let u=0;u<6;u++)v[k*6+u]=u===c ? .45+rand()*.6 : rand()*.05
      }
      signal.push(...v)
    }
  }
  for(let j=0;j<profiles.length;j++){
    const p=profiles[j],s=results[j],answers=[]
    for(const idx of round%2?[1,0]:[0,1]){
      const r=run(kernels[idx],init,signal,p)
      answers[idx]=r.data
      if(round>=0)s.ms[idx]+=r.ms
    }
    assert.deepEqual(answers[1],answers[0])
    if(round>=0){s.ok+=Number(answers[1][0]>0);s.runs++}
  }
}
console.log('两版动作、帧号、状态和检查量逐项一致',results)
