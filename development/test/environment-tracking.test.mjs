import test from 'node:test'
import assert from 'node:assert/strict'
import {TurnTracker,startingView,turns} from '../src/adapters/puzzles/333/vision/turn-tracker.js'
import {turnSample} from '../src/adapters/puzzles/333/vision/turn-sample.js'
import {compareColors} from '../src/adapters/puzzles/333/vision/environment-pair.js'
import {buildDistribution} from '../src/adapters/puzzles/333/vision/environment.js'
import {moveDifference,verifySequence,sequence} from '../src/local/environment-check.js'
import {FRAMES,mul,apply,transpose} from '../src/adapters/puzzles/333/review/view-math.js'
import {NORMAL,dot} from '../src/adapters/puzzles/333/review/model-state.js'
const colors=[[236,226,221],[191,28,43],[21,163,56],[241,223,11],[226,109,16],[26,93,221]]
function spin(k,a){
  const s=Math.sin(a),c=Math.cos(a)
  return k<4?[c,0,-s,0,1,0,s,0,c]:[1,0,0,0,c,s,0,-s,c]
}
function frame(k,t,serial=0){
  const real=mul(startingView,mul(spin(k,t*Math.PI/2),turns[k]))
  // 任意重排匿名局部轴，模拟相邻两帧求解器给出的编号完全不同。
  const remap=FRAMES[serial%24].rows
  const rotation=mul(real,remap)
  const patches=[]
  NORMAL.forEach((n,i)=>{
    const view=apply(rotation,n)[2]
    if(view<.27)return
    const id=NORMAL.findIndex(v=>dot(v,apply(remap,n))>.999)
    for(let j=0;j<6;j++)patches.push([i,i*6+j,...colors[id],view])
  })
  return {patches,rotation}
}
function start(){
  const tracker=new TurnTracker()
  for(let i=0;i<6;i++)tracker.update(frame(0,0,i),i/10)
  assert.equal(tracker.step,1)
  return tracker
}
test('几何跟踪跨过 24 种任意局部轴排列，8 次整方翻转后六面身份一致',()=>{
  const tracker=start()
  let i=6
  for(let k=0;k<8;k++){
    for(let j=1;j<=17;j++)tracker.update(frame(k,Math.min(j/12,1),i),i++/10)
    assert.equal(tracker.step,k+2)
  }
  const {profile,views}=buildDistribution(tracker.history)
  assert.deepEqual(profile.colors,colors)
  assert(views.every(count=>count>=2))
})
test('翻错方向、只给首尾、错轴、静止和长时间丢失均不推进',()=>{
  for(const [k,ratio] of [[0,-1],[0,0],[4,1],[0,1]]){
    const tracker=start()
    for(let j=1;j<=14;j++){
      const t=k===0&&ratio===1?1:Math.min(j/10,1)*ratio
      tracker.update(frame(k,t,j),.5+j/10)
    }
    assert.equal(tracker.step,1)
  }
  const tracker=start()
  assert(tracker.update(null,3).reset)
  assert(tracker.update(frame(0,1),3.1).reset)
})
test('颜色分类通道完全写错也不改变几何采样的投影格心和片内实测 RGB',()=>{
  const m=new Float32Array(9*22),image=new Uint8Array(4*192*192)
  const cam=[...transpose(startingView),96,96,26,.055,8]
  for(const i of [1,4,7])cam[i]*=-1
  for(let j=0;j<9;j++){
    const p=apply(startingView,[j%3-1,Math.floor(j/3)-1,1.495])
    const n=apply(startingView,[0,0,1]),o=j*22
    const x=96+26*p[0]/(1-.055*p[2]),y=96-26*p[1]/(1-.055*p[2])
    m[o]=.95;m[o+1]=x;m[o+2]=y;m[o+5]=1
    m.set([n[0],-n[1],n[2]],o+13);m[o+21]=j===4?1:0
    for(let dx=-9;dx<=9;dx++)for(let dy=-9;dy<=9;dy++)
      image.set([...colors[2],255],4*((Math.round(y)+dy)*192+Math.round(x)+dx))
    image.set([255,0,0,255],4*(Math.round(y)*192+Math.round(x)))
  }
  const before=turnSample({matrix:m},cam,image)
  for(let j=0;j<9;j++){m[j*22+5]=0;m[j*22+4]=1}
  assert.equal(before.patches.length,9)
  assert(before.patches.every(v=>v.slice(2,5).join()===colors[2].join()))
  assert.deepEqual(turnSample({matrix:m},cam,image),before)
})
test('同片比较允许原始对照没有色板，漏步、额外和替换动作按最少编辑数统计',()=>{
  const events=sequence.map(move=>({move}))
  const raw={ok:true,info:{environmentEnds:[true,true]},events}
  assert(verifySequence(raw,true).ok)
  assert(!verifySequence(raw).ok)
  assert(verifySequence({...raw,info:{...raw.info,environmentVersion:2}}).ok)
  assert.equal(moveDifference(events),0)
  assert.equal(moveDifference(events.slice(1)),1)
  assert.equal(moveDifference([{move:'F'},...events]),1)
  assert.equal(moveDifference([{move:'B'},...events.slice(1)]),1)
  assert.equal(moveDifference([]),null)
})

test('首尾抽查在同一组投影点上统计改对和改错，跳过中段和无姿态帧',()=>{
  const cam=[...transpose(startingView),96,96,25,.055,9],points=[]
  for(const i of [1,4,7])cam[i]*=-1
  for(const f of [0,2]){
    const n=apply(startingView,NORMAL[f])
    for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++){
      const p=apply(startingView,f===0?[i,1.495,j]:[i,j,1.495])
      const s=25/(1-.055*p[2]),m=new Float32Array(22)
      m.set([.98,96+s*p[0],96-s*p[1]])
      m[3+f]=1;m.set([n[0],-n[1],n[2]],13);m[21]=Number(!i&&!j)
      points.push(...m)
    }
  }
  const right={matrix:new Float32Array(points)},wrong={matrix:right.matrix.slice()}
  wrong.matrix[3]=0;wrong.matrix[4]=1
  const engine={calibrationCamera:r=>r?cam:null}
  const stats=compareColors([wrong,null,wrong,right],[right,null,right,wrong],[0,.15,2,4],engine,startingView)
  assert.deepEqual(stats,{frames:2,total:36,before:35,after:35,gained:1,lost:1,changed:2})
})
