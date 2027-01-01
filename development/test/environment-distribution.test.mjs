import test from 'node:test'
import assert from 'node:assert/strict'
import {buildDistribution,validProfile,applyEnvironment} from '../src/adapters/puzzles/333/vision/environment.js'

const palette=[[224,216,188],[205,27,40],[32,175,64],[225,207,22],[235,125,18],[28,91,204]]
// 每个数组对应一帧中若干块同色贴纸。采集接口只输入几何身份、RGB 和入射角余弦。
const frame=(c,rgb,view,n=5)=>Array.from({length:n},()=>[c,...rgb,view])
const capture=(colors=palette,n=6)=>colors.flatMap((rgb,c)=>Array.from({length:n},()=>frame(c,rgb,.85)))
const good=buildDistribution(capture()).profile
function row(rgb,view=.85,prob=.98){
  const matrix=new Float32Array(22)
  matrix[0]=.96;matrix[1]=74;matrix[2]=77
  matrix[4]=prob;matrix[7]=1-prob
  matrix[13]=Math.sqrt(1-view*view);matrix[15]=view
  return {matrix,tiles:Uint8Array.from(rgb),surface:new Uint8Array(7)}
}

test('每色独立计数，重复贴纸不能代替多个时间点，漏检不借用其他方向的颜色',()=>{
  const sparse=capture(palette,4)
  sparse.push(frame(0,palette[0],.9,1),frame(3,[20,16,7],.8),frame(5,[255,255,255],.82))
  const incomplete=buildDistribution(sparse)
  assert.deepEqual(incomplete.counts,Array(6).fill(4))
  assert.equal(incomplete.profile,null)
  assert.equal(incomplete.required,5)
  const data=capture(palette,5)
  for(const votes of data)votes.push([votes[0][0],150,95,110,.8])
  data.push(frame(2,palette[4],.55))
  const {profile,counts}=buildDistribution(data)
  assert.deepEqual(counts,Array(6).fill(5))
  assert.deepEqual(profile.colors,palette)
  assert.ok(validProfile(JSON.parse(JSON.stringify(profile))))
})
test('每种颜色保留独立角度分量和同角度下不同亮度分量',()=>{
  const data=palette.flatMap((rgb,c)=>[.38,.63,.92].flatMap(v=>[.6,1].flatMap(light=>
    Array.from({length:4},()=>frame(c,rgb.map(x=>Math.round(x*light)),v)))))
  const {views,profile}=buildDistribution(data)
  assert.deepEqual(views,Array(6).fill(3))
  for(const parts of profile.components){
    assert.equal(parts.length,6)
    assert.equal(parts[0].view,.38)
    assert.equal(parts[5].view,.92)
    assert.ok(parts[0].mean[3]<parts[1].mean[3])
    for(const p of parts)assert(p.sigma.every(x=>x>0))
  }
})
test('同一 RGB 随实测视角条件得到不同判定',()=>{
  const data=palette.flatMap((rgb,c)=>[.3,.9].flatMap((v,k)=>{
    const observed=c===1?[200,20+40*k,25]:c===4?[200,60+40*k,25]:rgb
    return Array.from({length:5},()=>frame(c,observed,v))
  }))
  const {profile}=buildDistribution(data)
  assert(validProfile(profile))
  const color=[200,60,25]
  assert(applyEnvironment(row(color,.30,.55),profile).matrix[7]>.5)
  assert(applyEnvironment(row(color,.90,.55),profile).matrix[4]>.5)
})
test('拒绝错误初始握姿、次序错乱、色样重合和损坏的分布参数',()=>{
  for(const pair of [[0,1],[1,4],[0,3],[2,5],[3,4]]){
    const [i,j]=pair
    const colors=palette.map((rgb,c)=>c===i?palette[j]:c===j?palette[i]:rgb)
    assert.equal(buildDistribution(capture(colors)).profile,null)
  }
  for(const patch of [{sigma:[0,0,0,0]},{mean:[1,1,NaN,.9]},{view:2},{n:1},{mean:[0,0,0,0]}]){
    const bad=structuredClone(good)
    Object.assign(bad.components[0][0],patch)
    assert.equal(validProfile(bad),false)
    const input=row(palette[4])
    assert.equal(applyEnvironment(input,bad),input)
  }
})
test('充足色样可纠正高置信红橙错误，概率和、几何和原始观测均保留',()=>{
  const input=row(palette[4]),copy=input.matrix.slice()
  const corrected=applyEnvironment(input,good)
  assert(corrected.matrix[7]>.5)
  assert(Math.abs(corrected.matrix.slice(3,9).reduce((a,b)=>a+b,0)-1)<1e-6)
  assert.deepEqual(input.matrix,copy)
  for(let i=0;i<22;i++)if(i<3||i>8)assert.equal(corrected.matrix[i],copy[i])
  assert.equal(corrected.tiles,input.tiles)
  assert.equal(corrected.surface,input.surface)
})
test('过暗、剪白、模糊和缺乏实测支持的格心保持原结果',()=>{
  const weak=row(palette[4]);weak.matrix[0]=.27
  for(const input of [weak,row([15,10,5]),row([250,254,240]),row([160,22,197]),
    row([200,66,28]),row(palette[4],.1)])
    assert.equal(applyEnvironment(input,good),input)
})
