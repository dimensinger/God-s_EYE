import test from 'node:test'
import assert from 'node:assert/strict'
import {calibrateYellowWhite} from '../src/adapters/puzzles/333/vision/yellow-white.js'

const white=[225,225,225],yellow=[183,212,80],lit=[233,249,172],glare=[249,249,249]
function grid(sample=lit,neutral=white,base=yellow){
  const pixels=[sample,neutral,neutral,neutral,base,base,neutral,base,base]
  const matrix=new Float32Array(22*pixels.length)
  for(const [k,color] of pixels.entries()){
    const i=k*22
    matrix[i]=.95
    matrix[i+1]=62+k%3*18
    matrix[i+2]=62+Math.floor(k/3)*18
    matrix[i+3]=color===base?.025:.975
    matrix[i+6]=1-matrix[i+3]
  }
  return {matrix,tiles:Uint8Array.from(pixels.flat())}
}
// 独立色样用于启动片内校准，空帧隔开不同轨迹。
const empty=()=>({matrix:new Float32Array(0),tiles:new Uint8Array(0)})
const samples=()=>Array.from({length:24},()=>grid())
function checkTrack(points,index,change){
  const stream=[...points,empty(),...samples()]
  const {rows,info}=calibrateYellowWhite(stream)
  assert.equal(info.reason,'active')
  assert.equal(info.tracked,change?1:0)
  if(change)assert(rows[index].matrix[6]>.95)
  else assert.equal(rows[index],points[index])
}
test('样本少、偶发反光、暖光或黄色色差不足时保留原始输入',()=>{
  for(const frames of [[],[grid()],Array.from({length:30},(_,i)=>grid(i<9?lit:white)),
    samples().map(()=>grid(lit,[236,228,191])),samples().map(()=>grid(lit,white,[204,212,164]))]){
    const {rows,info}=calibrateYellowWhite(frames)
    assert.equal(rows,frames)
    assert.notEqual(info.reason,'active')
  }
})
test('连续高光允许沿单个方向追踪，支持向前和向后查找',()=>{
  checkTrack([grid(glare),grid(),grid()],0,true)
  checkTrack([grid(),grid(),grid(glare)],2,true)
})
test('单次证据、分处两侧的证据、断轨和第 15 帧的证据均不补色',()=>{
  checkTrack([grid(glare),grid()],0,false)
  checkTrack([grid(),grid(glare),grid()],1,false)
  checkTrack([grid(glare),empty(),grid(),grid()],0,false)
  const streak=Array.from({length:14},()=>grid(glare))
  const {rows}=calibrateYellowWhite([...streak,grid(),grid(),empty(),...samples()])
  assert.equal(rows[0],streak[0])
  assert(rows[1].matrix[6]>.95)
})
test('位移过大、候选歧义、黄白概率低、邻居运动不支持时停止关联',()=>{
  for(const alter of [
    m=>{m[1]+=9},
    m=>{m[1]+=2;m[23]=60},
    m=>{m[3]=.1;m[4]=.875},
    m=>{m[1]+=6}
  ]){
    const next=grid()
    alter(next.matrix)
    checkTrack([grid(glare),next,grid(),grid()],0,false)
  }
})
test('暖光白格、低置信度与异色保留，只转移黄白概率，原始输入不变',()=>{
  const stream=[grid([255,249,215]),grid(),grid(),grid(glare),grid(),grid(),...samples()]
  stream[1].matrix[0]=.2
  stream[2].matrix[3]=.1
  stream[2].matrix[7]=.875
  const before=structuredClone(stream)
  const {rows,info}=calibrateYellowWhite(stream)
  assert.deepEqual(before,stream)
  assert.deepEqual(calibrateYellowWhite(stream).rows,rows)
  assert.equal(info.tracked,1)
  assert.equal(info.direct,26)
  assert.equal(info.frames,27)
  for(let f=0;f<rows.length;f++){
    if(f<3)assert.equal(rows[f],stream[f])
    const {matrix:m,tiles}=rows[f],raw=stream[f].matrix
    assert.equal(tiles,stream[f].tiles)
    for(let i=0;i<m.length;i++)if(i!==3&&i!==6)assert.equal(m[i],raw[i])
    assert(Math.abs(m[3]+m[6]-raw[3]-raw[6])<1e-6)
    if(f>=3)assert(m[6]>.95)
  }
})
