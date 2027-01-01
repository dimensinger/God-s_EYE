import test from 'node:test'
import assert from 'node:assert/strict'
import {mergeViews,relativeWarm,sparseView} from '../src/adapters/puzzles/333/vision/recovery.js'

const roi={x:.5,y:.5,w:.4,h:.5}
function view(n,offset=0){
  const rows=[],times=[],rois=[]
  for(let i=0;i<12;i++){
    const matrix=new Float32Array(22*n),tiles=new Uint8Array(3*n)
    for(let j=0;j<n;j++){
      const m=j*22,x=27*((j%3)-1),y=27*(Math.floor(j/3)-1)
      matrix[m]=.97;matrix[m+1]=95.5+x-offset;matrix[m+2]=95.5+y
      matrix[m+9]=-x/60;matrix[m+10]=-y/60
      matrix[m+13]=1;matrix[m+4]=j%2?.02:.98;matrix[m+7]=1-matrix[m+4]
      tiles.set(j%2?[202,107,23]:[191,27,19],j*3)
    }
    rows.push({matrix,tiles,surface:new Uint8Array(1)})
    times.push(i/30)
    rois.push({...roi,x:.5+offset*roi.w/192})
  }
  return {rows,times,rois}
}
test('跨取景必须使用同一条时间轴，空输入不能凭空生成观测',()=>{
  const a=view(6),b=view(6)
  assert.equal(mergeViews([a]),null)
  b.times[5]+=.02
  assert.equal(mergeViews([a,b]),null)
  assert.equal(mergeViews([a,sparseView(view(3))]).rows[0].matrix.length,6*22)
  assert.equal(mergeViews([view(0),view(0)]).rows[0].matrix.length,0)
})
test('只从相同物体的可见点补格心，保持原片比例，不修改来源',()=>{
  const a=view(6),b=sparseView(view(8,8)),far=sparseView(view(9))
  far.rois=far.rois.map(r=>({...r,x:.92}))
  const before=structuredClone([a,b,far]),r=mergeViews([a,b,far])
  assert.deepEqual([a,b,far],before)
  assert.equal(r.stats.added,24)
  assert.equal(r.stats.matches,72)
  assert.equal(r.rows[0].matrix.length,8*22)
  assert.equal(r.rows[0].matrix[22*6+1],68.5)
  assert.equal(r.rows[0].surface,a.rows[0].surface)
})
test('红橙标定保留原始证据与其他颜色，缺一个色团时不修改结果',()=>{
  const blank=view(1).rows
  assert.equal(relativeWarm(blank).rows,blank)
  const v=view(6).rows
  const m=v[5].matrix
  m[4]=.38;m[7]=.62
  const copy=structuredClone(v)
  const {rows,stats}=relativeWarm(v)
  assert.deepEqual(v,copy)
  const p=rows[5].matrix
  assert(stats.flips>=1)
  assert(p[4]>p[7])
  assert(Math.abs(p[4]+p[7]-1)<1e-6)
  for(let k=0;k<p.length;k++)if(![4,7].includes(k%22))assert.equal(p[k],m[k])
})
