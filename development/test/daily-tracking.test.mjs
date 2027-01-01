import test from 'node:test'
import assert from 'node:assert/strict'
import {trajectory} from '../src/adapters/puzzles/333/vision/track.js'

test('滚动取景和整窗回溯在缺框、离群、重复和换目标时保持一致',()=>{
  let seed=828
  const random=()=>(seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296
  for(const hz of [5,12,23.976,25,30,59.94,60,120,125]){
    const frames=Array.from({length:220},(_,i)=>{
      if(i<4||i%23===0||i>117&&i<126)return []
      const x=i>72?180:50
      const a=[x+random()*11,149,85+random()*10,.84,.32,.5]
      if(i%6===0)return [a,a.slice()]
      return [a,[60,118+(i%7),42,random(),.2,.1],[320,8,14,random(),0,.2]]
    })
    for(const batch of [1,2,8]){
      const cache=new WeakMap(),queue=[],lag=Math.max(3,Math.round(.24*hz))
      let pending=0
      for(let t=0;t<frames.length;t++){
        pending++
        queue.push(frames[t])
        while(pending>=batch+lag||t===frames.length-1&&pending){
          const count=Math.min(batch,pending),start=queue.length-pending
          const full=trajectory(queue,hz)
          const partial=trajectory(queue,hz,{start,count,cache})
          assert.deepEqual(partial?.slice(start,start+count),full?.slice(start,start+count))
          pending-=count
          queue.splice(0,Math.max(0,queue.length-Math.round(hz*1.4)))
        }
      }
      assert.equal(pending,0)
    }
  }
})
test('缺框不凭空生成框，两个同分候选优先第一个',()=>{
  assert.equal(trajectory([[],[]],25),null)
  const [p]=trajectory([[[2,3,4,1,0],[12,23,54,1,0]]],25)
  assert.ok(p.every((x,i)=>Math.abs(x-[2,3,7][i])<1e-12))
})
