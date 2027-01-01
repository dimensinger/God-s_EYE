import assert from 'node:assert/strict'
import test from 'node:test'
import {reviewBgr} from '../src/adapters/puzzles/333/vision/review-track.js'

test('复查缓存复用不改变暖色抑制、通道顺序或像素数量',()=>{
  const a=new Uint8ClampedArray([255,189,120,255,23,105,222,255])
  const b=reviewBgr(a,true)
  assert.deepEqual([...b],[189,189,189,222,105,23])
  assert.deepEqual(reviewBgr(a,false,b),new Uint8Array([120,189,255,222,105,23]))
  assert.equal(reviewBgr(a,true,b),b)
  assert.notEqual(reviewBgr(a.subarray(4),true,b),b)
})
