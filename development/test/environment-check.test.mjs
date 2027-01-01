import test from 'node:test'
import assert from 'node:assert/strict'
import {activeProfile,cameraKey,initial,sequence,verifySequence} from '../src/local/environment-check.js'
import puzzle from '../src/adapters/puzzles/333/index.js'

const valid=()=>({ok:true,events:sequence.map((move,i)=>({move,frame:10+i*8})),
  info:{environmentVersion:1,environmentEnds:[true,true]}})
test('跟拧序列的每个中间组都打乱，只有第六组结束时复原',()=>{
  let state=initial
  for(const [i,m] of sequence.entries()){
    state=puzzle.apply(state,m)
    assert.equal(puzzle.isSolved(state),i===23)
  }
  assert.equal(verifySequence(valid()).ok,true)
})
test('空手序、漏步、多步、补猜和不同的复原公式都不能通过',()=>{
  const all=valid().events
  for(const events of [[],all.slice(0,-1),[...all,...all],all.map(e=>({...e,move:e.move.replace('R','L')})),
    all.map((e,i)=>i===7?{...e,inferred:true}:e)])
    assert.equal(verifySequence({...valid(),events}).ok,false)
  assert.equal(verifySequence({...valid(),ok:false}).ok,false)
})
test('首尾多面证据与本次色板都必须存在',()=>{
  for(const info of [{},{environmentVersion:1},{environmentEnds:[true,true]},
    {environmentVersion:1,environmentEnds:[false,true]},{environmentVersion:1,environmentEnds:[true,false]}])
    assert.equal(verifySequence({...valid(),info}).ok,false)
})
test('现场自动使用仅限同一设备、分辨率、感知模型和有效色样',()=>{
  const camera={connected:true,environmentId:'camera-A',stream:{getVideoTracks:()=>[{}]},video:{videoWidth:640,videoHeight:480}}
  const profile={version:1,colors:[[220,215,200],[204,34,46],[23,155,68],[220,205,32],[241,110,25],[28,105,224]]}
  const cfg={model:'A',environmentCalibration:{key:cameraKey(camera),model:'A',profile}}
  assert.equal(activeProfile(cfg,camera),profile)
  assert.equal(activeProfile({...cfg,model:'C'},camera),null)
  assert.equal(activeProfile({...cfg,environmentCalibration:null},camera),null)
  assert.equal(activeProfile(cfg,{...camera,connected:false}),null)
  assert.equal(activeProfile(cfg,{...camera,environmentId:'camera-B'}),null)
  camera.video.videoWidth=1280
  assert.equal(activeProfile(cfg,camera),null)
})
