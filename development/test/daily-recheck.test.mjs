import assert from 'node:assert/strict'
import {test} from 'node:test'
import {RecheckTracker,strongestPass,recheckOptions} from '../src/adapters/puzzles/333/vision/recheck-track.js'
test('a saved camera palette does not leak into a different network during a retry',()=>{
  const opts=Object.freeze({model:'A',locator:'auto',environment:{version:2}})
  assert.deepEqual(recheckOptions(opts,'A'),opts)
  assert.deepEqual(recheckOptions(opts,'C'),{model:'C',locator:'auto'})
  assert.equal(opts.environment.version,2)
})
test('choose the best observed view without checking its actions',()=>{
  const slow={summary:[1,11,.35],events:[{move:'U'}]},good={summary:[.3,10,.02]}
  assert.equal(strongestPass([{},slow,good]),good)
  assert.equal(strongestPass([good,{...good}]),good)
})
test('direct recheck preserves a non-square view, frame time, and all crop metadata',()=>{
  const v=Object.create(RecheckTracker.prototype)
  const box={x:.25,y:.4,w:.1,h:.2}
  const target={fillRect(){},getImageData(){return {data:'pixel'}}}
  Object.assign(v,{times:[1,2],boxes:[box,box],frames:[],i:0,ctx:target})
  let crop
  const src={displayWidth:800,displayHeight:400,draw:(ctx,...args)=>{assert.equal(ctx,target);crop=args}}
  v.add(src,1)
  assert.deepEqual(crop,[160,120,80,80,0,0,192,192])
  assert.deepEqual(v.take(1),[{rgba:'pixel',stamp:1,roi:box}])
  assert.throws(()=>v.add(src,2.5))
  assert.equal(v.i,1)
  assert.throws(()=>v.add({...src,displayWidth:810},2))
})
test('first-pass recheck uses the same limited canvas as the online tracker',()=>{
  const v=Object.create(RecheckTracker.prototype)
  const box={x:.5,y:.5,w:.2,h:.4,size:.4}
  let crop
  const target={fillRect(){},getImageData(){return {data:'pixel'}},drawImage:(_, ...rest)=>crop=rest}
  const source={canvas:{}}
  Object.assign(v,{times:[.01],boxes:[box],frames:[],i:0,ctx:target,source})
  const src={displayWidth:2048,displayHeight:1024,draw:(ctx,...a)=>{assert.equal(source,ctx);assert.deepEqual(a,[0,0,1024,512])}}
  v.add(src,.01)
  assert.deepEqual(crop,[409.6,153.6,204.8,204.8,0,0,192,192])
  assert.equal(v.take(1)[0].roi,box)
})
