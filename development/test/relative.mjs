// 合成观测有明确的预期手序。构造时只使用给定方向和基础转动，不提供换握时刻给推断器。
import assert from 'node:assert/strict'
import {relativePath,formatPath,displayMove} from '../src/adapters/puzzles/333/review/relative.js'
import {estimatePose,packPose,readPose} from '../src/adapters/puzzles/333/vision/view-evidence.js'
import {advance,motion,viewBasis,FRAMES,HOME,mul,transpose,onFace,opposite,relativeTurn,
  transform,positions,delta,spinWords} from '../src/adapters/puzzles/333/review/view-math.js'
import {FACES,FACELETS,identity,reframe,turn,home,initialIds,applyNormalized,faceOf} from '../src/adapters/puzzles/333/blind/bld-cube.js'
import {rotate,timedPose} from '../src/adapters/puzzles/333/review/model-state.js'
const sides=Object.keys(positions)
const initial="R F2 U D' L F U' R B D2".split(' ').reduce(applyNormalized,home)
const all=(families)=>families.flatMap(w=>[w,w+"'",w+'2'])
const rotations=all([...'xyz']),widths=all([...'URFDLB'].map(f=>f+'w')),slices=all([...'MES'])
for(const w of all([...'URFDLBMES']))assert.deepEqual(relativeTurn(identity,w),turn(identity,w))
for(const w of [...rotations,...widths,...slices]){
  assert.equal(displayMove(w,'r'),w.replace(/^([URFDLB])w/,(_,f)=>f.toLowerCase()))
  assert.equal(displayMove(w,'Rw'),w)
  assert.deepEqual(relativeTurn(relativeTurn(identity,w),w.endsWith('2')?w:w.endsWith("'")?w.slice(0,-1):w+"'"),identity)
}
// 用轴向转动分解校验宽转。独立旋转 3 层，各层方向取自外层与中层约定。
for(const [word,parts] of Object.entries({
  x:"R M' L'",y:"U E' D'",z:"F S B'",Rw:"R M'",Lw:'L M',Uw:"U E'",Dw:'D E',Fw:'F S',Bw:"B S'"
}))for(const count of [1,2,3]){
  let ids=identity
  for(let n=0;n<count;n++)ids=parts.split(' ').reduce(turn,ids)
  assert.deepEqual(relativeTurn(identity,word+['','','2',"'"][count]),ids)
}
const tag=f=>f.top+f.front
// 每个起手从白顶绿前出发，覆盖零次、一次和两次转体，不依赖姿态推断器的分数。
const lengthCounts=[0,0,0]
for(const g of FRAMES){
  const prefix=spinWords(g)
  lengthCounts[prefix.length]++
  assert.deepEqual(prefix.reduce(relativeTurn,initialIds(initial)),transform(initialIds(initial),g.indices))
}
assert.deepEqual(lengthCounts,[1,9,14])
function synthetic(words,side,first,{hz=30,yaw=7,phase=false,hide=false}={}){
  let frame=first
  const events=[],transitions=[],states=[transform(initialIds(initial),first.indices)]
  let t=0
  for(const word of words){
    t+=.34
    const {axis,angle,kind}=motion(word)
    if(kind!=='rotation'){
      const equivalent=kind==='wide'?opposite(word[0])+word.slice(2):word
      const move=reframe(equivalent,frame.colors)
      events.push({move,sec:t,ms:Math.round(t*1000),frame:Math.round(t*hz)})
    }
    const after=advance(frame,word)
    if(frame!==after)transitions.push({t,frame,after,axis,angle})
    states.push(relativeTurn(states.at(-1),word))
    frame=after
  }
  const poses=[],times=[]
  let j=0
  for(let k=0;k<(t+.29)*hz;k++){
    const sec=k/hz
    while(transitions[j]&&sec>=transitions[j].t+.056)j++
    const c=transitions[j]
    let M=(c?.frame??frame).rows
    if(c&&sec>c.t-.056){
      const u=(sec-c.t+.056)/.112
      M=mul(transpose([[1,0,0],[0,1,0],[0,0,1]].flatMap(v=>rotate(v,c.axis,c.angle*u))),M)
    }
    const cam=viewBasis(side,31+3*Math.sin(k*.17),yaw+3*Math.sin(k*.09))
    poses.push(...mul(cam,M),hide?0:k%14===5?.1:.96)
    times.push(sec)
  }
  const viewTrace=packPose(poses,times)
  const chapters=phase?[{start:0,end:1},{start:1,end:events.length}]:[{start:0,end:events.length}]
  const row={initial,cameraSide:side,result:{viewTrace,events,phases:{chapters}}}
  return {row,states}
}
let count=0,states=0
for(const side of sides)for(const first of FRAMES){
  for(const [group,hz] of [[rotations,30],[widths,60],[slices,30]]){
    const words=['F',...group.flatMap((w,i)=>[w,i%2?'U':"R'"]),'B2']
    const {row,states:s}=synthetic(words,side,first,{hz,phase:true})
    const saved=JSON.stringify(row)
    const path=relativePath(row)
    assert.equal(path.first,tag(first),side+' '+tag(first))
    const lead=path.setup.length,allWords=[...path.setup,...words]
    assert.equal(path.formula,allWords.join(' '),side+' '+tag(first))
    assert.equal(path.nets[0],initial)
    assert.equal(path.offset[0],lead)
    assert.equal(path.chapters[0].start,lead)
    assert(path.events.slice(0,lead).every(e=>e.setup&&e.kind==='rotation'&&e.ms==null&&e.sec==null))
    assert(path.events.slice(lead).every(e=>!e.setup))
    assert.deepEqual(path.states.slice(lead),s)
    assert.equal(path.chapters.map(c=>c.moves).join(' '),words.join(' '))
    const times=path.events.map(e=>e.sec??0)
    const sample=timedPose(path.events,times)
    assert.deepEqual(sample(0),[lead,0])
    assert.deepEqual(sample(times[lead]),[lead+1,0])
    const full=relativePath(row,{expand:true})
    assert.deepEqual(full.setup,path.setup)
    assert.equal(full.wide,0)
    assert.deepEqual(full.states.at(-1),s.at(-1))
    const compact=formatPath(path,'r')
    assert.equal(compact.formula,allWords.map(w=>displayMove(w,'r')).join(' '))
    assert.equal([...path.setup,...path.chapters.map(c=>c.moves)].join(' '),path.formula)
    assert.deepEqual(compact.states.slice(lead),s)
    assert.equal(formatPath(path,'Rw').formula,allWords.join(' '))
    assert.equal(saved,JSON.stringify(row))
    count++;states+=s.length
  }
}
for(const side of sides)for(const first of FRAMES){
  const words=['R',"x'","L'",'U','y','D','F','z','L','B2']
  const {row}=synthetic(words,side,first,{hz:30,yaw:-15})
  assert.equal(relativePath(row).formula,[...spinWords(first),...words].join(' '))
  const changed=relativePath(row,{hold:'UF'})
  assert.equal(changed.first,'UF')
  assert.deepEqual(changed.setup,[])
  assert.deepEqual(changed.states[0],initialIds(initial))
  const manual=relativePath(row,{hold:'DL'})
  assert.deepEqual(manual.setup,['x2',"y'"])
  assert.equal(manual.nets[2][4]+manual.nets[2][22],'DL')
  assert.equal(relativePath(synthetic(words,side,first,{hide:true}).row),null)
}
// 两个同面转动跨分段不合并，低帧率标记，不完整数据退出。
const pair=synthetic(['R','R','U'],'left',HOME,{phase:true,hz:9}).row
pair.result.events[1].sec=.43
assert.equal(relativePath(pair).formula,'R R U')
assert.equal(relativePath(pair).weak,true)
pair.result.phases.chapters=[{start:0,end:3}]
assert.equal(relativePath(pair).formula,'R2 U')
pair.result.events[1].sec=.1
assert.equal(relativePath(pair),null)
assert.equal(readPose(null),null)
assert.equal(readPose({version:1,n:4,packed:'%%%'}),null)
assert.equal(readPose({...pair.result.viewTrace,n:9000}),null)
assert.equal(readPose({...pair.result.viewTrace,packed:'X'+pair.result.viewTrace.packed.slice(7)}),null)
assert.equal(relativePath({result:{events:[]}}),null)
// 镜像图像和局部坐标独立翻转，同一物理持方应恢复相同的右手系。用局部色格投票，不向估计器传入索引。
const reflect=v=>[-v[0],v[1],v[2]]
const ref=FACELETS.map(({n,pos})=>FACELETS.findIndex(c=>String(c.n)===String(reflect(n))&&String(c.pos)===String(reflect(pos))))
let grids=0
for(const side of sides)for(const mirrored of [false,true])for(const local of FRAMES){
  const n=15,cam=new Float32Array(n*14),grid=new Float32Array(n*324)
  const target=mul(viewBasis(side,32,16),FRAMES[7].rows)
  const after=applyNormalized(initial,'B')
  for(let k=0;k<n;k++){
    const st=k<7?initial:after
    const A=local.rows.map((v,j)=>mirrored&&j<3?-v:v)
    const M=mul(target,transpose(A)).map((v,j)=>j<3&&mirrored||j>=3&&j<6?-v:v)
    cam.set(transpose(M),14*k)
    cam[k*14+13]=7
    for(let i=0;i<54;i++){
      if(i%4===k%4)continue
      const idx=local.indices[mirrored?ref[i]:i]
      grid[k*324+6*i+FACES.indexOf(st[idx])]=.91
    }
  }
  const p=estimatePose(initial,[{move:'B',frame:7}],cam,grid,n,30,mirrored)
  for(let i=0;i<n;i++){
    assert.ok(p[10*i+9]>.9)
    for(let j=0;j<9;j++)assert.ok(Math.abs(p[10*i+j]-target[j])<1e-5)
  }
  grids++
}
console.log(JSON.stringify({paths:count,states,mirrorGrids:grids,positions:sides,holds:FRAMES.length,nonSimultaneous:96}))
