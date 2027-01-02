import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import physics from '../src/vendor/min2phase.js'
import {solved,faces} from '../src/adapters/puzzles/333/review/phases.js'

const {rotations}=globalThis.GE_PHASES=JSON.parse(readFileSync(new URL('../src/data/phases.json',import.meta.url)))
const {ScrambleProgress}=await import('../src/adapters/puzzles/333/vision/inspect.js')
const {checkText}=await import('../src/adapters/puzzles/333/vision/check.js')
const scramble="R U2 F' L D R' B2 U F L'",moves=scramble.split(' ')

// 镜头只看得见魔方的 U 和 B 两面。摆法编号每帧乱跳，和真实画面一样。logo 把白中心读成橙色。
let seed=5
const random=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296)
function picture(state,{logo=true,blur=0,shown='UB',off=[]}={}){
  const grid=new Float32Array(324),rot=rotations[Math.floor(random()*24)]
  for(let i=0;i<54;i++){
    const at=rot[i]
    if(!shown.includes(faces[Math.floor(at/9)])||random()<.1)continue
    let color=faces.indexOf(state[at])
    if(logo&&at===4)color=faces.indexOf('L')
    if(off.includes(at))color=(color+2)%6
    if(random()<blur)color=Math.floor(random()*6)
    grid[6*i+color]=.9
  }
  return grid
}
function film(turns,{expected=scramble,still=8,...view}={}){
  const progress=new ScrambleProgress(expected),log=[]
  let state=solved,stamp=0
  const show=(image,frames)=>{for(let i=0;i<frames;i++)log.push({turn:log.turn,...progress.add(image(),stamp+=.1)})}
  log.turn=0
  show(()=>picture(state,view),still)
  for(const m of turns){
    state=physics.applyMove(state,m);log.turn++
    show(()=>null,3)
    show(()=>picture(state,view),still)
  }
  return log
}
const alarms=log=>log.filter(r=>r.status==='misscramble')
const change=(k,...x)=>[...moves.slice(0,k),...x,...moves.slice(k+1)]

test('照着打乱转不报错，白中心读成橙色也能跟到底',()=>{
  for(const blur of [0,.08]){
    const log=film(moves,{blur})
    assert.equal(alarms(log).length,0)
    assert.equal(log.at(-1).step,moves.length)
  }
})
test('180 度分两下转，或者对面两步换了先后，都不算错',()=>{
  assert.equal(alarms(film(moves.flatMap(m=>m[1]==='2'?[m[0],m[0]]:[m]))).length,0)
  assert.equal(alarms(film(['U','B','F2','R'],{expected:'U F2 B R'})).length,0)
})
test('转错、多转、漏转都能认出是哪一步，而且不会抢在出错前报',()=>{
  for(const [turns,at,fault] of [
    [change(2,'B'),3,{type:'wrong',step:2,move:'B'}],
    [change(3,'B'),4,{type:'wrong',step:3,move:'B'}],
    // L 和前一步 R' 是对面两层，放在前面后面局面一样，算在前面那一步。
    [change(5,"R'",'L'),7,{type:'extra',step:5,move:'L'}],
    [change(5),6,{type:'missed',step:5,move:"R'"}]
  ]){
    const log=film(turns),first=alarms(log)[0]
    assert(first&&first.turn>=at&&first.turn<=at+1,JSON.stringify([fault,first]))
    assert.deepEqual(log.at(-1).fault,fault)
  }
})
test('改对以后红色消失，接着往下跟',()=>{
  const log=film([...moves.slice(0,4),"D'",'D',...moves.slice(4)])
  assert(alarms(log).length>0)
  assert(alarms(log).every(r=>r.turn<=6))
  assert.equal(log.at(-1).status,'tracking')
  assert.equal(log.at(-1).step,moves.length)
})
test('看不清、手挡住、一闪而过的画面不报',()=>{
  const progress=new ScrambleProgress(scramble)
  let stamp=0
  for(let i=0;i<8;i++)progress.add(picture(solved),stamp+=.1)
  for(let i=0;i<200;i++){
    const wild=new Float32Array(324)
    for(let j=0;j<18;j++)wild[6*Math.floor(random()*54)+Math.floor(random()*6)]=.9
    assert.equal(progress.add(i%5?wild:null,stamp+=.1).status,'tracking')
  }
  const wrong=physics.applyMove(solved,'F')
  for(let i=0;i<8;i++)progress.add(picture(solved),stamp+=.1)
  for(let i=0;i<3;i++)assert.equal(progress.add(picture(wrong),stamp+=.1).status,'tracking')
  for(let i=0;i<8;i++)assert.equal(progress.add(picture(solved),stamp+=.1).status,'tracking')
})
test('连着错几步，说不出错在哪也要报',()=>{
  for(const turns of [['F','D2',"L'",'B'],["B2",'R','F',"D'",'L2','U'],"D' F2 R U2 R F".split(' ')])
    assert(alarms(film(turns,{still:25})).length>0,String(turns))
})
// 从 from 这个局面出发一步步转，每步停 still 帧。
function handle(progress,from,turns,still=8,start=0){
  const log=[];let state=from,stamp=start
  for(const m of ['',...turns]){
    if(m){state=physics.applyMove(state,m);for(let i=0;i<3;i++)log.push(progress.add(null,stamp+=.1))}
    for(let i=0;i<still;i++)log.push(progress.add(picture(state),stamp+=.1))
  }
  return {log,state,stamp}
}
const back=list=>[...list].reverse().map(m=>m[1]==='2'?m:m[1]?m[0]:m+"'")
test('还在复原时不报错，还原好以后接着跟新的打乱',()=>{
  const old="D2 L' F R2 B U' L2 D F' R B2 U".split(' '),mixed=old.reduce((s,m)=>physics.applyMove(s,m),solved)
  const progress=new ScrambleProgress(scramble),a=handle(progress,mixed,back(old))
  assert.equal(a.state,solved);assert.equal(alarms(a.log).length,0)
  assert.equal(alarms(handle(new ScrambleProgress(scramble),mixed,[],60).log).length,0)
  const b=handle(progress,solved,moves,8,a.stamp)
  assert.equal(alarms(b.log).length,0);assert.equal(b.log.at(-1).step,moves.length)
})
test('报错以后改成复原重来，红色会收掉',()=>{
  const progress=new ScrambleProgress(scramble),a=handle(progress,solved,[...moves.slice(0,3),'B','D2'],20)
  assert.equal(a.log.at(-1).status,'misscramble')
  const other="R' D B2 L U F2 R D' B L2 U' F D2 R".split(' '),b=handle(progress,a.state,other,4,a.stamp)
  assert.equal(b.log.at(-1).status,'tracking')
})
test('有一格一直读错，不当成转错',()=>{
  for(const off of [[2],[46]])assert.equal(alarms(film(moves,{off})).length,0)
})
test('只差在红和橙上时先不报，后面看出别的不同再报',()=>{
  const log=film(change(2,'F')),first=log.findIndex(r=>r.status==='misscramble')
  assert(log[first].turn>3)
  assert.deepEqual(log.at(-1).fault,{type:'wrong',step:2,move:'F'})
})
test('180 度只转了一半就停住，过几秒才报',()=>{
  const log=film(['R','U'],{still:40})
  const at=log.findIndex(r=>r.status==='misscramble')
  assert(at>8+3+40+3+20,String(at))
})
test('不管错在哪、说不说得准，都只写同一句',()=>{
  for(const fault of [null,...['wrong','extra','missed'].map(type=>({type,step:6,move:'R'}))])
    assert.equal(checkText({status:'misscramble',fault},true),'检测到打乱错误')
})

test('逐步跟踪报错后，遮挡或停止送帧不应长期阻止进入观察',async()=>{
  const {ScrambleGate}=await import('../src/adapters/puzzles/333/vision/state-match.js')
  const gate=new ScrambleGate(physics.fromScramble(scramble))
  const progress=new ScrambleProgress(scramble)
  const result=handle(progress,solved,[...moves.slice(0,3),'B','D2'],20)
  const last=result.log.at(-1)
  assert.equal(last.status,'misscramble')
  assert.equal(gate.blocks(result.stamp,last),true)
  assert.equal(gate.blocks(result.stamp+1,last),false)
  let report
  for(let i=1;i<=200;i++){
    const stamp=result.stamp+i*.1,empty=i<=100?null:new Float32Array(324)
    gate.add(empty,stamp)
    report=progress.add(empty,stamp)
    if(i>=10)assert.equal(gate.blocks(stamp,report),false)
  }
  assert.equal(report.status,'tracking')
})
