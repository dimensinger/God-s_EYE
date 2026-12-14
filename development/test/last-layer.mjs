import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {analyze,faces,solved} from '../src/adapters/puzzles/333/review/phases.js'
import {FRAMES} from '../src/adapters/puzzles/333/review/view-math.js'
import {training} from '../tools/ruf.mjs'
import physics from '../src/vendor/min2phase.js'
import {signature,lastLayer,fastest,stages} from '../src/adapters/puzzles/333/review/last-layer.js'
const catalog=JSON.parse(readFileSync('assets/private/cases.json'))

const best=fastest(catalog)
assert.equal(FRAMES.length,24)
const simple=training(["U'","U'","L","U2","L'","U"],'D')
assert.equal(simple.formula,"R U2 R'")
assert(simple.pre.endsWith('2')&&simple.post)
assert.throws(()=>training(["U","U'"],'D'))
const physical=(alg,word)=>{
  const frame=FRAMES.find(g=>g.top===alg.top&&g.front===alg.front)
  assert(frame)
  return word.map(m=>frame.colors[faces.indexOf(m[0])]+m.slice(1))
}
assert.equal(catalog.length,100)
assert.equal(best.size,52)
assert.equal(catalog.filter(o=>!o.OLL).length,29)
assert.deepEqual(catalog.map(r=>r.id),Array.from({length:100},(_,i)=>String(i+1).padStart(3,'0')))
for(const [name,total,classes] of [['OLL',69,33],['PLL',60,19]]){
  const entries=catalog.filter(r=>r[name]?.key)
  assert.equal(entries.length,total)
  assert.equal(new Set(entries.map(r=>r[name].key)).size,classes)
  for(const r of entries){
    const p=r[name]
    assert(p.key.startsWith(name+'/')&&p.ms>0&&p.at>0)
    const core=p.alg.formula.split(' ')
    const count=(w,letters)=>w.filter(m=>letters.includes(m[0])).length
    for(const frame of FRAMES){
      const alt=core.map(m=>frame.toLocal[faces.indexOf(m[0])])
      const delta=count(core,'RUF')-count(alt,'RUF')
      assert(delta>0||delta===0&&count(core,'RU')>=count(alt,'RU'))
    }
    assert(Math.abs(r.OLL.at+r.OLL.ms/1000-r.PLL.at)<.00001)
    const candidates=entries.filter(o=>o[name].key===p.key)
    const chosen=candidates.sort((a,b)=>a[name].ms-b[name].ms||a.solve-b.solve||a.id.localeCompare(b.id))[0]
    assert.equal(best.get(p.key),chosen)
    assert.equal(fastest(candidates.reverse()).get(p.key),chosen)
  }
}
const sune=physics.fromScramble("R U R' U R U2 R'")
const tperm=physics.fromScramble("R U R' U' R' F R2 U' R' U' R U R' F'")
const anti=physics.fromScramble("R U2 R' U' R U' R'")
assert.notEqual(signature(anti,'D','OLL'),signature(sune,'D','OLL'))
assert.equal(signature(physics.applyMove(solved,'U'),'D','PLL'),null)
assert.equal(signature(solved,'D','OLL'),null)
assert.equal(signature(tperm,'D','OLL'),null)
assert.equal(signature(sune,'D','PLL'),null)
assert.equal(signature(sune,'D','F2L'),null)
assert.equal(signature(tperm,'U','PLL'),null)
assert.equal(signature(physics.applyMove(tperm,'F'),'D','OLL'),null)
assert.equal(lastLayer({initial:tperm,result:{events:[{}],phases:{chapters:[{name:'ZBLL'}]}}}),null)
function rotated(state,g){
  return Array.from(g.indices,i=>g.toLocal[faces.indexOf(state[i])]).join('')
}
function invariant(state,name,expected){
  assert(expected)
  for(const g of FRAMES){
    let s=rotated(state,g)
    for(let turn=0;turn<4;turn++){
      assert.equal(signature(s,g.toLocal[3],name),expected)
      s=physics.applyMove(s,g.toLocal[0])
    }
  }
}
invariant(sune,'OLL',signature(sune,'D','OLL'))
invariant(tperm,'PLL',signature(tperm,'D','PLL'))
// 改变顶层排列不会改变 OLL。测试公式与阶段时间不参与签名。
const sameOLL="R U R' U R U2 R'".split(' ').reduce((s,m)=>physics.applyMove(s,m),tperm)
assert.equal(signature(sameOLL,'D','OLL'),signature(sune,'D','OLL'))
const [reference,edge]=process.argv.slice(2)
if(reference){
  // 只读已有独立几何实现的阶段起点和局面结果，不读取其剪辑。
  const segments=JSON.parse(readFileSync(reference))
  let checked=0
  for(const row of catalog){
    const sample=segments.find(r=>r.id===row.id)
    assert(sample)
    if(!row.OLL)continue
    for(const family of stages){
      const part=sample.stages.find(s=>s.kind===family)
      if(!part){assert(row[family].skip);continue}
      assert.equal(row[family].key,part.case)
      const end=family==='PLL'||row.PLL.skip?sample.moves.split(' ').length:part.last
      const moves=sample.moves.split(' ').slice(part.first,end)
      const alg=row[family].alg
      assert.deepEqual(training(moves,sample.bottom),alg)
      const converted=physical(alg,[alg.pre,...alg.formula.split(' '),alg.post].filter(Boolean))
      const apply=ms=>ms.reduce((s,m)=>physics.applyMove(s,m),solved)
      assert.equal(apply(converted),apply(moves))
      for(const f of FRAMES){
        const remap=m=>f.toLocal[faces.indexOf(m[0])]+m.slice(1)
        const other=training(moves.map(remap),remap(sample.bottom))
        assert.equal(other.formula,alg.formula)
        assert.equal(other.pre,alg.pre)
        assert.equal(other.post,alg.post)
      }
      invariant(part.before,family,part.case)
      checked++
    }
  }
  assert.equal(checked,129)
  console.log('与独立实现一致',checked,'个非空阶段，持方和顶层旋转组合',checked*96)
}
if(edge){
  globalThis.GE_PHASES=JSON.parse(readFileSync('src/data/phases.json','utf8'))
  let count=0,o=0,p=0,both=0
  for(const r of JSON.parse(readFileSync(resolve(edge,'edge22.json')))){
    if(!r.events?.length)continue
    const phases=await analyze(r.initial,r.events,r.duration_ms,r.bottom)
    const layers=lastLayer({...r,result:{events:r.events,phases}})
    const hits=stages.map(k=>best.get(layers[k].key))
    for(const k of stages)assert.equal(layers[k].at,r.events[phases.chapters.find(ch=>ch.name===k).start-1].sec)
    if(r.num===5)assert.deepEqual(hits.map(h=>h.id),['097','074'])
    if(hits[0])o++
    if(hits[1])p++
    if(hits.every(Boolean))both++
    count++
  }
  console.log('已有手序',count,'OLL 命中',o,'PLL 命中',p,'同时命中',both)
  assert.deepEqual([count,o,p,both],[19,8,19,8])
}
console.log('last-layer lookup, rank and skip checks passed')
