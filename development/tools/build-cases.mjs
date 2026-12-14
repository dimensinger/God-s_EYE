// 只把完整原片及校验清单放在 HTML 旁边。网页内的索引不含绝对路径或个人录像。
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,mkdirSync,existsSync,copyFileSync,constants} from 'node:fs'
import {resolve} from 'node:path'
import {createHash} from 'node:crypto'
import {analyze,solved} from '../src/adapters/puzzles/333/review/phases.js'
import {lastLayer,stages,fastest} from '../src/adapters/puzzles/333/review/last-layer.js'
import {training} from './ruf.mjs'
import {basis,reframe} from '../src/adapters/puzzles/333/blind/bld-cube.js'
import physics from '../src/vendor/min2phase.js'

const [source,output]=process.argv.slice(2)
assert(source&&output,'node tools/build-cases.mjs <原始 GodsEye100 目录> <网页旁的 GodsEye100 目录>')
const records=JSON.parse(readFileSync(resolve(source,'GodsEye-100-JSON-Fusion1/02_corrected/records.json')))
const lines=readFileSync(resolve(source,'manifest.csv'),'utf8').trim().split(/\r?\n/).slice(1)
assert.equal(lines.length,100)
assert.equal(Object.keys(records).length,100)
globalThis.GE_PHASES=JSON.parse(readFileSync('src/data/phases.json','utf8'))
const hash=p=>createHash('sha256').update(readFileSync(p)).digest('hex')
const database=[],files=[]
for(let i=0;i<100;i++){
  const id=String(i+1).padStart(3,'0'),rec=records[id]
  // 这份清单只有最后的 note 允许含逗号，修正过的打乱与手序都从 records.json 取。
  const [n,path,,,sec,length,,,,,,,sha]=lines[i].split(',')
  assert.equal(n,id)
  assert.equal(rec.file,'clips/'+id+'.mp4')
  assert.equal(path,rec.file)
  assert.equal(sha,rec.sha)
  assert.equal(rec.solved,54)
  assert.equal(rec.final,solved)
  assert.equal(physics.fromScramble(rec.scramble),rec.initial,id)
  const events=rec.events.map(([frame,t,move],j)=>{
    assert(t>=0&&t<Number(length)&&t===frame/25&&(!j||t>=rec.events[j-1][1]),id)
    return {move,sec:t,ms:Math.round(t*1000)}
  })
  const phases=await analyze(rec.initial,events,Number(length)*1000)
  const layers=lastLayer({initial:rec.initial,duration_ms:Number(length)*1000,result:{events,phases}})
  if(layers){
    for(const ch of phases.chapters.filter(c=>stages.includes(c.name)&&c.steps)){
      assert(layers[ch.name].key&&layers[ch.name].ms>0&&ch.ms===layers[ch.name].ms,id+' '+ch.name)
      // 最后一个实际末层阶段附上 AUF，仍按原分段耗时排名。
      const end=ch.name==='PLL'||layers.PLL.skip?events.length:ch.end
      const moves=events.slice(ch.start,end).map(e=>e.move)
      const alg=training(moves,phases.bottom)
      const {colors}=basis(alg)
      const translated=[alg.pre,...alg.formula.split(' '),alg.post].filter(Boolean).map(m=>reframe(m,colors))
      const start=events.slice(0,ch.start).reduce((s,e)=>physics.applyMove(s,e.move),rec.initial)
      const apply=word=>word.reduce((s,m)=>physics.applyMove(s,m),start)
      assert.equal(apply(translated),apply(moves),id+' '+ch.name+' 公式换向后状态不一致')
      layers[ch.name].alg=alg
    }
  }else assert(phases.chapters.some(c=>c.name==='ZBLL'),id)
  const solve=Math.round(Number(sec)*1000)
  assert(solve>0&&solve<Number(length)*1000)
  database.push({id,solve,...layers})
  files.push({name:id+'.mp4',src:resolve(source,path),sha})
}
mkdirSync(output,{recursive:true})
for(const {name,src,sha} of files){
  assert.equal(hash(src),sha,name)
  const dst=resolve(output,name)
  if(!existsSync(dst))copyFileSync(src,dst,constants.COPYFILE_EXCL)
  assert.equal(hash(dst),sha,name)
}
const checksums=resolve(output,'SHA256SUMS.txt'),text=files.map(f=>f.sha+'  '+f.name+'\n').join('')
if(!existsSync(checksums)||readFileSync(checksums,'utf8')!==text)writeFileSync(checksums,text)
mkdirSync('assets/private',{recursive:true})
writeFileSync('assets/private/cases.json',JSON.stringify(database))
const index=fastest(database)
console.log('已校验完整原片',files.length,'独立 ZBLL',database.filter(o=>!o.OLL).length)
for(const stage of stages)console.log(stage,database.filter(o=>o[stage]?.key).length,'种类',Array.from(index.keys()).filter(k=>k.startsWith(stage+'/')).length)
