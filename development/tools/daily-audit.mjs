// 对独立导出的两轮日常练习结果做事后核对。这个文件不参与浏览器构建。
import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {home,identity,turn} from '../src/adapters/puzzles/333/blind/bld-cube.js'
import {canonical} from '../src/adapters/puzzles/333/review/phases.js'

const digest=a=>createHash('sha256').update(JSON.stringify(a)).digest('hex')
const words=events=>events.map(e=>e.move)
const strict=events=>words(events).join(' ')
const normal=events=>canonical(words(events)).join(' ')
const sameFrames=(a,b)=>a.length===b.length&&a.every((e,i)=>e.frame===b[i].frame&&e.move===b[i].move&&!!e.inferred===!!b[i].inferred)

export function replayDaily(initial,events,n){
  if(!/^[URFDLB]{54}$/.test(initial)||[...'URFDLB'].some((f,i)=>initial[4+i*9]!==f||initial.split(f).length!==10))
    throw Error('无效的初态')
  if(!Array.isArray(events)||!Number.isSafeInteger(n)||n<1)throw Error('缺少动作或总帧数')
  let prev=-1,perm=identity
  for(const e of events){
    if(!Number.isSafeInteger(e.frame)||e.frame<0||e.frame>=n||e.frame<prev||!/^[URFDLB]['2]?$/.test(e.move))throw Error('动作或帧号无效')
    prev=e.frame
    perm=turn(perm,e.move)
  }
  const end=Array.from(perm,i=>initial[i]).join('')
  return {end,score:[...end].filter((x,i)=>x===home[i]).length,solved:end===home&&events.length>0}
}
export function moveDistance(a,b){
  const row=Array.from({length:b.length+1},(_,j)=>j)
  for(let i=0;i<a.length;i++){
    let before=row[0]
    row[0]=i+1
    for(let j=0;j<b.length;j++){
      const old=row[j+1]
      row[j+1]=Math.min(before+(a[i]!==b[j]),row[j]+1,old+1)
      before=old
    }
  }
  return row[b.length]
}
// 按同一批匿名输入独立回放。开局即复原的视频另外计数，空动作永远不算成功。
export function sealDaily(rows){
  const ids=new Set()
  const clean=rows.map(r=>{
    if(typeof r.id!=='string'||!r.id||ids.has(r.id))throw Error('重复或缺失录像标识')
    ids.add(r.id)
    const result=replayDaily(r.initial,r.events,r.n)
    if(r.ok!==result.solved)throw Error('成功标记和逐步回放不符')
    const events=r.events.map(e=>Object.freeze({frame:e.frame,move:e.move,inferred:!!e.inferred}))
    return Object.freeze({id:r.id,initial:r.initial,n:r.n,ok:r.ok,events:Object.freeze(events)})
  }).sort((a,b)=>a.id<b.id?-1:a.id>b.id?1:0)
  return Object.freeze({rows:Object.freeze(clean),sha256:digest(clean)})
}
export function compareDaily(a,b,ref=new Map()){
  const table={}
  if(!a.rows.length||a.rows.length!==b.rows.length)throw Error('两轮录像数不一致或为空')
  for(let i=0;i<a.rows.length;i++){
    const x=a.rows[i],y=b.rows[i]
    if(x.id!==y.id||x.initial!==y.initial||x.n!==y.n)throw Error('这两轮输入不同')
    const k=x.initial===home?'fromSolved':'fromScramble'
    const q=table[k]??={videos:0,frames:0,before:0,after:0,lost:0,saved:0,retained:0,sameMoves:0,sameFrames:0,
      reference:0,strictBefore:0,strictAfter:0,equivalentBefore:0,equivalentAfter:0,editBefore:0,editAfter:0,referenceMoves:0}
    q.videos++;q.frames+=x.n
    if(x.ok)q.before++
    if(y.ok)q.after++
    if(x.ok&&!y.ok)q.lost++
    if(!x.ok&&y.ok)q.saved++
    if(x.ok&&y.ok){
      q.retained++;q.sameMoves+=strict(x.events)===strict(y.events);q.sameFrames+=sameFrames(x.events,y.events)
    }
    if(ref.has(x.id)){
      const events=ref.get(x.id)
      if(!replayDaily(x.initial,events,Number.MAX_SAFE_INTEGER).solved)throw Error('参考手序本身没有复原')
      q.reference++;q.referenceMoves+=events.length
      q.strictBefore+=strict(x.events)===strict(events);q.strictAfter+=strict(y.events)===strict(events)
      q.equivalentBefore+=normal(x.events)===normal(events);q.equivalentAfter+=normal(y.events)===normal(events)
      q.editBefore+=moveDistance(words(x.events),words(events));q.editAfter+=moveDistance(words(y.events),words(events))
    }
  }
  return table
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
  const read=p=>JSON.parse(readFileSync(p,'utf8'))
  const [before,after,reference]=process.argv.slice(2)
  if(!before||!after)throw Error('node tools/daily-audit.mjs before.json after.json [reference.json]')
  const a=sealDaily(read(before)),b=sealDaily(read(after))
  console.log('核验摘要',a.sha256,b.sha256)
  const ref=reference?new Map(Object.entries(read(reference))):new Map()
  console.log(JSON.stringify(compareDaily(a,b,ref),null,2))
}
