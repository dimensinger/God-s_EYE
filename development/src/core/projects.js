import {zh} from './stored-text.js'
import registered from '../generated/puzzles.js'
import manifest from '../generated/manifest.js'

export const classicId='333'
export const puzzleId=item=>item?.puzzleId??classicId
export const classic=item=>puzzleId(item)===classicId
export const puzzles=registered.map(({meta,impl})=>{
  for(const key of ['generate','parse','apply','render','isSolved'])
    if(typeof impl?.[key]!=='function')throw Error(zh('puzzle.incomplete',{id:meta.id,method:key}))
  return Object.freeze({...meta,impl})
})
const byId=new Map(puzzles.map(p=>[p.id,p]))
export const installed=item=>byId.has(puzzleId(item))
export function puzzleOf(item){
  const id=puzzleId(item)
  const p=byId.get(id)
  if(!p)throw Error(zh('puzzle.notInstalled',{id:String(id).slice(0,48)}))
  return p
}
export function compatible(item){
  if(!puzzleOf(item).modes.includes(item.mode))throw Error(zh('puzzle.modeMismatch'))
}
export const samePractice=(a,b)=>a.mode===b.mode&&puzzleId(a)===puzzleId(b)
export const decoderFor=item=>manifest.decoders.find(d=>d.puzzle===puzzleId(item))
export const hasClassic=()=>globalThis.GE_BUILD?.classic===true
export const visual=item=>(item.mode!=='smart'||item.imported)&&(classic(item)?hasClassic():!!decoderFor(item))

// 适配器仅负责打乱和状态，不能覆盖成绩的 ID、训练模式或分组。
export function targetOf(item,text){
  const {impl}=puzzleOf(item)
  const generated=text===undefined?impl.generate():null
  const result=impl.parse(generated?generated.scramble:text)
  if(typeof result?.initial!=='string'||!result.initial||result.initial.length>65536||
    typeof result.scramble!=='string'||!result.scramble.trim()||result.scramble.length>4096||
    generated&&result.initial!==generated.initial||impl.isSolved(result.initial))
    throw Error(zh('puzzle.badScramble'))
  return {initial:result.initial,scramble:result.scramble,puzzleId:puzzleId(item)}
}
