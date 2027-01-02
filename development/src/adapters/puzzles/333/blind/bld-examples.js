// 示例只在复盘窗口中生成，绝不写入成绩库，也不会提供给图像工作线程。
import {zh} from '../../../../core/stored-text.js'
import {parseMoves,invert,identity,turn,basis,toPhysical,home} from './bld-cube.js'
import {analyzeBlind} from './bld-groups.js'
import physics from '../../../../vendor/min2phase.js'
export const examples=[
  "M' U2 M U2",
  "R' D' R U R' D R U'",
  "M' U M' U M' U2 M U M U M U2",
  "R' D' R D R' D' R D U R' D' R D R' D' R D R' D' R D R' D' R D U'",
  "R U R' U' R' F R2 U' R' U' R U R' F'"
]
export function example(scheme,dnf=false){
  const lines=examples
  const raw=parseMoves(lines.join(' ')).reverse().map(invert).reduce(turn,identity)
  const initial=toPhysical(raw,basis(scheme))
  const scramble=parseMoves(physics.solve(initial)).reverse().map(invert).join(' ')
  if(physics.fromScramble(scramble)!==initial||initial===home)throw Error(zh('blind.badExample'))
  let ms=4830
  const moves=lines.flatMap(word=>{
    ms+=325
    return parseMoves(word).map(move=>({move,ms:ms+=160}))
  })
  const sequence=dnf?moves.slice(0,16):moves
  const duration_ms=sequence.at(-1).ms+240
  const result=analyzeBlind(initial,sequence,scheme,{complete:!dnf,manual:true})
  return {demo:true,mode:'blind',scheme,duration_ms,scramble,initial,analysis:dnf?'partial':'ready',dnf,
    sync:{start:0},result,tps:dnf?null:sequence.length*1000/duration_ms}
}
