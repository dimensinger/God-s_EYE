// 由数据推出的名称。数据本身不含界面文字，切换语言后重新取一次即可。
import {say,sayStored} from '../core/i18n.js'
import {zh} from '../core/stored-text.js'
import {practiceModes} from '../storage/practice-groups.js'
import {planOf} from '../adapters/puzzles/333/blind/bld-cube.js'
import {positions} from '../adapters/puzzles/333/review/view-math.js'

export const colorName=face=>say('color.'+face)
// 句子中间的颜色。英文与句首的大小写不同。
export const colorIn=face=>say('colorIn.'+face)
export const codeTitle=({top,front})=>say('orientation.title',{top:colorName(top),front:colorIn(front)})
export const planName=scheme=>{
  const plan=planOf(scheme)
  return plan==='chichu'?say('blind.planChichu'):plan==='custom'?say('blind.planCustom'):'Speffz'
}
export const modeName=mode=>say(practiceModes[mode])
export const positionOptions=()=>Object.keys(positions).map(key=>[key,say('position.'+key)])
export const modelName=name=>say(name==='A'?'model.tunedA':'model.'+name)
// 分段名存的是 XC、收尾等固定写法。
export const stepName=name=>/^X+C$/.test(name)?say('phase.'+name):sayStored(name)

// 默认分组存的是中文原名，删掉默认组后补建的会带序号。用户改过的名字不会命中，原样显示。
export function groupName({name,mode}){
  const base=zh('session.default.'+mode)
  if(name===base)return say('session.default.'+mode)
  const number=name.startsWith(base)&&/^ \(\d+\)$/.exec(name.slice(base.length))
  return number?say('session.default.'+mode)+number[0]:name
}
