import {zh} from '../../../core/stored-text.js'
import physics from '../../../vendor/min2phase.js'
import {cube} from '../../../station/art.js'
import {SOLVED} from './smart/smart-state.js'

export function parseScramble(value) {
  const text=value.trim().replace(/[’′]/g,"'").replace(/\s+/g,' ');
  if(!/^[URFDLB](?:2|')?(?: [URFDLB](?:2|')?)*$/.test(text)||text.length>1500)
    throw Error(zh('cube.format333'));
  const initial=physics.fromScramble(text);
  if(initial===SOLVED) throw Error(zh('cube.alreadySolved'));
  return {scramble:text,initial};
}
// 保留已有三阶的随机状态打乱、坐标约定、GAN 与视觉引擎的初态格式。
export default {
  parse:parseScramble,
  generate:()=>parseScramble(physics.solve(physics.randomCube())),
  render:(state,flat=false)=>cube(state,flat),
  apply(state,move){
    if(!/^[URFDLB](2|')?$/.test(move))throw Error(zh('cube.turn333'))
    return physics.applyMove(state,move)
  },
  isSolved:state=>state===SOLVED
}
