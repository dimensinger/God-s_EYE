import {FRAMES,onFace,opposite} from '../src/adapters/puzzles/333/review/view-math.js'

// 只合并连续同面动作，保留原本的手法和次序。双转按一步计。
function combine(moves){
  const out=[]
  const suffix=['','','2',"'"]
  const power=m=>m.endsWith("'")?3:m.endsWith('2')?2:1
  for(const m of moves){
    if(!/^[URFDLB](?:2|')?$/.test(m))throw Error('无效的实例动作 '+m)
    let count=power(m)
    if(out.at(-1)?.[0]===m[0])count=(count+power(out.pop()))%4
    if(count)out.push(m[0]+suffix[count])
  }
  return out
}

// 与独立公式训练一致。预转、收尾不参加评分，但必须随同主体换向。
export function training(moves,bottom){
  const core=combine(moves),topFace=opposite(bottom)
  const first=core[0]?.[0]===topFace?core.shift():''
  const last=core.at(-1)?.[0]===topFace?core.pop():''
  if(!core.length)throw Error('缺少末层主体公式')
  const choices=FRAMES.map(frame=>{
    const word=core.map(move=>onFace(move,frame))
    const ru=word.filter(m=>'RU'.includes(m[0])).length
    const ruf=ru+word.filter(m=>m[0]==='F').length
    const order=word.map(m=>'RUFLDB'.indexOf(m[0])).join('')
    return {frame,ru,ruf,order,formula:word.join(' ')}
  })
  choices.sort((a,b)=>b.ruf-a.ruf||b.ru-a.ru||(a.order<b.order?-1:a.order>b.order?1:0))
  const {frame,formula}=choices[0]
  return {top:frame.top,front:frame.front,pre:first&&onFace(first,frame),formula,post:last&&onFace(last,frame)}
}
