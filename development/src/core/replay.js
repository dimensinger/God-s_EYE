import {zh} from './stored-text.js'
import {puzzleOf,classic} from './projects.js'

// 手录与自动复盘共用项目状态机。来自 Worker/备份的 ok、final、统计值没有判定权。
export function verifyReplay(record,items,{origin,seconds=null,driver=null}={}){
  if(classic(record))throw Error(zh('replay.use333'))
  if(origin!=='manual'&&origin!=='video')throw Error(zh('replay.origin'))
  if(!Array.isArray(items)||items.length<1||items.length>4096)throw Error(zh('replay.length'))
  const timed=origin==='video'
  if(timed&&(!Number.isFinite(seconds)||seconds<=0||seconds>600||
    typeof driver!=='string'||!/^[a-z0-9][a-z0-9_-]{0,47}$/.test(driver)))throw Error(zh('replay.video'))
  const {impl}=puzzleOf(record)
  let state=record.initial,last=-1
  const events=items.map((e,i)=>{
    const move=e?.move
    if(typeof move!=='string'||!move||move.length>32||/\s/.test(move))throw Error(zh('replay.badMove',{n:(i+1)}))
    state=impl.apply(state,move)
    if(typeof state!=='string'||state.length>65536)throw Error(zh('replay.badState'))
    if(!timed)return {move}
    const sec=e.sec
    if(!Number.isFinite(sec)||sec<0||sec<last||sec>seconds+.001)throw Error(zh('replay.badTime',{n:(i+1)}))
    last=sec
    return {move,sec}
  })
  if(!impl.isSolved(state))throw Error(zh('replay.unsolved',{n:events.length}))
  return {kind:'project',ok:true,origin,events,final:state,...(timed?{driver,seconds}:{})}
}
export function fromText(record,text){
  const moves=text.trim().replace(/[’′]/g,"'").split(/\s+/).filter(Boolean)
  return verifyReplay(record,moves.map(move=>({move})),{origin:'manual'})
}
