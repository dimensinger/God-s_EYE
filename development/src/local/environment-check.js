import puzzle from '../adapters/puzzles/333/index.js'
import {SOLVED} from '../adapters/puzzles/333/smart/smart-state.js'
import {validProfile} from '../adapters/puzzles/333/vision/environment.js'

// 目标只在演示和事后验收中使用。复盘线程只接收复原态、实拍录像和候选色板。
export const sequence=Object.freeze(Array.from({length:6},()=>['R','U',"R'","U'"]).flat())
export const initial=SOLVED
export function verifySequence(result,baseline=false){
  const events=Array.isArray(result?.events)?result.events:[]
  const moves=events.map(e=>e?.move)
  const fail=reason=>({ok:false,reason,moves})
  if(!result?.ok)return fail(result?.reason||'没能从录像中读出完整手序')
  if(!baseline&&![1,2].includes(result.info?.environmentVersion))return fail('尚未加载本次采集的六色样本')
  const [first,last]=result.info?.environmentEnds||[]
  if(!first||!last)return fail('未看清'+(!first&&!last?'首尾':!first?'开始':'结束')+'的复原态。请让镜头看到至少两面，并停稳一秒')
  if(!moves.length)return fail('没有读到转动。请完整跟拧六组，保持魔方在取景框中')
  const diff=sequence.findIndex((m,i)=>moves[i]!==m)
  if(diff>=0)return fail('第 '+(diff+1)+' 步应为 '+sequence[diff]+(moves[diff]?'，识别为 '+moves[diff]:'，识别到这里就中断了'))
  if(moves.length>sequence.length)return fail('第 24 步后又读到了 '+(moves.length-24)+' 步，请在复原后停住')
  if(events.some(e=>e.inferred))return fail('手序含推测补出的动作。请放慢转动，让镜头看到每一步')
  const final=moves.reduce((state,m)=>puzzle.apply(state,m),SOLVED)
  if(!puzzle.isSolved(final))return fail('按识别动作回放后未能复原')
  return {ok:true,moves,reason:'24 步全对，首尾通过，回放复原 54/54'}
}
export function moveDifference(events){
  if(!events?.length)return null
  let d=Array.from({length:sequence.length+1},(_,i)=>i)
  for(const {move} of events){
    const next=[d[0]+1]
    for(let j=1;j<d.length;j++)next[j]=Math.min(next[j-1]+1,d[j]+1,d[j-1]+Number(sequence[j-1]!==move))
    d=next
  }
  return d.at(-1)
}
export function cameraKey(camera){
  const track=camera.stream?.getVideoTracks()[0]
  if(!track||!camera.connected)return null
  const device=camera.environmentId
  if(!device)return null
  return JSON.stringify([device,camera.video.videoWidth,camera.video.videoHeight])
}
export function activeProfile(cfg,camera){
  const entry=cfg.environmentCalibration
  return entry?.key&&entry.key===cameraKey(camera)&&entry.model===cfg.model&&validProfile(entry.profile)?entry.profile:null
}
