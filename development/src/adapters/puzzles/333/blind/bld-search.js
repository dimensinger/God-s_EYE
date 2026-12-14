// 明确未复原时只解码前向候选。其余可用终态校验，不调用普通模式的补尾。
import {moves} from './bld-cube.js'
export function searchBlind({w,a,start,cam,local,n,hz,events,stat,checks,fit,deep,progress,complete,sample}){
  const attempts=[]
  let best=null
  for(const p of deep?[0,1,2]:[0,1]){
    progress(complete?'盲拧 · 校验整段手序':'盲拧 · 正向追踪',p+1,deep?3:2)
    const before=performance.now()
    fit(p===1?9:24)
    a.f32(stat,8).fill(0)
    a.f32(checks,n*2).fill(0)
    const code=w.blind_search(start,cam,local,n,hz,complete?1:0,p,events,stat,checks)
    if(code<0)throw Error('盲拧搜索参数无效')
    const q=a.i32(events,2*n+3),s=a.f32(stat,8)
    const count=q[0]
    attempts.push({name:'BLD '+(p+1),ms:performance.now()-before,kind:code,count,fit:s[0]})
    if(!code||count<1||count>n||s[0]<.55)continue
    const sequence=[]
    for(let j=0;j<count;j++){
      const frame=q[2*j+1],move=moves[q[2*j+2]]
      if(!move||move==='.'||frame<0||frame>=n||frame<=(sequence.at(-1)?.frame??-1))throw Error('盲拧手序时间轴无效')
      sequence.push({move,frame})
    }
    const method=complete?(code===1?'整段前向校验':'整段双向相遇'):'正向追踪'
    const track={quality:s[0],start:s[1],stride:s[2],gap:s[3],good:s[5],samples:s[6],width:s[7]}
    const rank=s[0]-.055*count/Math.max(1,s[5])
    if(!best||rank>best.rank)
      best={ok:complete,events:sequence,rank,method,mirror:!!s[4],track,proof:a.f32(checks,n*2).slice(),
        ...sample?.(sequence,!!s[4])}
    if(complete&&s[0]>.75||!complete&&s[0]>.92)break
  }
  if(best)return {...best,attempts}
  return {ok:false,attempts,reason:complete?'画面疑似复原，但未找到可从打乱复原的完整手序。':'画面不足以稳定追踪归位组。'}
}
