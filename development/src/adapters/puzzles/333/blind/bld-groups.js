import {say} from '../../../../core/i18n.js'
import {zh} from '../../../../core/stored-text.js'
import {cellPiece,pieces,sticker,inverse,walk,identity,home,labelAt,faceOf,kindOf,validScheme} from './bld-cube.js'

const good=(state,p)=>p.every(i=>state[i]===i)
const labels={edge:zh('blind.kind.edge'),corner:zh('blind.kind.corner'),flip:zh('blind.kind.flip'),twist:zh('blind.kind.twist'),parity:zh('blind.kind.parity'),other:zh('blind.kind.other')}
const ref=p=>p.find(i=>faceOf(i)==='U'||faceOf(i)==='D')??p.find(i=>faceOf(i)==='F'||faceOf(i)==='B')??p[0]
export const solvedCount=s=>pieces.filter(p=>good(s,p)).length
const tag=(cfg,i)=>({index:i,slot:sticker(i),letter:labelAt(cfg,i)})
// 从片段两端求 48 个有方向的贴纸的净置换，不能只比较块的颜色集合。
function segment(a,b,invB,cfg){
  const moved=[],fixed=[]
  let gain=0,lost=0
  for(let k=0;k<pieces.length;k++){
    const p=pieces[k]
    if(a[p[0]]===b[p[0]])continue
    if(cellPiece[invB[a[p[0]]]]===k)fixed.push(k)
    else moved.push(k)
    if(moved.length>4||moved.length&&fixed.length)return null
    if(good(b,p))gain++
    if(good(a,p))lost++
  }
  const dst=i=>invB[a[i]]
  let kind,targets=[],viaBuffer=false,from=null
  if(moved.length===3){
    const n=pieces[moved[0]].length
    if(moved.some(k=>pieces[k].length!==n))return null
    kind=n===2?'edge':'corner'
    const start=cfg[kind+'Buffer']
    viaBuffer=moved.includes(cellPiece[start])
    const anchor=viaBuffer?start:ref(pieces[moved[0]])
    const t1=dst(anchor),t2=dst(t1)
    if(dst(t2)!==anchor||cellPiece[t2]===cellPiece[anchor])return null
    from=tag(cfg,anchor)
    targets=[t1,t2].map(i=>tag(cfg,i))
  }else if(fixed.length>=2){
    if(fixed.every(k=>pieces[k].length===2))kind='flip'
    else if(fixed.every(k=>pieces[k].length===3))kind='twist'
    else return null
    targets=fixed.map(k=>{
      const p=pieces[k],buf=cfg[kindOf(p[0])+'Buffer']
      const r=p.includes(buf)?buf:ref(p)
      return {...tag(cfg,r),to:tag(cfg,dst(r))}
    })
  }else if(moved.length===4){
    const edges=moved.filter(k=>pieces[k].length===2)
    if(edges.length!==2||moved.some(k=>!pieces[k].every(i=>dst(dst(i))===i)))return null
    kind='parity'
    for(const name of ['edge','corner']){
      const pair=moved.filter(k=>kindOf(pieces[k][0])===name)
      const buf=cfg[name+'Buffer'],a=pair.includes(cellPiece[buf])?buf:ref(pieces[pair[0]])
      targets.push({...tag(cfg,a),to:tag(cfg,dst(a))})
    }
  }else return null
  const touched=moved.concat(fixed)
  const restored=touched.filter(k=>good(b,pieces[k])&&!good(a,pieces[k]))
  return {kind,targets,from,viaBuffer,touched,restored,gain,lost}
}
export function groupTitle(ch){
  if(!ch||ch.kind==='other')return say('blind.kind.other')
  if(ch.kind==='parity')return say('blind.parity',{pairs:ch.targets.map(t=>t.letter+'↔'+t.to.letter).join(' / ')})
  const prefix=ch.from&&!ch.viaBuffer?ch.from.letter+' → ':''
  return say('blind.kind.'+ch.kind)+' · '+prefix+ch.targets.map(t=>t.letter).join(' ')
}
export function groupDetail(ch){
  if(ch.kind==='other')return say('blind.noAlg')
  if(ch.from){
    const path=[ch.from.slot,...ch.targets.map(x=>x.slot),ch.from.slot].join(' → ')
    return ch.viaBuffer?path:say('blind.offBuffer',{path})
  }
  return ch.targets.map(x=>x.slot+(ch.kind==='parity'?' ↔ ':' → ')+x.to.slot).join('  /  ')
}
// 不假设手法表或记忆顺序。按净置换找边界，优先解释真正归位的目标，未识别区间不发明字母。
function boundaries(frames,events,cfg,limit){
  const dp=[{score:0,prev:-1,ch:null}]
  for(let end=1;end<=limit;end++){
    const b=frames[end],invB=inverse(b)
    let best={score:dp[end-1].score-.82,prev:end-1,ch:null}
    for(let start=end-2;start>=Math.max(0,end-64);start--){
      // 同一转动中相邻两步不可直接当成一组。
      if(end-start<3)continue
      const ch=segment(frames[start],b,invB,cfg)
      if(!ch)continue
      const pause=end<limit?Math.max(0,(events[end].ms-events[end-1].ms)-180):0
      const value=ch.gain*4-ch.lost*2+(ch.viaBuffer?1.5:0)+(ch.from&&!ch.viaBuffer?-.8:0)
        +Math.min(1,pause/600)-.045*(end-start)-.5-.12*Math.max(0,end-start-22)
      const score=dp[start].score+value
      if(score>best.score)best={score,prev:start,ch}
    }
    dp.push(best)
  }
  let groups=[]
  for(let end=limit;end>0;){
    const {prev,ch}=dp[end]
    if(ch)groups.push({...ch,start:prev,end})
    else if(groups.at(-1)?.kind==='other')groups.at(-1).start=prev
    else groups.push({kind:'other',start:prev,end,touched:[],targets:[],restored:[],gain:0,lost:0})
    end=prev
  }
  return groups.reverse()
}
// 前向路径先由画面质量限制可解释区间，遇到长期丢失或连续低支持不跨越空白恢复。
export function trustedPrefix(support,times,start=0){
  if(!support||!times?.length)return {last:-1,issue:zh('blind.noProof')}
  let last=-1,lost=null,weak=null
  for(let i=start;i<times.length;i++){
    const mass=support[2*i],loss=support[2*i+1]
    if(i>start&&times[i]-times[i-1]>.48)return {last,issue:zh('blind.gap')}
    if(mass<3.2)lost??=i
    else lost=null
    if(lost!=null&&times[i]-times[lost]>.54)return {last,issue:zh('blind.hidden')}
    if(mass>=3.2&&loss>mass*.38)weak??=i
    else if(mass>=3.2&&loss<mass*.32)weak=null
    if(weak!=null&&times[i]-times[weak]>.38)return {last,issue:zh('blind.mismatch')}
    if(mass>=3.2&&loss<=mass*.38)last=i
  }
  return {last}
}
export function analyzeBlind(initial,events,scheme,{complete=false,last=Infinity,manual=false}={}){
  const cfg=validScheme(scheme)
  const path=walk(initial,events,cfg,manual)
  if(complete&&path.final!==home)throw Error(zh('blind.unchecked'))
  const steps=path.steps
  const front=complete?steps.length:steps.filter(e=>(e.frame??0)<=last).length
  let groups=boundaries(path.frames,steps,cfg,front)
  // DNF 必须在一个真的有块归位的完整手法处停止。不把后面的零散动作算成另一组。
  if(!complete){
    let end=groups.findLastIndex(g=>g.kind!=='other'&&g.gain>0&&g.gain>=g.lost)
    groups=groups.slice(0,end+1)
  }
  const n=complete?steps.length:groups.at(-1)?.end||0
  const retained=steps.slice(0,n)
  const chapters=groups.map(ch=>{
    const first=steps[ch.start],finish=steps[ch.end-1]
    const begin=ch.start?steps[ch.start-1].ms:steps[0].ms
    return {...ch,name:labels[ch.kind],ms:Math.max(0,finish.ms-begin),steps:ch.end-ch.start,
      firstMs:first.ms,endMs:finish.ms,solved:solvedCount(path.frames[ch.end]),
      moves:steps.slice(ch.start,ch.end).map(e=>e.display).join(' ')}
  })
  const lastState=path.frames[n]
  return {ok:complete,events:retained,final:complete?home:null,
    blind:{version:1,complete,chapters,total:chapters.filter(ch=>ch.kind!=='other').length,
      completedPieces:solvedCount(lastState),initialPieces:solvedCount(path.frames[0]),
      cut:n,unconfirmed:steps.length-n,lastMs:retained.at(-1)?.ms??null,
      firstMs:retained[0]?.ms??null,slices:retained.filter(e=>'MES'.includes(e.display[0])).length}}
}

