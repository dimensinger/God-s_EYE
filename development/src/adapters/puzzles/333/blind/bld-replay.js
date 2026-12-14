import {scene} from './bld-scene.js'
import {groupTitle,groupDetail} from './bld-groups.js'
import {walk,basis,codeTitle,sticker,cellPiece,pieces,labelAt,planName} from './bld-cube.js'
import {timedPose} from '../review/model-state.js'
import {el,btn,icon} from '../../../../local/ui.js'
const sec=x=>Number.isFinite(x)?(x/1000).toFixed(2):'—'

export {timedPose as blindTimeline}
export function replayPath(row,relative){
  const {scheme,initial,result}=row
  const path=walk(initial,result.events,scheme)
  if(result.ok&&result.final!==path.final)throw Error('盲拧复盘手序与终态不符')
  if(relative){
    const layout=basis(scheme)
    const states=relative.states.map(st=>Uint8Array.from(st,id=>layout.inv[id]))
    return {events:relative.events,setup:relative.setup.length,states,nets:relative.nets,frames:path.frames,
      data:{...result.blind,chapters:relative.chapters},scheme}
  }
  const colors=basis(scheme).colors
  const nets=path.states.map(state=>Array.from(state,i=>colors[Math.floor(i/9)]).join(''))
  const events=path.steps.map(e=>({...e,canonical:e.move,move:e.display}))
  return {events,states:path.states,nets,frames:path.frames,data:result.blind,scheme}
}
export function blindModel(box,screen,path,times,media,changed){
  const {events,states,data,scheme}=path
  const sample=timedPose(events,times)
  // touched 指归位槽位。按每组开始时实际占据该槽位的块追踪，跨中层和换向后也不跳块。
  const highlights=new Map(data.chapters.map(ch=>[ch,ch.touched.map(slot=>
    cellPiece[path.frames[ch.sourceStart??ch.start][pieces[slot][0]]])]))
  const bar=el('div','model-tabs')
  const group=el('div','mode')
  const src=btn(media?'原片':'展开图',()=>select(false),'')
  const model=btn('盲拧模型',()=>select(true),'')
  group.append(src,model)
  const tools=el('div','model-tools')
  const codes=btn('字母',()=>{letters=!letters;draw(true)},'bld-layer')
  codes.title='显示或隐藏贴纸字母'
  const reset=btn('',()=>viewer?.reset(),'icon');reset.title='复位视角';reset.setAttribute('aria-label',reset.title)
  reset.append(icon('refresh'));tools.append(codes,reset)
  bar.append(group,tools)
  const panel=el('div','model-view bld-view'),canvas=el('div','bld-view-canvas')
  const stage=el('div','bld-now'),note=el('div','bld-next')
  panel.append(stage,canvas,note)
  box.append(bar,screen,panel)
  let viewer,enabled=false,letters=true,last=-1,prevAmount=-1,at=0,force=0
  function draw(refresh=false){
    if(!enabled||!viewer)return
    const [index,amount]=sample(at,force)
    if(!refresh&&index===last&&amount===prevAmount)return
    last=index;prevAmount=amount
    const event=events[index]
    const ch=data.chapters.find(ch=>ch.start<=index&&index<ch.end)
    const playing=event?.move
    const final=index===events.length
    panel.dataset.step=index
    panel.dataset.scheme=scheme.top+scheme.front
    panel.dataset.turn=playing||''
    codes.setAttribute('aria-pressed',String(letters))
    stage.textContent=event?.setup?'起手调整':final?(data.complete?'已复原':'已到最后一组'):groupTitle(ch)
    note.textContent=playing?'下一步 '+(event.label||playing):codeTitle(scheme)
    viewer.render({state:states[index],move:playing,amount,letters,
      reverseHalf:event?.displayQuarter?.endsWith("'"),highlight:highlights.get(ch)??[],guide:!ch||ch.kind==='other'})
  }
  function select(on){
    const switched=on!==enabled
    enabled=on
    screen.hidden=on;tools.hidden=panel.hidden=!on
    src.setAttribute('aria-pressed',String(!on));model.setAttribute('aria-pressed',String(on))
    if(on&&!viewer)viewer=scene(canvas,scheme)
    draw(true)
    if(switched)changed?.(on)
  }
  select(!media)
  return {get active(){return enabled},select,relabel(){draw(true)},tick(t,idx){at=t;force=idx;draw();return enabled?last:null},close(){viewer?.close()}}
}
export function blindPanel(side,path,seek,markGroup){
  const {data,scheme}=path
  side.classList.add('bld-side')
  const summary=el('div','bld-overview')
  const info=el('div','bld-overview-top')
  info.append(el('h3','',data.complete?'归位顺序':'正向追踪'),el('span','',data.total+' 组 · '+data.slices+' 次中层'))
  const config=el('div','bld-frame-summary')
  const desc=(k)=>sticker(k)+' ('+labelAt(scheme,k)+')'
  config.textContent=codeTitle(scheme)+'  ·  '+planName(scheme)+'  ·  棱 '+desc(scheme.edgeBuffer)+'  ·  角 '+desc(scheme.cornerBuffer)
  summary.append(info,config)
  side.append(summary)
  const memo=btn('',()=>seek(0,0),'bld-memo')
  memo.append(el('span','','起表至首步'),el('strong','',sec(data.firstMs)+' s'))
  memo.title='按首个转动时间估计，包含起手'
  side.append(memo)
  const labels=el('div','bld-cols')
  for(const title of ['块组 / 目标','步数','用时 (s)','归位'])labels.append(el('span','',title))
  side.append(labels)
  const buttons=[]
  const lead=path.setup||0,first=path.events[lead]
  for(const ch of data.chapters){
    const row=el('div','bld-chapter')
    row.dataset.kind=ch.kind
    const start=btn('',()=>seek(ch.start,ch.start===lead?Math.max(0,(first?.sec??first?.ms/1000)-.27):undefined),'bld-jump')
    const label=el('span','bld-label')
    label.append(el('b','',groupTitle(ch)),el('small','',groupDetail(ch)))
    start.append(label,el('span','',ch.steps),el('span','',sec(ch.ms)))
    start.title='从第 '+(ch.start-lead+1)+' 步播放 · '+ch.moves
    const stop=btn(ch.gain?'+'+ch.gain:'—',()=>seek(ch.end),'bld-end')
    stop.title='定位到第 '+(ch.end-lead)+' 步完成时 · 累计归位 '+ch.solved+' / 20'
    stop.setAttribute('aria-label',stop.title)
    row.onmouseenter=()=>markGroup(ch)
    row.onmouseleave=()=>markGroup()
    row.append(start,stop);side.append(row)
    buttons.push(row)
  }
  const total=el('div','bld-total')
  const label=data.complete?'整段已校验':'追踪到第 '+data.cut+' 步'
  total.append(el('b','',label),el('span','','归位 '+data.completedPieces+' / 20 块'))
  side.append(total)
  if(data.unconfirmed)side.append(el('p','note','末组之后还有 '+data.unconfirmed+' 个候选动作，不计入归位手序。'))
  side.append(el('p','note','点组名看起点，点右列跳至归位瞬间。字母顺序从缓冲贴纸出发，箭头表示贴纸去向。'))
  return buttons
}
