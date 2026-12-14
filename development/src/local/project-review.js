import {el,btn,field,note,row,modal} from './ui.js'
import {puzzleOf,decoderFor} from '../core/projects.js'
import {fromText} from '../core/replay.js'
import {withJob} from '../storage/ledger.js'

// 可重放任意项目状态，不依赖 54 格、CFOP 分段或三阶持方估计。
export function projectReview(content,record,url,owner,busy){
  const puzzle=puzzleOf(record),driver=decoderFor(record)
  const result=record.result,events=result?.events||[],timed=result?.origin==='video'
  const panel=el('div','project-replay')
  const board=el('div','project-board')
  const moves=el('div','project-moves')
  const diagram=el('div','project-net')
  const progress=el('span')
  const previous=btn('上一步',()=>go(pos-1),'link')
  const next=btn('下一步',()=>go(pos+1),'link')
  previous.id='projectPrevious';next.id='projectNext'
  const keys=row(previous,progress,next)
  keys.classList.add('project-step')
  const movie=url?el('video','project-video'):null
  let pos=-1
  let state=record.initial
  const steps=[]
  function go(i,seek=true){
    if(i<0||i>events.length)return
    if(movie&&timed&&seek){
      movie.pause()
      movie.currentTime=i?events[i-1].sec:0
    }
    if(i===pos)return
    if(pos<0||pos>i){state=record.initial;pos=0}
    for(;pos<i;pos++)state=puzzle.impl.apply(state,events[pos].move)
    diagram.replaceChildren(puzzle.impl.render(state,true))
    previous.disabled=pos===0;next.disabled=pos===events.length
    progress.textContent=pos===0?'打乱初态':pos===events.length?'已复原 · '+pos+' 步':'第 '+pos+' / '+events.length+' 步'
    steps.forEach((b,j)=>b.setAttribute('aria-current',String(pos===j+1)))
  }
  if(movie){
    movie.controls=true;movie.playsInline=true;movie.preload='metadata';movie.muted=true;movie.src=url
    if(timed)movie.ontimeupdate=()=>{
      let count=0
      while(count<events.length&&events[count].sec<=movie.currentTime+.001)count++
      go(count,false)
    }
    panel.append(movie)
  }
  board.append(diagram)
  if(events.length){
    events.forEach(({move},i)=>{
      const step=btn(move,()=>go(i+1),'project-move')
      step.title='第 '+(i+1)+' 步'
      steps.push(step);moves.append(step)
    })
    board.append(keys,moves)
  }
  go(0,false)
  panel.append(board);content.append(panel)
  if(!busy){
    const editor=el('details','project-entry')
    editor.open=!events.length
    const title=el('summary','',events.length?'修改手动复盘':'手动复盘')
    const text=el('textarea')
    text.id='manualMoves';text.rows=3;text.spellcheck=false
    text.placeholder="输入实际手序，如 F' U2 R"
    text.value=events.map(e=>e.move).join(' ')
    const status=el('p','dialog-alert')
    status.setAttribute('role','status')
    const save=btn('校验并保存',async()=>{
      save.disabled=true;status.textContent=''
      try{
        const value=fromText(record,text.value)
        if(timed&&!confirm('保存手录复盘将替换自动识别的手序和时间点，保留原片。确认替换？'))return
        const id=record.record_id
        await withJob(id,async()=>{
          const current=await owner.store.get(id)
          if(!current||owner.inFlight.has(id)||current.jobStarted!==record.jobStarted||
              JSON.stringify(current.result)!==JSON.stringify(record.result))throw Error('成绩已变化，请重新打开本把')
          await owner.store.update(id,{analysis:'ready',result:value})
        },()=>{throw Error('另一个窗口正在处理本把')})
        await owner.refresh()
        if(owner.id===id&&modal.active)await owner.show(id)
      }catch(e){status.textContent=e.message}
      finally{save.disabled=false}
    },'primary')
    save.id='saveManual'
    editor.append(title,field('手序',text),
      note('按打乱时的坐标系输入，用空格分隔。仅保存可以完整复原的手序。手录不生成动作时间。'),
      status,row(save))
    if(driver&&!events.length)content.append(note('自动复盘模块 · '+driver.label))
    content.append(editor)
  }
  return ()=>{
    if(movie){movie.ontimeupdate=null;movie.pause();movie.removeAttribute('src');movie.load()}
  }
}
