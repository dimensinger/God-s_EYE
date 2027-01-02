import {say,sayStored} from '../core/i18n.js'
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
  const previous=btn(say('manual.previous'),()=>go(pos-1),'link')
  const next=btn(say('manual.next'),()=>go(pos+1),'link')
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
    progress.textContent=pos===0?say('detail.scrambled'):pos===events.length?say('manual.solved',{n:pos}):say('manual.position',{n:pos,total:events.length})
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
      step.title=say('manual.move',{n:(i+1)})
      steps.push(step);moves.append(step)
    })
    board.append(keys,moves)
  }
  go(0,false)
  panel.append(board);content.append(panel)
  if(!busy){
    const editor=el('details','project-entry')
    editor.open=!events.length
    const title=el('summary','',events.length?say('manual.edit'):say('manual.title'))
    const text=el('textarea')
    text.id='manualMoves';text.rows=3;text.spellcheck=false
    text.placeholder=say('manual.placeholder')
    text.value=events.map(e=>e.move).join(' ')
    const status=el('p','dialog-alert')
    status.setAttribute('role','status')
    const save=btn(say('manual.save'),async()=>{
      save.disabled=true;status.textContent=''
      try{
        const value=fromText(record,text.value)
        if(timed&&!confirm(say('manual.confirm')))return
        const id=record.record_id
        await withJob(id,async()=>{
          const current=await owner.store.get(id)
          if(!current||owner.inFlight.has(id)||current.jobStarted!==record.jobStarted||
              JSON.stringify(current.result)!==JSON.stringify(record.result))throw Error(say('manual.changed'))
          await owner.store.update(id,{analysis:'ready',result:value})
        },()=>{throw Error(say('job.elsewhere'))})
        await owner.refresh()
        if(owner.id===id&&modal.active)await owner.show(id)
      }catch(e){status.textContent=sayStored(e.message)}
      finally{save.disabled=false}
    },'primary')
    save.id='saveManual'
    editor.append(title,field(say('manual.moves'),text),
      note(say('manual.note')),
      status,row(save))
    if(driver&&!events.length)content.append(note(say('manual.module',{name:sayStored(driver.label)})))
    content.append(editor)
  }
  return ()=>{
    if(movie){movie.ontimeupdate=null;movie.pause();movie.removeAttribute('src');movie.load()}
  }
}
