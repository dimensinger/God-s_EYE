import {say,sayStored} from '../core/i18n.js'
import {hasClassic,classic} from '../core/projects.js'
import {LocalWorker} from '../core/client.js'
import {exportDiagnostics} from '../storage/diagnostics.js'
import {space} from '../storage/ledger.js'
import {$,btn,el,row,modal,toast,note,saveFile} from './ui.js'

const issue=r=>r.wrong||r.dnf||r.prestart?.count||r.result?.late_turns||r.stopCheck?.status==='unsolved'||
  ['failed','partial','skipped'].includes(r.analysis)||r.media==='failed'||r.videoHealth?.issue
const pending=r=>['queued','working','pending'].includes(r.analysis)
const canReplay=r=>hasClassic()&&classic(r)&&(r.mode!=='smart'||r.imported)

export function diagnosticSelection({store,paint,refresh,group,busy}){
  const ledger=$('rows').closest('.ledger'),selected=new Set()
  let enabled=false,scope='',shown=[],running=false
  function update(){
    const picked=shown.filter(r=>selected.has(r.record_id))
    const n=picked.length,missing=picked.filter(r=>!r.bytes).length
    $('batchCount').textContent=say('batch.count',{n})
    $('batchAll').textContent=n===shown.length?say('batch.clear'):say('batch.all')
    $('batchIssues').disabled=!shown.some(issue)
    $('batchSize').textContent=n?say(missing?'batch.sizeMissing':'batch.sizeAll',
      {size:space(picked.reduce((s,r)=>s+(r.bytes||0),0)),n:missing}):say('batch.hint')
    $('batchZip').disabled=!n||running
  }
  function sync(entries,id,filter){
    const key=id+'/'+filter
    if(!entries.length||scope!==key){
      selected.clear();enabled=false
    }
    scope=key;shown=entries
    ledger.classList.toggle('picking',enabled)
    $('batchSelect').hidden=!shown.length
    $('batchTools').hidden=$('batchFooter').hidden=!enabled
    if(enabled){
      const visible=new Set(entries.map(r=>r.record_id))
      for(const id of selected)if(!visible.has(id))selected.delete(id)
      update()
    }
  }
  function close(){
    selected.clear();enabled=false;paint()
  }
  function bind(button,r){
    const id=r.record_id
    button.setAttribute('role','checkbox')
    button.setAttribute('aria-checked',String(selected.has(id)))
    button.setAttribute('aria-label',button.title)
    button.onclick=()=>{
      if(selected.has(id))selected.delete(id)
      else selected.add(id)
      button.setAttribute('aria-checked',String(selected.has(id)))
      update()
    }
  }
  $('batchSelect').onclick=()=>{enabled=true;paint();$('batchAll').focus({preventScroll:true})}
  $('batchCancel').onclick=close
  $('batchAll').onclick=()=>{
    const clear=selected.size===shown.length
    selected.clear()
    if(!clear)for(const r of shown)selected.add(r.record_id)
    paint()
  }
  $('batchIssues').onclick=()=>{
    selected.clear()
    for(const r of shown)if(issue(r))selected.add(r.record_id)
    paint()
  }

  async function present(){
    if(running||!selected.size||!enabled)return
    const current=group()
    const ids=shown.filter(r=>selected.has(r.record_id)).map(r=>r.record_id)
    const records=new Map((await store.read()).map(r=>[r.record_id,r]))
    const rows=ids.map(id=>records.get(id))
    if(modal.active||!enabled||current.id!==group().id||ids.length!==selected.size||ids.some(id=>!selected.has(id)))return
    if(rows.some(r=>!r)){await refresh();throw Error(say('batch.gone'))}
    if(rows.some(r=>pending(r)||busy(r.record_id)))throw Error(say('batch.busy'))
    const bytes=rows.reduce((s,r)=>s+(r.bytes||0),0)
    const missing=rows.filter(r=>!r.bytes).length
    const redo=rows.filter(r=>r.bytes&&!r.perception?.size&&canReplay(r)).length
    const controller=new AbortController(),signal=controller.signal
    let worker
    const content=modal.show(say('batch.title'),'batch-dialog',()=>{
      controller.abort()
      worker?.close()
    })
    const description=note(say('batch.note'))
    const totals=el('div','batch-totals')
    for(const [value,label] of [[rows.length,say('batch.solves')],[rows.length-missing,say('batch.videos')],[space(bytes),say('batch.size')]]){
      const cell=el('div')
      cell.append(el('strong','',value),el('small','',label))
      totals.append(cell)
    }
    content.append(totals,description)
    if(missing)content.append(note(say('batch.missing',{n:missing})))
    if(redo)content.append(note(say('batch.redo',{n:redo})))
    const status=el('p','batch-status'),meter=el('progress','loader')
    status.setAttribute('role','status')
    meter.hidden=true;meter.max=rows.length
    const cancel=btn(say('common.cancel'),()=>modal.close())
    const start=btn(say('batch.build'),async()=>{
      if(running||signal.aborted)return
      running=true;start.disabled=true;meter.hidden=false;meter.value=0
      cancel.textContent=say('batch.stop')
      let done
      try{
        const recompute=hasClassic()?async(video,options)=>{
          signal.throwIfAborted()
          const model=options.model||'A'
          worker??=new LocalWorker(msg=>{
            if(msg.type==='progress'&&msg.done)status.textContent=say('batch.recomputing',{n:msg.done})
          })
          await worker.init('wasm',model)
          signal.throwIfAborted()
          const result=await worker.ask('perception',{file:video.slice(0,video.size,video.type),
            opts:{model,locator:options.locator||'auto',roi:options.roi??null}})
          if(!result.perception)throw Error(result.info?.traceIssue||say('batch.noTrace'))
          return result.perception
        }:null
        const {file,manifest}=await exportDiagnostics({rows,group:current,signal,build:globalThis.GE_BUILD,
          media:id=>store.media(id),recompute,progress:({index,count,number,part,text})=>{
            meter.value=index+part
            status.textContent=say('batch.progress',{index:index+1,count,number,text:sayStored(text)})
          }})
        signal.throwIfAborted()
        const stamp=new Date().toISOString().slice(0,19).replace(/[-:]/g,'')
        saveFile(file,'GodsEYE-'+stamp+'-'+rows.length+'.zip')
        const lost=manifest.records.filter(r=>!r.video).length
        const unavailable=manifest.records.filter(r=>r.perception==='unavailable').length
        done=[say('batch.done',{n:rows.length,size:space(file.size)}),lost?say('batch.doneVideo',{n:lost}):'',
          unavailable?say('batch.doneTrace',{n:unavailable}):''].filter(Boolean).join(' · ')
      }catch(e){
        if(!signal.aborted){
          status.textContent=say('batch.failed',{reason:sayStored(e.message)})
          meter.hidden=true;start.disabled=false;start.textContent=say('batch.rebuild');cancel.textContent=say('common.cancel')
        }
      }finally{
        running=false
        worker?.close();worker=null
        update()
      }
      if(done&&!signal.aborted){modal.close();close();toast(done)}
    },'primary')
    start.id='buildZip'
    content.append(meter,status,row(cancel,start))
  }
  $('batchZip').onclick=()=>present().catch(e=>toast(e.message))
  return {sync,close,bind,get active(){return enabled},get busy(){return running}}
}
