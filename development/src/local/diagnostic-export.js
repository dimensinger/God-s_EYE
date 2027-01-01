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
    $('batchCount').textContent='已选 '+n+' 把'
    $('batchAll').textContent=n===shown.length?'清空':'全选'
    $('batchIssues').disabled=!shown.some(issue)
    $('batchSize').textContent=n?('原片 '+space(picked.reduce((s,r)=>s+(r.bytes||0),0))+
      (missing?' · '+missing+' 把无录像':'')):'勾选要分享的成绩'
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
    if(rows.some(r=>!r)){await refresh();throw Error('部分成绩已删除，请重新核对')}
    if(rows.some(r=>pending(r)||busy(r.record_id)))throw Error('所选成绩仍在保存或解算，请稍后导出')
    const bytes=rows.reduce((s,r)=>s+(r.bytes||0),0)
    const missing=rows.filter(r=>!r.bytes).length
    const redo=rows.filter(r=>r.bytes&&!r.perception?.size&&canReplay(r)).length
    const controller=new AbortController(),signal=controller.signal
    let worker
    const content=modal.show('导出诊断包','batch-dialog',()=>{
      controller.abort()
      worker?.close()
    })
    const description=note('仅在本机生成，包含原始录像、打乱与初态、起停时间、逐帧格心和解算日志。分享前请核对画面。')
    const totals=el('div','batch-totals')
    for(const [value,label] of [[rows.length,'已选成绩'],[rows.length-missing,'原始录像'],[space(bytes),'录像大小']]){
      const cell=el('div')
      cell.append(el('strong','',value),el('small','',label))
      totals.append(cell)
    }
    content.append(totals,description)
    if(missing)content.append(note(missing+' 把没有录像，仍会导出已有数据。'))
    if(redo)content.append(note(redo+' 把缺少逐帧数据，将在本机从录像补算并标注来源。不会改写成绩。'))
    const status=el('p','batch-status'),meter=el('progress','loader')
    status.setAttribute('role','status')
    meter.hidden=true;meter.max=rows.length
    const cancel=btn('取消',()=>modal.close())
    const start=btn('生成 ZIP',async()=>{
      if(running||signal.aborted)return
      running=true;start.disabled=true;meter.hidden=false;meter.value=0
      cancel.textContent='停止导出'
      let done
      try{
        const recompute=hasClassic()?async(video,options)=>{
          signal.throwIfAborted()
          const model=options.model||'A'
          worker??=new LocalWorker(msg=>{
            if(msg.type==='progress'&&msg.done)status.textContent='正在补算格心 · 第 '+msg.done+' 帧'
          })
          await worker.init('wasm',model)
          signal.throwIfAborted()
          const result=await worker.ask('perception',{file:video.slice(0,video.size,video.type),
            opts:{model,locator:options.locator||'auto',roi:options.roi??null,environment:options.environment}})
          if(!result.perception)throw Error(result.info?.traceIssue||'没有逐帧感知结果')
          return result.perception
        }:null
        const {file,manifest}=await exportDiagnostics({rows,group:current,signal,build:globalThis.GE_BUILD,
          media:id=>store.media(id),recompute,progress:({index,count,number,part,text})=>{
            meter.value=index+part
            status.textContent=(index+1)+' / '+count+'　#'+number+' · '+text
          }})
        signal.throwIfAborted()
        const stamp=new Date().toISOString().slice(0,19).replace(/[-:]/g,'')
        saveFile(file,'GodsEYE-'+stamp+'-'+rows.length+'.zip')
        const lost=manifest.records.filter(r=>!r.video).length
        const unavailable=manifest.records.filter(r=>r.perception==='unavailable').length
        done='已生成 '+rows.length+' 把诊断包 · '+space(file.size)+(lost?' · '+lost+' 把无录像':'')+
          (unavailable?' · '+unavailable+' 把无逐帧数据':'')
      }catch(e){
        if(!signal.aborted){
          status.textContent='导出中断 · '+e.message
          meter.hidden=true;start.disabled=false;start.textContent='重新生成';cancel.textContent='取消'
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
