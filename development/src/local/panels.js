import {say,sayStored,sayPuzzle} from '../core/i18n.js'
import {el,btn,field,note,row,select,check,modal,releaseMovie,saveFile,toast} from './ui.js'
import {puzzles,puzzleOf,puzzleId,classic,hasClassic,visual,targetOf,decoderFor} from '../core/projects.js'
import {compatibility,platform} from '../core/platform.js'
import catalog from '../generated/manifest.js'
import {space,storedBytes} from '../storage/ledger.js'
import {parseArchive} from '../storage/archive.js'
import {groupName,modeName,modelName,positionOptions} from './labels.js'
import {cleanName,defaultGroups} from '../storage/practice-groups.js'
import {position} from '../adapters/puzzles/333/review/view-math.js'

export function editScramble(target,apply,group) {
  const content=modal.show(say('scramble.dialog'))
  const text=el('textarea')
  text.rows=4;text.spellcheck=false;text.value=target?.scramble||''
  const warning=el('p','dialog-alert')
  const submit=()=>{
    try{apply(targetOf(group,text.value));modal.close()}
    catch(e){warning.textContent=sayStored(e.message)}
  }
  text.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();submit()}}
  content.append(field(say('scramble.field',{puzzle:sayPuzzle(puzzleOf(group).label)}),text),warning,row(btn(say('common.cancel'),()=>modal.close()),btn(say('scramble.apply'),submit,'primary')))
  text.focus();text.select()
}
export function importPanel(target,config,send,preset=null){
  const group=config.group
  const auto=visual({...group,imported:true}),native=auto&&classic(group)
  let file,url
  const movie=el('video','input-preview')
  const content=modal.show(config.mode==='blind'?say('import.titleBlind'):say('import.title'),'import-panel',()=>{
    movie.pause();movie.removeAttribute('src');movie.load()
    releaseMovie(url)
  })
  movie.muted=true;movie.controls=true;movie.playsInline=true;movie.preload='metadata';movie.hidden=true
  const picker=el('input')
  picker.type='file';picker.accept='video/*,.mov,.mp4,.m4v,.webm,.mkv';picker.id='movieFile'
  const title=el('span','',say('import.choose'))
  const zone=el('div','take-file');zone.append(title,picker)
  const scramble=el('textarea');scramble.rows=2;scramble.id='importScramble';scramble.value=target?.scramble||''
  const model=select(['A','B','C'].map(m=>[m,modelName(m)]),config.model)
  const locator=select([['auto',say('locator.auto')],['focus',say('locator.focus')]],config.locator||'auto')
  const side=select(positionOptions(),position(config.cameraSide))
  side.id='importSide'
  const paired=el('div','pair-fields')
  paired.append(field(say('settings.model'),model),field(say('settings.locator'),locator))
  const clock=el('div','pair-fields')
  const createTime=(label,id)=>{
    const input=el('input')
    input.type='number';input.id=id;input.min='0';input.step='.001';input.placeholder=say('import.auto')
    const block=el('div')
    block.append(field(label,input),btn(say('import.useFrame'),()=>{input.value=movie.currentTime.toFixed(3)},'link'))
    clock.append(block)
    return input
  }
  const start=createTime(say('import.start'),'importStart'),end=createTime(say('import.end'),'importEnd')
  const warning=el('p','dialog-alert')
  movie.onerror=()=>{
    if(movie.hasAttribute('src'))warning.textContent=say('import.noPreview')
  }
  function choose(value) {
    if(!value)return
    file=value
    releaseMovie(url)
    url=URL.createObjectURL(file)
    movie.src=url;movie.hidden=false;title.textContent=file.name+' · '+space(file.size)
    start.value=end.value='';warning.textContent=''
  }
  zone.ondragover=e=>e.preventDefault()
  zone.ondrop=e=>{e.preventDefault();choose(e.dataTransfer.files[0])}
  picker.onchange=()=>choose(picker.files[0])
  if(preset)choose(preset)
  const submit=btn(auto?say('import.reconstruct'):say('import.save'),async()=>{
    try{
      if(!file)throw Error(say('import.chooseFirst'))
      const target=targetOf(group,scramble.value)
      const estimated=!start.value&&!end.value
      const a=Number(start.value),b=Number(end.value)
      if(!native&&estimated&&!(Number.isFinite(movie.duration)&&movie.duration>0))
        throw Error(say('import.waitLength'))
      if(!estimated&&(!start.value||!end.value||a<0||!(b>a)||!Number.isFinite(b)||b>movie.duration+.2))
        throw Error(say('import.badTimes'))
      submit.disabled=true
      await send({groupId:group.id,file,target,estimated,start:a,duration:estimated?(native?0:movie.duration*1000):(b-a)*1000,
        options:{model:model.value,locator:locator.value,cameraSide:side.value}})
    }catch(e){warning.textContent=sayStored(e.message);submit.disabled=false}
  },'primary')
  submit.id='submitVideo'
  const preview=el('div','import-view'),options=el('div','import-options')
  preview.append(zone,movie)
  options.append(field(config.mode==='blind'?say('import.scrambleBlind'):say('import.scramble'),scramble),paired,field(say('settings.side'),side),clock,
    note(!native?say(auto?'import.noteOther':'import.noteSave'):config.mode==='blind'?say('import.noteBlind'):say('import.note')),
    warning,row(btn(say('common.cancel'),()=>modal.close()),submit))
  if(!native){
    paired.remove()
    side.closest('label').remove()
    start.placeholder=end.placeholder=say('import.fullLength')
  }
  content.append(preview,options)
}

export function settingsPanel({store,engine,camera,group,processor,onChange,demo}){
  const box=modal.show(say('bar.settings'))
  const cfg=store.cfg
  const providers=[['auto',say('settings.providerAuto')],...catalog.compute.map(p=>[p.id,sayStored(p.label)])]
  const provider=select(providers,providers.some(([v])=>v===cfg.provider)?cfg.provider:'auto')
  provider.id='computeProvider'
  const net=select(['A','B','C'].map(m=>[m,modelName(m)]),cfg.model)
  const locator=select([['auto',say('locator.auto')],['focus',say('locator.focus')]],cfg.locator||'auto')
  const compute=el('div','pair-fields')
  compute.append(field(say('settings.model'),net),field(say('settings.locator'),locator))
  const side=select(positionOptions(),position(cfg.cameraSide))
  const style=select([['Rw',"Rw · Rw' · Rw2"],['r',"r · r' · r2"]],cfg.wideNotation==='r'?'r':'Rw')
  side.id='defaultSide';style.id='defaultWide'
  const view=el('div','pair-fields')
  view.append(field(say('settings.side'),side),field(say('settings.wide'),style))
  const live=check(say('settings.live'),cfg.live)
  const block=check(say('settings.blockWrong'),cfg.blockWrong)
  block.querySelector('input').id='blockWrong'
  const save=check(say('settings.keep'),cfg.record)
  save.querySelector('input').disabled=!!store.temporary
  const display=check(say('settings.points'),cfg.showPoints)
  const native=hasClassic()&&classic(group)
  const description=native?(engine.error||engine.reason||say('settings.noteNative')):
    decoderFor(group)?.label||say('settings.noteBasic')
  const status=note(sayStored(description))
  const compat=btn(say('settings.exportDevice'),()=>{
    const data=JSON.stringify(compatibility(camera,engine),null,2)
    saveFile(new Blob([data],{type:'application/json'}),'GodsEYE-device.json')
  },'link')
  compat.id='exportDevice'
  const info=el('details','device-details')
  info.append(el('summary','',say('settings.compat',{platform:sayStored(platform.label)})),
    note(say('settings.compatNote')),compat)

  const fail=el('p','dialog-alert')
  const manage=btn(say('settings.licenses'),()=>saveFile(new Blob([globalThis.GE_NOTICES],{type:'text/plain'}),'GodsEye-LICENSES.txt'),'link')
  if(native||decoderFor(group))box.append(field(say('settings.provider'),provider))
  if(native)box.append(compute,view,live,block)
  box.append(save)
  if(native)box.append(display)
  box.append(status,info,fail)
  box.append(row(manage,...(classic(group)?[btn(say('settings.sample'),demo,'link')]:[]),btn(say('settings.save'),async()=>{
    if((processor.busy||processor.live)&&provider.value!==cfg.provider){fail.textContent=say('settings.busy');return}
    const reset=provider.value!==cfg.provider
    await store.configure({cameraSide:side.value,wideNotation:style.value,
      live:live.querySelector('input').checked,record:save.querySelector('input').checked,
      showPoints:display.querySelector('input').checked,blockWrong:block.querySelector('input').checked,model:net.value,locator:locator.value,provider:provider.value})
    if(reset)processor.reset()
    onChange(false)
    modal.close()
  },'primary')))
}
export function storagePanel(store,records,refresh){
  const content=modal.show(say('storage.title'))
  const used=records.reduce((s,r)=>s+storedBytes(r),0)
  const meter=el('progress','loader')
  meter.max=store.cfg.limit*1024**3;meter.value=used
  const cap=el('input')
  cap.type='number';cap.value=String(store.cfg.limit);cap.min='.01';cap.max='2048';cap.step='.01';cap.id='storageLimit'
  const msg=note('')
  const exportResults=async()=>{
    const latest=await store.read()
    if(latest.some(r=>['working','queued','pending'].includes(r.analysis))){
      msg.textContent=say('storage.busy');return
    }
    saveFile(new Blob([JSON.stringify({version:1,groups:await store.listGroups(),records:latest.map(({perception,...r})=>r)})],{type:'application/json'}),
      'GodsEye-'+new Date().toISOString().slice(0,10)+'.json')
  }
  if(store.temporary){
    content.append(note(say('storage.temporary')),msg,row(btn(say('storage.export'),exportResults)))
    return
  }
  const restore=el('input')
  restore.type='file';restore.accept='.json,application/json';restore.id='restoreResults';restore.hidden=true
  const open=btn(say('storage.restore'),()=>restore.click(),'link')
  restore.onchange=async()=>{
    const file=restore.files[0],rev=modal.revision
    if(!file)return
    open.disabled=true;msg.textContent=say('storage.checking')
    try{
      const {groups,rows}=await parseArchive(await file.text())
      const saved=await store.savedGroups(),current=saved??defaultGroups()
      const newGroups=groups.filter(g=>!current.some(x=>x.id===g.id)).length
      const ids=new Set((await store.read()).map(r=>r.record_id))
      const add=rows.filter(r=>!ids.has(r.record_id))
      if(modal.revision!==rev)return
      // 全新浏览器也能恢复只改过默认分组名称、还没开始计时的备份。
      const initialNames=!saved&&!ids.size&&current.some(g=>groups.find(h=>h.id===g.id)?.name!==g.name)
      if(!add.length&&!newGroups&&!initialNames){msg.textContent=say('storage.nothing');return}
      if(!confirm(say(initialNames?'storage.confirmRestoreNames':'storage.confirmRestore',{sessions:newGroups,solves:add.length,
        moves:add.filter(r=>r.result?.ok).length,skipped:rows.length-add.length}))){
        msg.textContent=say('storage.cancelled');return
      }
      const count=await store.merge(rows,groups)
      await refresh()
      if(modal.revision===rev){modal.close();toast(say(initialNames?'storage.restoredNames':'storage.restored',{sessions:newGroups,solves:count}))}
    }catch(e){msg.textContent=sayStored(e.message)}
    finally{restore.value='';open.disabled=false}
  }
  content.append(el('h3','',say('storage.usage',{n:records.filter(r=>r.bytes).length,size:space(used)})),meter,
    field(say('storage.limit'),cap),
    note(say('storage.limitNote')),
    note(say('storage.backupNote')),
    restore,msg,row(btn(say('storage.export'),exportResults),open,btn(say('storage.apply'),async()=>{
      const limit=Number(cap.value)
      if(!Number.isFinite(limit)||limit<.01||limit>2048){msg.textContent=say('storage.range');return}
      if(used>limit*1024**3&&!confirm(say('storage.confirmTrim')))return
      await store.configure({limit});await refresh();modal.close()
    },'primary')))
}

// 确认只对应当前展示的清单，关闭后未完成的预览不得再弹出。
export async function deleteGroupPanel(preview,remove){
  const root=modal.show(say('session.deleteTitle'),'group-editor group-delete')
  const rev=modal.revision
  root.append(note(say('session.checking')))
  let plan
  try{plan=await preview()}catch(e){
    if(modal.revision===rev){modal.close();toast(e.message)}
    return
  }
  if(modal.revision!==rev)return
  const {group,ids,videos,next}=plan
  const summary=el('div','group-summary')
  summary.append(el('strong','',groupName(group)),el('span','',sayPuzzle(puzzleOf(group).label)+' · '+modeName(group.mode)))
  const count=el('p','group-impact')
  count.id='groupDeleteCount'
  // 句子由语言文件决定语序，再把两处数量换成粗体。
  const bold={solves:say('session.deleteSolves',{n:ids.length}),videos:say('session.deleteVideos',{n:videos.length})}
  for(const part of say('session.deleteImpact',{solves:'\0solves\0',videos:'\0videos\0'}).split('\0'))
    count.append(bold[part]?el('strong','',bold[part]):part)
  const after=note(say(next.id?'session.willOpen':'session.willCreate',{name:groupName(next)}))
  const cancel=btn(say('common.cancel'),()=>modal.close())
  const confirm=btn(say('session.deleteForever'),async()=>{
    if(confirm.disabled||modal.revision!==rev)return
    confirm.disabled=cancel.disabled=true
    confirm.textContent=say('session.deleting')
    try{
      await remove(plan)
      if(modal.revision===rev)modal.close()
      toast(say('session.deleted',{name:groupName(group)}))
    }catch(e){
      if(modal.revision===rev)modal.close()
      toast(e.message)
    }
  },'primary')
  confirm.id='deleteGroup'
  confirm.setAttribute('aria-describedby',count.id)
  root.replaceChildren(summary,count,after,row(cancel,confirm))
  cancel.focus()
}

// 模式仅在创建时可选，编辑只允许改名。
export function groupPanel(group,create,save){
  const root=modal.show(create?say('session.newTip'):say('session.renameTitle'),'group-editor')
  const name=el('input')
  name.id='groupName';name.type='text';name.placeholder=say('session.placeholder');name.autocomplete='off'
  name.value=create?'':groupName(group)
  const project=select(puzzles.map(p=>[p.id,sayPuzzle(p.label)]),puzzleId(group))
  project.id='groupPuzzle'
  const mode=select([],group.mode)
  mode.id='groupMode'
  const help=note('')
  function matchMode(){
    const p=puzzleOf({puzzleId:project.value})
    const preferred=mode.value||group.mode
    mode.replaceChildren(...p.modes.map(m=>new Option(modeName(m),m)))
    mode.value=p.modes.includes(preferred)?preferred:p.modes[0]
    mode.disabled=p.modes.length===1
    const auto=visual({puzzleId:p.id,mode:mode.value})
    const tip=mode.value==='smart'?say('session.supportsSmart'):auto?say('session.supportsAuto'):
      p.id==='333'?say('session.supportsTiming'):say('session.supportsManual')
    help.replaceChildren(tip,el('br'),say('session.fixedNote'))
  }
  project.onchange=mode.onchange=matchMode
  matchMode()
  const warning=el('p','','')
  warning.id='groupWarning';warning.setAttribute('role','alert')
  const rev=modal.revision
  const submit=btn(create?say('session.create'):say('common.save'),async()=>{
    if(submit.disabled)return
    submit.disabled=true
    try{
      const item={id:create?crypto.randomUUID():group.id,name:!create&&name.value===groupName(group)?group.name:cleanName(name.value),mode:create?mode.value:group.mode,puzzleId:create?project.value:puzzleId(group)}
      const ok=await save(item,create)
      if(ok&&rev===modal.revision)modal.close()
    }catch(e){
      warning.textContent=sayStored(e.message);name.select()
    }finally{submit.disabled=false}
  },'primary')
  submit.id='saveGroup'
  name.oninput=()=>{warning.textContent=''}
  name.onkeydown=e=>{
    if(e.key==='Enter'&&!e.isComposing){e.preventDefault();submit.click()}
  }
  root.append(field(say('session.name'),name))
  if(create){
    const fields=el('div','pair-fields')
    fields.append(field(say('session.puzzle'),project),field(say('bar.mode'),mode))
    root.append(fields,help)
  }
  else{
    const fixed=el('div','fixed-mode')
    fixed.append(el('span','',say('session.fixedMode',{puzzle:sayPuzzle(puzzleOf(group).label)})),el('strong','',modeName(group.mode)))
    root.append(fixed)
  }
  root.append(warning,row(btn(say('common.cancel'),()=>modal.close(),'light'),submit))
  name.focus();name.select()
}
