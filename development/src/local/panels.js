import {el,btn,field,note,row,select,check,modal,releaseMovie,saveFile,toast} from './ui.js'
import {puzzles,puzzleOf,puzzleId,classic,hasClassic,visual,targetOf,decoderFor} from '../core/projects.js'
import {compatibility,platform} from '../core/platform.js'
import catalog from '../generated/manifest.js'
import {space,storedBytes} from '../storage/ledger.js'
import {validProfile} from '../adapters/puzzles/333/vision/environment.js'
import {parseArchive} from '../storage/archive.js'
import {practiceModes,cleanName,defaultGroups} from '../storage/practice-groups.js'
import {position,positions} from '../adapters/puzzles/333/review/view-math.js'

export function editScramble(target,apply,group) {
  const content=modal.show('输入打乱')
  const text=el('textarea')
  text.rows=4;text.spellcheck=false;text.value=target?.scramble||''
  const warning=el('p','dialog-alert')
  const submit=()=>{
    try{apply(targetOf(group,text.value));modal.close()}
    catch(e){warning.textContent=e.message}
  }
  text.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();submit()}}
  content.append(field(puzzleOf(group).label+' 打乱公式',text),warning,row(btn('取消',()=>modal.close()),btn('应用打乱',submit,'primary')))
  text.focus();text.select()
}
export function importPanel(target,config,send,preset=null){
  const group=config.group
  const auto=visual({...group,imported:true}),native=auto&&classic(group)
  const saved=config.environmentCalibration
  const useCalibration=check('录像与标定时的机位和光线相同，使用已校验的色板',false)
  let file,url
  const movie=el('video','input-preview')
  const content=modal.show(config.mode==='blind'?'导入盲拧录像':'导入录像','import-panel',()=>{
    movie.pause();movie.removeAttribute('src');movie.load()
    releaseMovie(url)
  })
  movie.muted=true;movie.controls=true;movie.playsInline=true;movie.preload='metadata';movie.hidden=true
  const picker=el('input')
  picker.type='file';picker.accept='video/*,.mov,.mp4,.m4v,.webm,.mkv';picker.id='movieFile'
  const title=el('span','','选择本地视频或拖放到这里')
  const zone=el('div','take-file');zone.append(title,picker)
  const scramble=el('textarea');scramble.rows=2;scramble.id='importScramble';scramble.value=target?.scramble||''
  const model=select(['A','B','C'].map(m=>[m,m==='A'?'微调 A':'clean'+m]),config.model)
  const selected=()=>native&&saved?.model===model.value&&validProfile(saved.profile)
  model.onchange=()=>{
    useCalibration.hidden=!selected()
    if(!selected())useCalibration.firstChild.checked=false
  }
  model.onchange()
  const locator=select([['auto','自动跟踪'],['focus','小目标跟踪']],config.locator||'auto')
  const side=select(Object.entries(positions),position(config.cameraSide))
  side.id='importSide'
  const paired=el('div','pair-fields')
  paired.append(field('感知模型',model),field('取景方法',locator))
  const clock=el('div','pair-fields')
  const createTime=(label,id)=>{
    const input=el('input')
    input.type='number';input.id=id;input.min='0';input.step='.001';input.placeholder='自动'
    const block=el('div')
    block.append(field(label,input),btn('取当前画面',()=>{input.value=movie.currentTime.toFixed(3)},'link'))
    clock.append(block)
    return input
  }
  const start=createTime('起表位置（秒）','importStart'),end=createTime('停表位置（秒）','importEnd')
  const warning=el('p','dialog-alert')
  movie.onerror=()=>{
    if(movie.hasAttribute('src'))warning.textContent=native?
      '浏览器无法直接预览。可以先点「本地解算」，兼容版支持常见 HEVC 和 FFV1 录像。':'浏览器无法直接预览，请检查视频格式或改用 H.264 MP4。'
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
  const submit=btn(auto?'本地解算':'保存录像',async()=>{
    try{
      if(!file)throw Error('请先选择一段录像')
      const target=targetOf(group,scramble.value)
      const estimated=!start.value&&!end.value
      const a=Number(start.value),b=Number(end.value)
      if(!native&&estimated&&!(Number.isFinite(movie.duration)&&movie.duration>0))
        throw Error('请等待读取录像时长，或手动填写起停秒数')
      if(!estimated&&(!start.value||!end.value||a<0||!(b>a)||!Number.isFinite(b)||b>movie.duration+.2))
        throw Error('请填写有效的起停秒数，或全部留空自动估时')
      submit.disabled=true
      await send({groupId:group.id,file,target,estimated,start:a,duration:estimated?(native?0:movie.duration*1000):(b-a)*1000,
        options:{model:model.value,locator:locator.value,cameraSide:side.value,
          ...(selected()&&useCalibration.firstChild.checked?{environment:saved.profile}:{})}})
    }catch(e){warning.textContent=e.message;submit.disabled=false}
  },'primary')
  submit.id='submitVideo'
  const preview=el('div','import-view'),options=el('div','import-options')
  preview.append(zone,movie)
  options.append(field(config.mode==='blind'?'打乱公式 · 白顶绿前':'打乱公式 · 请与录像初态一致',scramble),paired,field('相机位置 · 以选手为准',side),clock,
    note(!native?(auto?'使用本机复盘模块。':'仅保存录像。')+'未标记起停时按录像全长估时，不计入平均。':config.mode==='blind'?'记忆时间从起表开始，含记忆一起计时。留空按录像全长估计，不计入平均。':'起停位置可留空。未标记时按识别到的首末动作估时，不计入训练平均。原文件保持不变。'),
    warning,row(btn('取消',()=>modal.close()),submit))
  if(!native){
    paired.remove()
    side.closest('label').remove()
    start.placeholder=end.placeholder='按录像全长'
  }
  content.append(preview,options)
  if(native&&saved)paired.after(useCalibration)
}

export function settingsPanel({store,engine,camera,group,processor,onChange,demo}){
  const box=modal.show('训练设置')
  const cfg=store.cfg
  const providers=[['auto','自动选择'],...catalog.compute.map(p=>[p.id,p.label])]
  const provider=select(providers,providers.some(([v])=>v===cfg.provider)?cfg.provider:'auto')
  provider.id='computeProvider'
  const net=select([['A','微调 A'],['B','cleanB'],['C','cleanC']],cfg.model)
  const locator=select([['auto','自动跟踪'],['focus','小目标跟踪']],cfg.locator||'auto')
  const compute=el('div','pair-fields')
  compute.append(field('感知模型',net),field('取景方法',locator))
  const side=select(Object.entries(positions),position(cfg.cameraSide))
  const style=select([['Rw',"Rw · Rw' · Rw2"],['r',"r · r' · r2"]],cfg.wideNotation==='r'?'r':'Rw')
  side.id='defaultSide';style.id='defaultWide'
  const view=el('div','pair-fields')
  view.append(field('相机位置 · 以选手为准',side),field('双层记法',style))
  const live=check('录像时同步识别，停表后搜索',cfg.live)
  const save=check('保留录像，支持回放和重算',cfg.record)
  save.querySelector('input').disabled=!!store.temporary
  const display=check('相机预览叠加格心',cfg.showPoints)
  const native=hasClassic()&&classic(group)
  const description=native?(engine.error||engine.reason||'相机和录像仅在本机处理。关闭同步识别后，在停表时从原片开始解算。'):
    decoderFor(group)?.label||'当前项目未加载自动识别模型。可以计时、保存录像并查看本地成绩。'
  const status=note(description)
  const compat=btn('导出设备信息',()=>{
    const data=JSON.stringify(compatibility(camera,engine),null,2)
    saveFile(new Blob([data],{type:'application/json'}),'GodsEYE-device.json')
  },'link')
  compat.id='exportDevice'
  const info=el('details','device-details')
  info.append(el('summary','',platform.label+' · 兼容性信息'),
    note('用于报告相机和电脑适配问题。仅含适配模块、浏览器能力、相机规格与帧率，不含设备名称、标识、成绩或图像。'),compat)

  const fail=el('p','dialog-alert')
  const manage=btn('第三方许可',()=>saveFile(new Blob([globalThis.GE_NOTICES],{type:'text/plain'}),'GodsEye-LICENSES.txt'),'link')
  if(native||decoderFor(group))box.append(field('计算设备',provider))
  if(native)box.append(compute,view,live)
  box.append(save)
  if(native)box.append(display)
  box.append(status,info,fail)
  box.append(row(manage,...(classic(group)?[btn('体验模型复盘',demo,'link')]:[]),btn('保存设置',async()=>{
    if((processor.busy||processor.live)&&provider.value!==cfg.provider){fail.textContent='后台正在解算，请在完成后切换计算设备。';return}
    const reset=provider.value!==cfg.provider
    await store.configure({cameraSide:side.value,wideNotation:style.value,
      live:live.querySelector('input').checked,record:save.querySelector('input').checked,
      showPoints:display.querySelector('input').checked,model:net.value,locator:locator.value,provider:provider.value})
    if(reset)processor.reset()
    onChange(false)
    modal.close()
  },'primary')))
}
export function storagePanel(store,records,refresh){
  const content=modal.show('本地存储 · 全部分组')
  const used=records.reduce((s,r)=>s+storedBytes(r),0)
  const meter=el('progress','loader')
  meter.max=store.cfg.limit*1024**3;meter.value=used
  const cap=el('input')
  cap.type='number';cap.value=String(store.cfg.limit);cap.min='.01';cap.max='2048';cap.step='.01';cap.id='storageLimit'
  const msg=note('')
  const exportResults=async()=>{
    const latest=await store.read()
    if(latest.some(r=>['working','queued','pending'].includes(r.analysis))){
      msg.textContent='有成绩仍在解算，请等计算完成后再导出完整备份。';return
    }
    saveFile(new Blob([JSON.stringify({version:1,groups:await store.listGroups(),records:latest.map(({perception,...r})=>r)})],{type:'application/json'}),
      'GodsEye-'+new Date().toISOString().slice(0,10)+'.json')
  }
  if(store.temporary){
    content.append(note('浏览器禁用了本地存储。这个窗口只暂存成绩和手序，刷新前请导出。'),msg,row(btn('导出成绩和手序',exportResults)))
    return
  }
  const restore=el('input')
  restore.type='file';restore.accept='.json,application/json';restore.id='restoreResults';restore.hidden=true
  const open=btn('恢复成绩',()=>restore.click(),'link')
  restore.onchange=async()=>{
    const file=restore.files[0],rev=modal.revision
    if(!file)return
    open.disabled=true;msg.textContent='正在逐条核对打乱、手序和末态…'
    try{
      const {groups,rows}=await parseArchive(await file.text())
      const saved=await store.savedGroups(),current=saved??defaultGroups()
      const newGroups=groups.filter(g=>!current.some(x=>x.id===g.id)).length
      const ids=new Set((await store.read()).map(r=>r.record_id))
      const add=rows.filter(r=>!ids.has(r.record_id))
      if(modal.revision!==rev)return
      // 全新浏览器也能恢复只改过默认分组名称、还没开始计时的备份。
      const initialNames=!saved&&!ids.size&&current.some(g=>groups.find(h=>h.id===g.id)?.name!==g.name)
      const namesNote=initialNames?'同时恢复默认分组名称。':''
      if(!add.length&&!newGroups&&!initialNames){msg.textContent='这些分组和成绩都已存在，未做更改。';return}
      if(!confirm('将新增 '+newGroups+' 个分组、'+add.length+' 把成绩，其中 '+add.filter(r=>r.result?.ok).length+' 把带手序。跳过 '+(rows.length-add.length)+' 条重复记录。'+namesNote+'备份不含录像，现有记录保持不变。确认恢复？')){
        msg.textContent='已取消恢复。';return
      }
      const count=await store.merge(rows,groups)
      await refresh()
      if(modal.revision===rev){modal.close();toast(namesNote+'已新增 '+newGroups+' 个分组、'+count+' 把成绩')}
    }catch(e){msg.textContent=e.message}
    finally{restore.value='';open.disabled=false}
  }
  content.append(el('h3','',records.filter(r=>r.bytes).length+' 段录像 · 含感知数据 '+space(used)),meter,
    field('录像上限（GiB）',cap),
    note('达到上限时从最早的录像开始清理，保留成绩和手序。上限还受浏览器可用空间限制。'),
    note('备份包含全部练习分组、成绩与手序，不含录像。数据保存在此浏览器的当前地址。更换浏览器或打开地址，可能看到不同的记录。清除站点数据前请导出。'),
    restore,msg,row(btn('导出成绩和手序',exportResults),open,btn('应用上限',async()=>{
      const limit=Number(cap.value)
      if(!Number.isFinite(limit)||limit<.01||limit>2048){msg.textContent='允许范围为 0.01 到 2048 GiB';return}
      if(used>limit*1024**3&&!confirm('新上限会立即删除最早的录像，成绩和手序保留。确认继续？'))return
      await store.configure({limit});await refresh();modal.close()
    },'primary')))
}

// 确认只对应当前展示的清单，关闭后未完成的预览不得再弹出。
export async function deleteGroupPanel(preview,remove){
  const root=modal.show('删除分组？','group-editor group-delete')
  const rev=modal.revision
  root.append(note('正在核对成绩和录像…'))
  let plan
  try{plan=await preview()}catch(e){
    if(modal.revision===rev){modal.close();toast(e.message)}
    return
  }
  if(modal.revision!==rev)return
  const {group,ids,videos,next}=plan
  const summary=el('div','group-summary')
  summary.append(el('strong','',group.name),el('span','',puzzleOf(group).label+' · '+practiceModes[group.mode]))
  const count=el('p','group-impact')
  count.id='groupDeleteCount'
  count.append('将永久删除该组的 ',el('strong','',ids.length+' 把成绩'),'、全部复盘和 ',
    el('strong','',videos.length+' 段录像'),'。此操作无法撤销。')
  const after=note((next.id?'删除后将切换到':'这是该模式的最后一组，删除后将新建空分组')+'「'+next.name+'」。')
  const cancel=btn('取消',()=>modal.close())
  const confirm=btn('永久删除',async()=>{
    if(confirm.disabled||modal.revision!==rev)return
    confirm.disabled=cancel.disabled=true
    confirm.textContent='正在删除…'
    try{
      await remove(plan)
      if(modal.revision===rev)modal.close()
      toast('已删除「'+group.name+'」及其全部成绩、复盘和录像')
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
  const root=modal.show(create?'新建练习分组':'重命名分组','group-editor')
  const name=el('input')
  name.id='groupName';name.type='text';name.placeholder='例如  赛前热身';name.autocomplete='off'
  name.value=create?'':group.name
  const project=select(puzzles.map(p=>[p.id,p.label]),puzzleId(group))
  project.id='groupPuzzle'
  const mode=select([],group.mode)
  mode.id='groupMode'
  const help=note('')
  function matchMode(){
    const p=puzzleOf({puzzleId:project.value})
    const preferred=mode.value||group.mode
    mode.replaceChildren(...p.modes.map(m=>new Option(practiceModes[m],m)))
    mode.value=p.modes.includes(preferred)?preferred:p.modes[0]
    mode.disabled=p.modes.length===1
    const auto=visual({puzzleId:p.id,mode:mode.value})
    const tip=mode.value==='smart'?'支持 GAN 智能魔方。':auto?'支持本机自动复盘。':
      p.id==='333'?'当前构建提供计时和录像。':'提供计时、录像和手动复盘。暂未安装自动识别。'
    help.replaceChildren(tip,el('br'),'创建后，项目和训练模式固定。')
  }
  project.onchange=mode.onchange=matchMode
  matchMode()
  const warning=el('p','','')
  warning.id='groupWarning';warning.setAttribute('role','alert')
  const rev=modal.revision
  const submit=btn(create?'创建并切换':'保存',async()=>{
    if(submit.disabled)return
    submit.disabled=true
    try{
      const item={id:create?crypto.randomUUID():group.id,name:cleanName(name.value),mode:create?mode.value:group.mode,puzzleId:create?project.value:puzzleId(group)}
      const ok=await save(item,create)
      if(ok&&rev===modal.revision)modal.close()
    }catch(e){
      warning.textContent=e.message;name.select()
    }finally{submit.disabled=false}
  },'primary')
  submit.id='saveGroup'
  name.oninput=()=>{warning.textContent=''}
  name.onkeydown=e=>{
    if(e.key==='Enter'&&!e.isComposing){e.preventDefault();submit.click()}
  }
  root.append(field('分组名称',name))
  if(create){
    const fields=el('div','pair-fields')
    fields.append(field('练习项目',project),field('训练模式',mode))
    root.append(fields,help)
  }
  else{
    const fixed=el('div','fixed-mode')
    fixed.append(el('span','',puzzleOf(group).label+' · 训练模式'),el('strong','',practiceModes[group.mode]))
    root.append(fixed)
  }
  root.append(warning,row(btn('取消',()=>modal.close(),'light'),submit))
  name.focus();name.select()
}
