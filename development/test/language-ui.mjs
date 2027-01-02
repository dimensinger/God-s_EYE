// 把每个页面、每个弹窗打开一遍。中文与抽取前的记录逐条比对，英文不得剩下中文字，两种语言都检查排版。
// 用法 node test/language-ui.mjs zh|en|switch [网页]。GE_SHOTS=目录 时截图，GE_RECORD=文件 时改为记录基准。
import {run,pause} from './edge.mjs'
import {rows,video,groups,bigGroup,cases} from './fixtures/language-rows.mjs'
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {join} from 'node:path'
import assert from 'node:assert/strict'

const [mode='en',target='dist/GodsEYE-community.html']=process.argv.slice(2)
const shots=process.env.GE_SHOTS,record=process.env.GE_RECORD
if(shots)mkdirSync(shots,{recursive:true})
const chinese=/[\u3000-\u303f\u3400-\u9fff\uff00-\uffef]/
// 用户自己起的名字在任何语言下都原样显示。
const own=['大阶训练','旧模块']

function collect(){
  const out=[]
  const add=s=>{s=s?.replace(/\s+/g,' ').trim();if(s)out.push(s)}
  const modal=[...document.querySelectorAll('dialog[open]')].at(-1)
  const walk=node=>{
    if(node.nodeType===3){add(node.data);return}
    if(node.nodeType!==1||['SCRIPT','STYLE'].includes(node.tagName)||['language','formula','digits'].includes(node.id)||node.classList.contains('review-scramble'))return
    if(node.hidden||node.tagName!=='OPTION'&&node.tagName!=='OPTGROUP'&&node.checkVisibility&&!node.checkVisibility())return
    for(const name of ['title','aria-label','placeholder','aria-valuetext','aria-description','label','alt'])add(node.getAttribute(name))
    if(node.matches('textarea'))return
    if(node.matches('input[type=text]'))add(node.value)
    node.childNodes.forEach(walk)
  }
  walk(modal||document.body)
  const toast=document.querySelector('#toast')
  if(modal&&!toast.hidden&&!modal.contains(toast))walk(toast)
  return [...new Set(out)]
}
// 撑破、截断、折行的按钮，以及超出窗口的内容。
function layout(){
  const bad=[],modal=[...document.querySelectorAll('dialog[open]')].at(-1),root=modal||document.body
  if(document.documentElement.scrollWidth>innerWidth+1)bad.push('page wider than window '+document.documentElement.scrollWidth)
  if(modal&&modal.scrollWidth>modal.clientWidth+1)bad.push('dialog scrolls sideways')
  for(const n of root.querySelectorAll('button,label,h2,h3,.badge,.ordinal,.stat span,kbd,#trainingMode,#count,#phase,#hint span,.labels span,.view-flag,.phase-row>span,.bld-cols span')){
    const r=n.getBoundingClientRect()
    if(!r.width||!n.checkVisibility()||n.matches('.score,.phase-row,.bld-jump,.setup-end,.camera-runs *,label:has(>input[type=range]),.ll-pane h2'))continue
    const text=(n.id?'#'+n.id+' ':'')+n.innerText.replace(/\s+/g,' ').slice(0,50)
    if(n.scrollWidth>n.clientWidth+1&&n.clientWidth)bad.push('overflow · '+text)
    if(r.right>innerWidth+1&&!n.closest('.camera-runs,.moves'))bad.push('off screen · '+text)
    const line=parseFloat(getComputedStyle(n).lineHeight)||20
    if(n.matches('button:not(.direct-camera,.legend-item,.bld-memo,.ll-pin,.diagram,.link),.badge,.stat span,h2,.labels span')&&!n.children.length&&r.height>line*1.9+16)bad.push('wraps · '+text)
  }
  // 同一行里的按钮不应互相重叠。
  const buttons=[...root.querySelectorAll('.bar button,.ledger-title>*,.ledger-foot>*,.record-tools>*,.actions>*,.dialog-head>*')].filter(b=>b.checkVisibility()&&b.offsetWidth)
  buttons.forEach((a,i)=>{
    const b=buttons[i+1]
    if(!b||a.parentNode!==b.parentNode)return
    const p=a.getBoundingClientRect(),q=b.getBoundingClientRect()
    if(p.right>q.left+1&&p.left<q.right&&p.bottom>q.top+1&&p.top<q.bottom-1)bad.push('overlap · '+a.innerText+' / '+b.innerText)
  })
  return [...new Set(bad)]
}

await run(target,async page=>{
  page.setDefaultTimeout(20000)
  const found={},issues=[],asked=[]
  let step='',accept=false
  page.on('dialog',d=>{asked.push(d.message());accept?d.accept():d.dismiss()})
  const wait=(sel,opts={visible:true})=>page.waitForSelector(sel,opts)
  const click=async(sel,n=0)=>{
    assert(await page.evaluate((s,n)=>{const e=document.querySelectorAll(s)[n];e?.click();return !!e},sel,n),step+' 找不到 '+sel)
  }
  const fill=(sel,v)=>page.$eval(sel,(e,v)=>{e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}));e.dispatchEvent(new Event('change',{bubbles:true}))},v)
  const closeAll=async()=>{
    await page.evaluate(()=>{document.querySelector('.export-dialog .icon')?.click();if(document.querySelector('#dialog').open)document.querySelector('#dismiss').click()})
    await wait('#dialog:not([open])',{})
    await page.evaluate(()=>{document.querySelector('#toast').hidden=true})
  }
  const pick=async id=>{
    await page.select('#practiceGroup',id)
    await page.waitForFunction(id=>document.querySelector('#practiceGroup:enabled')?.value===id,{},id)
  }
  const look=async(name,{picture=true}={})=>{
    step=name
    await pause(70)
    // 计时、相机帧率和随机打乱每次不同，这些页面只比文字，其余页面连数字一起比。
    const loose=/^(main|timer|batch|stats|camera|track|storage)/.test(name)
    const texts=[...await page.evaluate(collect),...asked.splice(0)]
    found[name]=[...new Set(loose?texts.map(s=>s.replace(/\d+/g,'0')):texts)]
    if(record||!picture)return
    for(const [w,h] of [[1420,930],[390,844]]){
      await page.setViewport({width:w,height:h})
      await pause(60)
      for(const s of await page.evaluate(layout))issues.push(w+' · '+name+' · '+s)
      if(shots)await page.screenshot({path:join(shots,name+'-'+mode+'-'+w+'.png')})
    }
    await page.setViewport({width:1420,height:930})
    await pause(40)
  }
  const ready=async()=>{
    await wait('#practiceGroup:enabled')
    if(await page.evaluate(()=>GE_BUILD.classic&&document.body.dataset.practice!=='smart'))await wait('#engineStatus[data-state=ready]',{timeout:45000})
  }
  const seed=async()=>{
    await ready()
    await page.evaluate(async({rows,video,groups})=>{
      const q=r=>new Promise((yes,no)=>{r.onsuccess=()=>yes(r.result);r.onerror=()=>no(r.error)})
      const db=await q(indexedDB.open('GodsEYE.modular.v1'))
      const tx=db.transaction(['rows','settings','media'],'readwrite')
      for(const r of rows)tx.objectStore('rows').put(r)
      for(const id of video)tx.objectStore('media').put(new Blob(['not video'],{type:'video/mp4'}),id)
      tx.objectStore('settings').put(groups,'practiceGroups')
      tx.objectStore('settings').put({mode:'standard',activeGroup:'standard',limit:20},'cfg')
      await new Promise(ok=>tx.oncomplete=ok);db.close()
    },{rows,video,groups})
    await page.reload();await ready()
    await page.waitForFunction(()=>document.querySelectorAll('.score').length>10)
  }
  const stored=()=>page.evaluate(async()=>{
    const q=r=>new Promise((yes,no)=>{r.onsuccess=()=>yes(r.result);r.onerror=()=>no(r.error)})
    const db=await q(indexedDB.open('GodsEYE.modular.v1')),tx=db.transaction(['rows','settings'])
    const all=await Promise.all([q(tx.objectStore('rows').getAll()),q(tx.objectStore('settings').get('practiceGroups'))]);db.close()
    return JSON.stringify(all)
  })
  // 打乱固定，保证两次运行遇到同一组提示。
  await page.evaluateOnNewDocument(()=>{let n=7;Math.random=()=>(n=(n*16807)%2147483647)/2147483647})
  // 发行版不带案例，注入一条合成案例。
  await page.evaluateOnNewDocument(list=>Object.defineProperty(globalThis,'GE_CASES',{get:()=>list,set(){}}),cases)
  if(mode==='switch'){await switching();return}
  if(mode!=='zh'||!record)await page.evaluate(code=>localStorage.setItem('godseye.modular.language',code),mode)
  await page.reload()
  await seed()
  const before=await stored()

  await look('main')
  if(!record){
    for(const w of [360,820,1000]){
      await page.setViewport({width:w,height:800});await pause(60)
      for(const s of await page.evaluate(layout))issues.push(w+' · main · '+s)
    }
    await page.setViewport({width:1420,height:930})
  }
  await click('#more').catch(()=>{})
  await pick('blind');await look('main-blind')
  await pick('smart');await look('main-smart')
  // Keep the headless browser in the device picker state without touching the host Bluetooth adapter.
  await page.evaluate(()=>Object.defineProperty(navigator,'bluetooth',{value:{requestDevice:()=>new Promise(()=>{})}}))
  await click('#connectGan');await pause(200);await look('smart-error',{picture:false})
  await pick(bigGroup.id);await look('main-444')
  await pick('standard')
  await page.select('#filter','today');await look('main-empty')
  await page.select('#filter','all')

  // 计时各阶段。起停之间的提示逐一读取。
  const space=()=>page.keyboard.press('Space')
  await page.keyboard.down('Space');await look('timer-armed',{picture:false});await page.keyboard.up('Space')
  await look('timer-inspection')
  await space();await look('timer-running')
  await page.evaluate(()=>{window.confirm=()=>false})
  await space();await page.waitForFunction(()=>document.body.dataset.phase==='idle')
  await pause(500);await look('timer-stopped',{picture:false})

  // 批量导出
  await click('#batchSelect');await look('batch-empty')
  await click('#batchAll');await look('batch-selected')
  await click('#batchZip');await wait('#buildZip');await look('batch-dialog')
  await closeAll();await click('#batchCancel')

  // 数据分析
  await click('#openAnalysis');await look('stats')
  await click('#stageGroup button',1);await page.select('#averageMethod','mean')
  await page.focus('#totalChart');await page.keyboard.press('ArrowLeft')
  await page.$eval('.analysis-help',d=>{d.open=true});await look('stats-pairs')
  await fill('#windowN','2');await page.select('#averageMethod','ao');await look('stats-small',{picture:false})
  await fill('#windowN','1');await look('stats-one',{picture:false})
  await page.$eval('#windowN',e=>{e.value='0';e.dispatchEvent(new Event('input'))});await look('stats-invalid')
  await fill('#windowN','500');await look('stats-short')
  await page.select('#analysisFilter','import');await look('stats-none')
  await page.select('#analysisFilter','all');await fill('#windowN','5')
  await click('#backTimer')

  // 固定弹窗
  await click('#diagram');await look('net');await closeAll()
  await click('#paste');await fill('#content textarea','R9');await click('#content .primary');await look('enter-scramble');await closeAll()
  await click('#importVideo');await click('#submitVideo');await look('import')
  const file=await page.$('#movieFile')
  await file.uploadFile('src/logo.png');await page.waitForFunction(()=>!!document.querySelector('.input-preview')?.error)
  await fill('#importStart','5');await click('#submitVideo');await look('import-error');await closeAll()
  await click('#settings');await page.$eval('.device-details',d=>{d.open=true});await look('settings');await closeAll()
  await click('#storage');await look('storage')
  await fill('#storageLimit','0');await click('#content .primary');await look('storage-range',{picture:false})
  await fill('#storageLimit','.01');await closeAll()
  await click('#newGroup');await look('session-new')
  await page.select('#groupMode','smart');await look('session-new-smart',{picture:false})
  await page.select('#groupPuzzle','444');await click('#saveGroup');await look('session-new-444',{picture:false})
  await closeAll()
  await page.select('#practiceGroup','@rename');await look('session-rename');await closeAll()
  await page.select('#practiceGroup','@delete');await wait('#deleteGroup');await look('session-delete');await closeAll()
  await pick(bigGroup.id)
  await page.select('#practiceGroup','@delete');await wait('#deleteGroup');await look('session-delete-444',{picture:false});await closeAll()
  await click('#importVideo');await look('import-444',{picture:false});await closeAll()
  await click('#settings');await look('settings-444',{picture:false});await closeAll()
  for(const i of [0,1]){
    await click('.score',i);await wait('.project-replay');await look('detail-444-'+i,{picture:!!i})
    if(i){await click('#projectNext');await look('detail-444-step',{picture:false})}
    await page.$eval('.project-entry',d=>{d.open=true});await fill('#manualMoves','U');await click('#saveManual');await look('detail-444-error-'+i,{picture:false})
    await closeAll()
  }

  // 每一把成绩的详情
  await pick('standard')
  await page.waitForFunction(()=>document.querySelectorAll('.score').length>10)
  const numbers=await page.$$eval('.score .ordinal',list=>list.map(e=>parseInt(e.firstChild.data)))
  for(const [i,num] of numbers.entries()){
    if(num>19)continue
    await click('.score',i);await wait('#dialog[open]')
    if(video.length&&[11,15,18,19].includes(num))await pause(250)
    await page.$$eval('#content details',list=>list.forEach(d=>{d.open=true}))
    const picture=[1,2,5,7,9,11,17,18].includes(num)
    if(num===1){
      await page.evaluate(()=>[...document.querySelectorAll('.model-tabs .mode button')].at(-1)?.click())
      await click('.model-switch')
      for(let k=0;k<4;k++)await page.keyboard.press('ArrowRight')
    }
    await look('detail-'+num,{picture})
    if(num===1){
      // 逐步走完，读到每个分段名和每一步的说明。
      for(let k=0;k<32;k++)await page.keyboard.press('ArrowRight')
      await look('detail-1-end',{picture:false})
      await click('.ll-compare');await wait('.ll-dialog');await pause(300);await look('pro')
      await click('.ll-close')
      await click('.replay-actions #exportModel');await wait('.export-dialog');await look('export')
      await page.evaluate(()=>document.querySelector('.export-dialog .icon').click())
    }
    if(num===5){
      await click('#viewMode button',1);await pause(250);await look('detail-5-original',{picture:false})
      await click('#viewMode button',0);await wait('#reviewSide')
      await click('.replay-actions #exportModel');await wait('.export-dialog');await look('export-camera')
      await page.evaluate(()=>document.querySelector('.export-dialog .icon').click())
    }
    await closeAll()
  }
  await click('#demo').catch(()=>{});await wait('#dialog[open]');await look('demo');await closeAll()

  // 盲拧
  await pick('blind')
  for(const i of [0,1,2]){
    await click('.score',i);await wait('#dialog[open]')
    await page.evaluate(()=>[...document.querySelectorAll('.model-tabs .mode button')].at(-1)?.click())
    await look('blind-detail-'+i,{picture:i<2});await closeAll()
  }
  await click('#blindSample');await wait('#switchBlindDemo');await look('blind-demo',{picture:false})
  await click('#switchBlindDemo');await pause(200);await look('blind-demo-dnf',{picture:false});await closeAll()
  await click('#blindSettings');await wait('#bldTop');await look('blind-settings')
  await page.select('#bldLetterPlan','chichu');await look('blind-chichu')
  await click('.bld-code-header .mode button',1);await fill('.bld-cell input','??');await look('blind-invalid',{picture:false})
  await fill('.bld-cell input','B');await look('blind-duplicate',{picture:false});await closeAll()
  await click('#importVideo');await look('import-blind',{picture:false});await closeAll()

  // 智能魔方成绩
  await pick('smart')
  for(const i of [0,1]){await click('.score',i);await wait('#dialog[open]');await look('smart-detail-'+i,{picture:false});await closeAll()}
  await pick('standard')

  // 相机
  await click('#usb');await wait('#cameraList');await pause(200);await look('camera-choose')
  await click('#connectUSB');await wait('.camera-view');await pause(1300)
  await page.$eval('.camera-diagnostics',d=>{d.open=true});await look('camera')
  await click('.camera-diagnostics .actions button',1);await look('camera-delay',{picture:false})
  await click('.optical-panel .actions button',0)
  await click('.camera-diagnostics>.actions button',2).catch(()=>{});await look('camera-points',{picture:false})
  await click('.camera-diagnostics>.actions button',0);await pause(1300);await look('camera-testing',{picture:false})
  await click('.camera-diagnostics>.actions button',0);await pause(300);await look('camera-tested',{picture:false})
  await closeAll();await look('main-camera')
  if(await page.$eval('#track',e=>!e.hidden)){await click('#track');await look('track',{picture:false});await click('#track')}
  await space();await pause(250);await look('timer-recording',{picture:false})
  await page.keyboard.press('Escape')
  const after=await stored()

  const words=Object.values(found).flat().length
  if(record){writeFileSync(record,JSON.stringify(found,null,1)+'\n');console.log('recorded',Object.keys(found).length,'views',words,'texts');return}
  if(mode==='zh'){
    const old=JSON.parse(readFileSync('test/fixtures/language-zh.json','utf8'))
    const profile=await page.evaluate(()=>GE_BUILD.classic)?'full':'community'
    const base=old[profile],wrong=[]
    assert.deepEqual(Object.keys(found),Object.keys(base))
    for(const [name,texts] of Object.entries(base)){
      const lost=texts.filter(s=>!found[name].includes(s)),extra=found[name].filter(s=>!texts.includes(s))
      if(lost.length||extra.length)wrong.push({name,lost,extra})
    }
    if(wrong.length)console.log(JSON.stringify(wrong,null,1).slice(0,6000))
    assert.equal(wrong.length,0,'中文界面与抽取前不一致')
  }else{
    const left=Object.entries(found).flatMap(([name,texts])=>texts.filter(s=>chinese.test(own.reduce((t,o)=>t.replaceAll(o,''),s))).map(s=>name+' · '+s))
    assert.deepEqual(left,[],'英文界面残留中文')
    // 数据里的中文圈写法也要换成英文圈的。
    const local=/\bX{1,3}C\b|\d×\d|GodsEYE\b|cleanB|F2L \d · (RF|RB|LB|LF)|pair (RF|RB|LB|LF)|(RF|RB|LB|LF) solved with/
    assert.deepEqual(Object.entries(found).flatMap(([name,texts])=>texts.filter(s=>local.test(s)).map(s=>name+' · '+s)),[])
  }
  // 打开一遍页面不应改动原有成绩与分组。
  const [oldRows,oldGroups]=JSON.parse(before),[newRows,newGroups]=JSON.parse(after)
  assert.deepEqual(newGroups,oldGroups)
  for(const r of oldRows){
    const now=newRows.find(x=>x.record_id===r.record_id),strip=({absoluteView,videoHealth,...x})=>x
    assert.deepEqual(strip(now),strip(r))
  }
  if(issues.length)console.log([...new Set(issues)].join('\n'))
  assert.equal(issues.length,0,'排版有问题')
  console.log('PASS',mode,Object.keys(found).length,'views',words,'texts, no layout problems at 1420 and 390')

  async function switching(){
    const heading=()=>page.$eval('#ledgerTitle',e=>e.textContent)
    const saved=()=>page.evaluate(()=>localStorage.getItem('godseye.modular.language'))
    const choose=async code=>{await click('#language button[lang='+code+']');await pause(30)}
    // 第一次打开跟随浏览器语言，没有合适的语言时用英文。
    for(const [languages,expected] of [[['zh-TW','en'],'zh-CN'],[['en-GB'],'en-US'],[['fr-FR','zh-CN'],'zh-CN'],[['ja-JP'],'en-US']]){
      const other=await page.browser().createBrowserContext(),fresh=await other.newPage()
      await fresh.evaluateOnNewDocument(list=>{
        Object.defineProperty(navigator,'languages',{get:()=>list});Object.defineProperty(navigator,'language',{get:()=>list[0]})
      },languages)
      await fresh.goto(page.url());await fresh.waitForSelector('#practiceGroup:enabled')
      assert.equal(await fresh.evaluate(()=>document.documentElement.lang),expected,languages.join())
      assert.equal(await fresh.evaluate(()=>localStorage.getItem('godseye.modular.language')),null)
      await other.close()
    }
    await page.evaluate(()=>localStorage.setItem('godseye.modular.language','zh'));await page.reload()
    await seed()
    const before=await stored()
    // 筛选、勾选、列表位置在切换后保留。
    await click('#batchSelect');await click('.score',2);await click('.score',4)
    await page.$eval('#history',e=>{e.scrollTop=120})
    const formula=await page.$eval('#formula',e=>e.textContent)
    await choose('en')
    assert.equal(await page.$eval('#batchCount',e=>e.textContent),'2 selected')
    assert.equal(await page.$eval('#history',e=>e.scrollTop),120)
    assert.equal(await page.$eval('#formula',e=>e.textContent),formula)
    assert.equal(await page.$eval('#practiceGroup option:checked',e=>e.textContent),'Daily practice')
    await click('#batchCancel')
    // 数据分析页停在同一把。
    await click('#openAnalysis');await page.focus('#totalChart');await page.keyboard.press('ArrowLeft')
    const range=await page.$eval('#rangeLabel',e=>e.textContent.match(/\d+/g))
    await choose('zh')
    assert.deepEqual(await page.$eval('#rangeLabel',e=>e.textContent.match(/\d+/g)),range)
    assert.match(await page.$eval('#rangeLabel',e=>e.textContent),/^第/)
    await click('#backTimer')
    // 观察和计时都不中断，起表时刻不变，停表得到完整时长。
    await page.keyboard.press('Space');await pause(300)
    await choose('en')
    assert.equal(await page.$eval('body',e=>e.dataset.phase),'inspection')
    assert.match(await page.$eval('#phase',e=>e.textContent),/Inspection/)
    await page.keyboard.press('Space')
    const start=Date.now()
    await pause(400);await choose('zh');await pause(300);await choose('en');await pause(300)
    assert.equal(await page.$eval('body',e=>e.dataset.phase),'running')
    assert.equal(await page.$eval('#phase',e=>e.textContent),'Solving')
    await page.keyboard.press('Space');const spent=Date.now()-start
    await page.waitForFunction(()=>document.querySelector('.score .ordinal').textContent==='20')
    const time=1000*await page.$eval('.score .value',e=>Number(e.textContent))
    assert(Math.abs(time-spent)<120&&time>950,time+' / '+spent)
    // 选择会记住，已有成绩与分组逐字未动。
    assert.equal(await saved(),'en')
    await page.reload();await ready()
    assert.equal(await heading(),'Times')
    const [oldRows,oldGroups]=JSON.parse(before),[newRows,newGroups]=JSON.parse(await stored())
    assert.deepEqual(newGroups,oldGroups)
    assert.deepEqual(newRows.filter(r=>oldRows.some(o=>o.record_id===r.record_id)),oldRows)
    // 英文界面下写入的说明仍是中文原句。
    assert.equal(newRows.length,oldRows.length+1)
    // 打开重命名后直接保存，不会把默认名改成英文。
    await page.select('#practiceGroup','@rename')
    assert.equal(await page.$eval('#groupName',e=>e.value),'Daily practice')
    await click('#saveGroup');await wait('#dialog:not([open])',{})
    assert.equal(JSON.parse(await stored())[1][0].name,'日常练习')
    await click('#newGroup');await fill('#groupName','daily practice');await click('#saveGroup');await pause(60)
    assert.match(await page.$eval('#groupWarning',e=>e.textContent),/already exists/)
    await closeAll()
    // 用户改过的名字在两种语言下都原样显示。
    await page.select('#practiceGroup','@rename');await fill('#groupName','赛前热身');await click('#saveGroup');await wait('#dialog:not([open])',{})
    for(const code of ['zh','en']){
      await choose(code)
      assert.equal(await page.$eval('#practiceGroup option:checked',e=>e.textContent),'赛前热身')
    }
    // 导出的文字跟随界面语言。
    await page.evaluate(()=>Object.defineProperty(navigator,'clipboard',{value:{writeText:async s=>{window.copied=s}}}))
    await pick('blind');await click('.score',1);await wait('#copyReplay');await click('#copyReplay');await pause(50)
    assert.match(await page.evaluate(()=>copied),/\/\/Edge 3-cycle · [\s\S]*\/\/partial recon$/)
    await closeAll()
    console.log('PASS first visit, live switching, timer kept',time+' ms','selection, stats, stored data, session names, copied text')
  }
},{language:null,args:['--force-prefers-reduced-motion']})
