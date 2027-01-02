import {run,pause} from './edge.mjs'
import assert from 'node:assert/strict'
import {parseArchive} from '../src/storage/archive.js'
import {SessionLedger} from '../src/storage/ledger.js'
import {defaultGroups,editGroups,mergeGroups} from '../src/storage/practice-groups.js'
const id=crypto.randomUUID(),item={id,name:'练习 A',mode:'standard'}
const groups=editGroups(defaultGroups(),item,true)
assert.throws(()=>editGroups(groups,{...item,mode:'blind'},false),/不能更改/)
assert.throws(()=>editGroups(groups,{...item,name:'盲拧练习'},false),/同名/)
assert.throws(()=>mergeGroups(groups,[...defaultGroups(),{...item,mode:'smart'}]),/模式不符/)
const tmp=new SessionLedger()
await tmp.saveGroup(item,true)
await assert.rejects(tmp.insert({record_id:'1',mode:'smart',groupId:id}),/模式不符/)
for(const groupId of [id,'standard']){
 const row=await tmp.insert({record_id:groupId,mode:'standard',groupId})
 assert.equal(row.num,1)
 await assert.rejects(tmp.update(groupId,{mode:'blind'}),/不能改写/)
}
await run('GodsEye-Wired-Blind.html',async(page,browser)=>{
 const ready=async p=>p.waitForSelector('#engineStatus[data-state=ready]',{timeout:35000})
 const text=sel=>page.$eval(sel,el=>el.textContent)
 const chosen=()=>page.$eval('#practiceGroup',e=>e.value)
 const ord=()=>page.$$eval('.ordinal',els=>els.map(e=>Number(e.firstChild.textContent)))
 const waitClose=()=>page.waitForSelector('#dialog:not([open])',{timeout:3200})
 const pick=async(id,p=page)=>{
   await p.select('#practiceGroup',id)
   await p.waitForFunction(id=>document.querySelector('#practiceGroup:enabled')?.value===id,{timeout:3500},id)
 }
 const make=async(name,mode,button=false)=>{
   if(button)await page.click('#newGroup')
   else await page.select('#practiceGroup','@new')
   await page.waitForSelector('#groupName',{visible:true})
   await page.type('#groupName',name)
   await page.select('#groupMode',mode)
   if(button)await page.screenshot({path:'assets/group-create.png'})
   await page.click('#saveGroup')
   await waitClose()
   assert.equal(await text('#practiceGroup option:checked'),name)
   assert.deepEqual(await ord(),[])
   return chosen()
 }
 const timing=async(blind=false)=>{
   const count=(await ord()).length
   await page.keyboard.press('Space')
   if(!blind){
     assert.equal(await page.$eval('body',e=>e.dataset.phase),'inspection')
     assert(await page.$eval('#practiceGroup',e=>e.disabled))
     await page.keyboard.press('Space')
   }
   assert.equal(await page.$eval('body',e=>e.dataset.phase),'running')
   assert(await page.$eval('#newGroup',e=>e.disabled))
   await pause(125)
   await page.keyboard.press('Space')
   await page.waitForFunction(n=>document.querySelectorAll('.score').length===n,{timeout:3000},count+1)
 }
 await ready(page)
 assert.equal(await page.$('select#trainingMode'),null)
 // 在一次性的浏览器配置里构造升级前交错编号、无 groupId 的旧记录。
 const legacy=await page.evaluate(async()=>{
   const q=r=>new Promise((ok,no)=>{r.onsuccess=()=>ok(r.result);r.onerror=()=>no(r.error)})
   const db=await q(indexedDB.open('GodsEYE.modular.v1'))
   if(await q(db.transaction('rows').objectStore('rows').count()))throw Error('test profile not empty')
   const tx=db.transaction(['rows','settings','media'],'readwrite')
   const rows=[]
   for(const num of [9,10,11,12,13,14]){
     const row={record_id:crypto.randomUUID(),mode:num===12?'smart':'standard',num,
       scramble:'R U',stopped_at:Date.now()-30000+num*500,duration_ms:num*1000,analysis:'none',bytes:0,media:'none'}
     rows.push(row);tx.objectStore('rows').put(row)
   }
   tx.objectStore('media').put(new Blob(['fixture']),rows[0].record_id)
   tx.objectStore('settings').put(15,'next')
   tx.objectStore('settings').put({mode:'standard'},'cfg')
   await new Promise((ok,no)=>{tx.oncomplete=ok;tx.onerror=no});db.close()
   return rows
 })
 const old=(await parseArchive(JSON.stringify({version:1,records:legacy}))).rows
 assert.deepEqual(old.map(r=>[r.groupId,r.groupNum]),legacy.map(r=>[r.mode,r.num]))
 await page.reload();await ready(page)
 assert.equal(await chosen(),'standard')
 assert.deepEqual(await ord(),[14,13,11,10,9])
 assert.equal(await text('#trainingMode'),'普通魔方')
 assert.equal(await text('#stats .stat:nth-child(3) b'),'11.33')
 await page.click('#openAnalysis')
 assert.match(await text('#analysisCount'),/^5 把计时/)
 await pick('smart')
 assert.match(await text('#analysisCount'),/^1 把计时/)
 assert.equal(await text('#trainingMode'),'智能魔方')
 assert.deepEqual(await ord(),[12])
 await page.click('#backTimer')
 await pick('standard')
 await page.screenshot({path:'assets/groups.png'})
 const a=await make('赛前热身','standard',true)
 await timing()
 assert.deepEqual(await ord(),[1])
 assert.equal(await text('#stats .stat:nth-child(3) b'),'—')
 const b=await make('比赛模拟','standard')
 await timing()
 assert.deepEqual(await ord(),[1])
 await pick(a);await timing()
 assert.deepEqual(await ord(),[2,1])
 await page.select('#filter','import');assert.deepEqual(await ord(),[])
 await pick(b);assert.deepEqual(await ord(),[1])
 await page.select('#practiceGroup','@rename')
 assert.equal(await page.$('#groupMode'),null)
 assert.equal(await text('.fixed-mode strong'),'普通魔方')
 await page.$eval('#groupName',e=>e.value='赛前热身')
 await page.click('#saveGroup')
 await page.waitForFunction(()=>document.querySelector('#groupWarning')?.textContent,{timeout:2800})
 assert.match(await text('#groupWarning'),/同名/)
 await page.$eval('#groupName',e=>e.value='正式模拟')
 await page.click('#saveGroup');await waitClose()
 assert.equal(await chosen(),b);assert.deepEqual(await ord(),[1])
 const blind=await make('盲拧专项','blind')
 assert.equal(await text('#trainingMode'),'盲拧')
 await timing(true);assert.deepEqual(await ord(),[1])
 const empty=await make('智能专项','smart')
 assert.equal(await text('#trainingMode'),'智能魔方')
 assert.equal(await page.$eval('#smartBar',e=>e.hidden),false)
 await pick('standard');await timing()
 assert.deepEqual(await ord(),[15,14,13,11,10,9])
 await pick(b)
 await page.reload();await ready(page)
 assert.equal(await chosen(),b)
 assert.equal(await text('#practiceGroup option:checked'),'正式模拟')
 assert.deepEqual(await ord(),[1])
 const preserved=await page.evaluate(async id=>{
   const q=r=>new Promise((ok,no)=>{r.onsuccess=()=>ok(r.result);r.onerror=()=>no(r.error)})
   const db=await q(indexedDB.open('GodsEYE.modular.v1'))
   const row=await q(db.transaction('rows').objectStore('rows').get(id))
   const blob=await q(db.transaction('media').objectStore('media').get(id))
   db.close()
   return [row.num,row.groupId??'',await blob.text()]
 },legacy[0].record_id)
 assert.deepEqual(preserved,[9,'','fixture'])
 console.log('PASS modes, two standard lists, Ao5, charts, time locks, rename, reload, old rows and media')
 // 直接接住本地下载的成绩 JSON，在独立的临时上下文恢复，避免覆盖原测试记录。
 await page.click('#storage')
 const backup=await page.evaluate(()=>new Promise((ok,no)=>{
   const old=HTMLAnchorElement.prototype.click
   HTMLAnchorElement.prototype.click=function(){
     HTMLAnchorElement.prototype.click=old
     fetch(this.href).then(r=>r.json()).then(ok,no)
   }
   Array.from(document.querySelectorAll('#content button')).find(el=>el.textContent==='导出成绩和手序').click()
 }))
 assert.equal(backup.groups.length,7)
 assert.equal(backup.records.length,11)
 const bad=structuredClone(backup)
 bad.records.find(r=>r.groupId===b).mode='smart'
 await assert.rejects(parseArchive(JSON.stringify(bad)),/模式不符/)
 const recovered=await parseArchive(JSON.stringify(backup))
 assert.equal(recovered.rows.filter(r=>r.groupId===a).length,2)
 await page.keyboard.press('Escape')
 const ctx=await browser.createBrowserContext()
 const fresh=await ctx.newPage()
 await fresh.evaluateOnNewDocument(()=>localStorage.setItem('godseye.modular.language','zh'))
 await fresh.setOfflineMode(true);await fresh.goto(page.url());await ready(fresh)
 assert.equal(await fresh.$$eval('.score',els=>els.length),0)
 fresh.on('dialog',d=>d.accept())
 await fresh.click('#storage')
 const restore=(data=backup)=>fresh.$eval('#restoreResults',(e,data)=>{
   const x=new DataTransfer();x.items.add(new File([JSON.stringify(data)],'groups.json',{type:'application/json'}))
   e.files=x.files;e.dispatchEvent(new Event('change'))
 },data)
 const onlyNames={version:1,groups:defaultGroups(),records:[]}
 onlyNames.groups[1].name='盲拧基本功'
 await restore(onlyNames)
 await fresh.waitForSelector('#dialog:not([open])',{timeout:4000})
 assert.equal(await fresh.$eval('#practiceGroup option:checked',e=>e.textContent),'盲拧基本功')
 await fresh.click('#storage')
 await restore()
 await fresh.waitForSelector('#dialog:not([open])',{timeout:4000})
 for(const [id,nums] of [[empty,[]],[a,[2,1]],[b,[1]],[blind,[1]],['smart',[12]],['standard',[15,14,13,11,10,9]]]){
   await pick(id,fresh)
   assert.deepEqual(await fresh.$$eval('.ordinal',els=>els.map(e=>Number(e.firstChild.textContent))),nums)
 }
 await fresh.click('#storage');await restore()
 await fresh.waitForFunction(()=>document.querySelector('#content').innerText.includes('已存在'),{timeout:3000})
 await ctx.close()
 for(const width of [900,800,390,360]){
   await page.setViewport({width,height:844})
   await page.waitForFunction(mobile=>!!document.querySelector('.ledger #groupStrip')!==mobile,{timeout:1500},width<=800)
   const sizes=await page.evaluate(()=>[document.documentElement.scrollWidth,document.querySelector('#groupStrip').getBoundingClientRect().top])
   assert(sizes[0]<=width+1,JSON.stringify({width,sizes}))
   assert(sizes[1]>=0&&sizes[1]<160)
 }
 console.log('PASS export + restore, empty group, duplicate restore, invalid mode, layouts')
})

