// 只在新建的离线测试浏览器里操作自造记录和 Blob。
import assert from 'node:assert/strict'
import {resolve} from 'node:path'
import {run} from './edge.mjs'
import {SessionLedger} from '../src/storage/ledger.js'
import {defaultGroups,checkedGroups,mergeGroups} from '../src/storage/practice-groups.js'
import {parseArchive} from '../src/storage/archive.js'

const target={id:crypto.randomUUID(),mode:'standard',name:'周末训练'}
const empty={id:crypto.randomUUID(),mode:'blind',name:'空分组'}
const temp=new SessionLedger()
await temp.saveGroup(target,true)
await temp.insert({mode:'standard',groupId:target.id,record_id:'a'})
await temp.insert({mode:'standard',record_id:'b'})
const old=await temp.previewRemoval(target)
await temp.insert({mode:'standard',groupId:target.id,record_id:'c'})
await assert.rejects(temp.removeGroup(old),/变化/)
await temp.removeGroup(await temp.previewRemoval(target))
assert.deepEqual((await temp.read()).map(r=>r.record_id),['b'])
assert.equal(temp.numbering.has(target.id),false)
assert.equal(await temp.update('a',{analysis:'ready'}),undefined)
await assert.rejects(temp.insert({mode:'standard',groupId:target.id,record_id:'d'}),/不符/)
const fresh=await temp.removeGroup(await temp.previewRemoval(defaultGroups()[0]))
assert.notEqual(fresh.next.id,'standard')
assert.equal(fresh.next.mode,'standard')
assert.deepEqual(await temp.read(),[])
assert.equal((await temp.insert({mode:'standard',groupId:fresh.next.id,record_id:'e'})).num,1)
assert(mergeGroups(fresh.groups,defaultGroups()).some(g=>g.id==='standard'))
console.log('PASS session ledger, stale snapshot, numbering reset and legacy merge')

await run(process.argv[2]||'GodsEye-Wired-Blind.html',async(page,browser)=>{
  page.setDefaultTimeout(8500)
  const ready=p=>p.waitForSelector('#engineStatus[data-state=ready]',{timeout:40000})
  const selected=(p=page)=>p.$eval('#practiceGroup',e=>e.value)
  const picked=(id,p=page)=>p.waitForFunction(id=>document.querySelector('#practiceGroup:enabled')?.value===id,{},id)
  const pick=async id=>{await page.select('#practiceGroup',id);await picked(id)}
  const shots=async name=>{if(process.env.UI_SHOTS)await page.screenshot({path:resolve(process.env.UI_SHOTS,name+'.png')})}
  const closed=()=>page.waitForSelector('#dialog:not([open])')
  async function preview(count,videos){
    await page.select('#practiceGroup','@delete')
    await page.waitForSelector('#deleteGroup',{visible:true})
    const msg=await page.$eval('#groupDeleteCount',e=>e.textContent)
    assert(msg.includes(count+' 把成绩')&&msg.includes(videos+' 段录像')&&msg.includes('无法撤销'),msg)
    assert.equal(await page.evaluate(()=>document.activeElement.textContent),'取消')
  }
  const remove=async()=>{await page.click('#deleteGroup');await closed()}
  const inspect=()=>page.evaluate(async()=>{
    const q=r=>new Promise((ok,no)=>{r.onsuccess=()=>ok(r.result);r.onerror=()=>no(r.error)})
    const db=await q(indexedDB.open('GodsEYE.modular.v1'))
    const tx=db.transaction(['rows','media','settings'])
    const [rows,ids,media,keys,cfg,groups]=await Promise.all([q(tx.objectStore('rows').getAll()),
      q(tx.objectStore('media').getAllKeys()),q(tx.objectStore('media').getAll()),
      q(tx.objectStore('settings').getAllKeys()),q(tx.objectStore('settings').get('cfg')),
      q(tx.objectStore('settings').get('practiceGroups'))])
    db.close()
    return {rows,ids,media:await Promise.all(media.map(b=>b.text())),keys,cfg,groups}
  })
  await ready(page)
  await page.evaluate(async({groups,target})=>{
    const q=r=>new Promise((ok,no)=>{r.onsuccess=()=>ok(r.result);r.onerror=()=>no(r.error)})
    const db=await q(indexedDB.open('GodsEYE.modular.v1'))
    const tx=db.transaction(['rows','media','settings'],'readwrite')
    const rows=tx.objectStore('rows'),media=tx.objectStore('media'),meta=tx.objectStore('settings')
    if(await q(rows.count())||await q(media.count()))throw Error('拒绝写入非空数据库')
    for(let n=1;n<=106;n++){
      const record_id='00000000-0000-4000-8000-'+String(n).padStart(12,'0'),inside=n<=104,mode=n===106?'smart':'standard'
      const keep=[1,33,104,105,106].includes(n)
      const r={record_id,num:n,mode,duration_ms:10000+n,stopped_at:Date.now()-200000+n,
        media:keep?'ready':'none',bytes:keep?record_id.length:0,analysis:'none',scramble:'R U'}
      if(inside)Object.assign(r,{groupId:target.id,groupNum:n,imported:n===4})
      if(n===1)Object.assign(r,{analysis:'ready',result:{ok:true,events:[{move:'R'}]}})
      if(n===33)Object.assign(r,{dnf:true,analysis:'failed'})
      if(n===44)Object.assign(r,{media:'released',wrong:true})
      if(n===104)Object.assign(r,{media:'none',bytes:0}) // 旧条目的媒体标志与 Blob 不一致
      rows.add(r)
      if(keep)media.add(new Blob([record_id]),record_id)
    }
    meta.put(groups,'practiceGroups')
    meta.put(107,'next');meta.put(105,'groupNext:'+target.id);meta.put(106,'groupNext:standard')
    meta.put({mode:'standard',activeGroup:target.id,wideNotation:'r',limit:2},'cfg')
    await new Promise((ok,no)=>{tx.oncomplete=ok;tx.onabort=no})
    db.close()
  },{target,groups:[...defaultGroups(),target,empty]})
  await page.reload();await ready(page);await picked(target.id)
  const before=await inspect()
  assert.equal(await page.$$eval('.score',a=>a.length),100)
  await page.select('#filter','import')
  assert.equal(await page.$$eval('.score',a=>a.length),1)
  await preview(104,3);await shots('delete')
  await page.keyboard.press('Escape');await closed()
  assert.deepEqual(await inspect(),before)
  await preview(104,3)
  // 在已发出删除请求后注入一次同步错误，核对三个对象仓库都正常回滚。
  await page.evaluate(()=>{
    const native=IDBObjectStore.prototype.put
    IDBObjectStore.prototype.put=function(value,key){
      if(key==='practiceGroups'){
        IDBObjectStore.prototype.put=native
        throw Error('模拟事务失败')
      }
      return native.apply(this,arguments)
    }
  })
  await remove()
  assert.deepEqual(await inspect(),before)
  assert.match(await page.$eval('#toast',e=>e.textContent),/模拟事务失败/)
  console.log('PASS Escape and rollback with a failed group write')
  // 打开确认页后另一窗口存入一条录像，不能沿用过时的确认。
  const other=await browser.newPage()
  await other.setOfflineMode(true);await other.goto(page.url());await ready(other)
  await page.bringToFront()
  console.log('PASS second window ready')
  await preview(104,3)
  await other.evaluate(async()=>{
    const db=await new Promise(ok=>{const r=indexedDB.open('GodsEYE.modular.v1');r.onsuccess=()=>ok(r.result)})
    const tx=db.transaction('media','readwrite')
    tx.objectStore('media').put(new Blob(['late']),'00000000-0000-4000-8000-000000000040')
    await new Promise((ok,no)=>{tx.oncomplete=ok;tx.onabort=no});db.close()
  })
  await remove()
  assert.match(await page.$eval('#toast',e=>e.textContent),/已变化/)
  assert.equal((await inspect()).ids.length,6)
  assert.deepEqual((await inspect()).rows,before.rows)
  console.log('PASS obsolete confirmation rejected')
  await preview(104,4);await remove()
  await picked('standard')
  await other.bringToFront();await picked('standard',other)
  await other.close()
  const after=await inspect()
  assert.deepEqual(after.rows,before.rows.filter(r=>!r.groupId))
  assert.deepEqual(after.ids,after.rows.map(r=>r.record_id))
  assert.deepEqual(after.media,after.ids)
  assert(!after.keys.includes('groupNext:'+target.id))
  assert(after.keys.includes('groupNext:standard'))
  assert(!after.groups.some(g=>g.id===target.id))
  assert.equal(after.cfg.activeGroup,'standard')
  assert.equal(after.cfg.limit,2);assert.equal(after.cfg.wideNotation,'r')
  assert.equal(await page.$eval('#filter',e=>e.value),'all')
  assert.equal(await page.$$eval('.score',a=>a.length),1)
  console.log('PASS 104 records, 4 videos, cancellation, stale preview, rollback, sibling and cross-tab preservation')
  await page.reload();await ready(page);await picked('standard')
  await pick(empty.id);await preview(0,0);await remove();await picked('blind')
  await page.setViewport({width:360,height:780})
  await pick('standard');await preview(1,1)
  await shots('delete-last')
  assert(await page.$eval('#dialog',e=>e.scrollWidth<=e.clientWidth+1))
  assert.match(await page.$eval('#content',e=>e.textContent),/新建空分组/)
  await remove()
  const next=await selected()
  assert.notEqual(next,'standard')
  const final=await inspect()
  assert.deepEqual(final.ids,[after.ids[1]])
  assert.deepEqual(final.rows,before.rows.filter(r=>r.mode==='smart'))
  assert.equal(final.cfg.activeGroup,next)
  assert.equal(final.cfg.mode,'standard')
  assert.deepEqual(checkedGroups(final.groups),final.groups)
  const parsed=await parseArchive(JSON.stringify({version:1,groups:final.groups,records:final.rows}))
  assert.equal(parsed.rows.length,1)
  await page.reload();await ready(page);await picked(next)
  await page.waitForFunction(()=>document.querySelector('#formula').textContent.includes(' '))
  for(let i=0;i<3;i++)await page.keyboard.press('Space')
  await page.waitForSelector('.score')
  assert.equal(await page.$eval('.ordinal',e=>e.textContent),'1')
  console.log('PASS empty group, last group, legacy membership, mobile layout, archive and next solve')
})
