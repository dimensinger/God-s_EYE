import {run,pause} from './edge.mjs'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
const meta=JSON.parse(readFileSync('assets/test-1.json'))
const ready=page=>page.waitForSelector('#engineStatus[data-state=ready]',{timeout:32000})
const dbname='GodsEYE.modular.v1'
await run('GodsEye-Wired-Blind.html',async page=>{
 await ready(page)
 await page.evaluate(()=>{const input=document.createElement('input');input.id='file';input.type='file';document.body.append(input)})
 await (await page.$('#file')).uploadFile(resolve('assets/test-1.mp4'))
 await page.evaluate(async({dbname,meta})=>{
  const q=data=>new Promise((ok,no)=>{data.onsuccess=()=>ok(data.result);data.onerror=()=>no(data.error)})
  const db=await q(indexedDB.open(dbname))
  if(await q(db.transaction('rows').objectStore('rows').count())!==0)throw Error('not isolated')
  const tx=db.transaction(['rows','media'],'readwrite')
  for(let num=1;num<=4;num++){
   const id=crypto.randomUUID()
   const unsolved=num===2
   const old={num,mode:'standard',camera:'external',options:{model:'A',locator:'auto',roi:null},stopped_at:Date.now()+num,
    record_id:id,initial:meta.initial,scramble:meta.scramble,duration_ms:num===1?1200:meta.at*1000,inspection_ms:0,sync:{start:0},
    analysis:unsolved||num===4?'skipped':'failed',media:unsolved?'ready':'released',wrong:num===4,prestart:num===3?{count:1}:null,
    dnf:num===3||unsolved,stopCheck:{status:unsolved?'unsolved':'pending',conflicts:unsolved?5:0},result:{ok:false,reason:'拍表附近缺少可确认复原的连续画面，请核对录像。'}}
   tx.objectStore('rows').add(old)
   if(unsolved)tx.objectStore('media').put(document.querySelector('#file').files[0],id)
  }
  await new Promise((ok,no)=>{tx.oncomplete=ok;tx.onerror=no})
  db.close()
 },{dbname,meta})
 await page.reload()
 await ready(page)
 await page.select('#practiceGroup','standard')
 await page.waitForSelector('.score')
 const row=async n=>page.evaluate(async({n,dbname})=>{
   const q=data=>new Promise((ok,no)=>{data.onsuccess=()=>ok(data.result);data.onerror=()=>no(data.error)})
   const db=await q(indexedDB.open(dbname))
   const rows=await q(db.transaction('rows').objectStore('rows').getAll())
   db.close()
   return rows.find(r=>r.num===n)
 },{n,dbname})
 const open=async n=>{
  await page.evaluate(n=>[...document.querySelectorAll('.score')].find(x=>x.querySelector('.ordinal').firstChild.textContent===String(n)).click(),n)
  await page.waitForSelector('.record-tools')
 }
 const close=async()=>{await page.keyboard.press('Escape');await pause(80)}
 const state=await page.$eval('#stats',e=>e.innerText)
 console.log('included legacy pending',state)
 assert(state.includes('1.20'))
 for(let n of [1,2,3,4]){
  await open(n)
  if(n===4){assert.equal(await page.$('#manualStop'),null);await close();continue}
  await page.click('#manualStop')
  await page.waitForFunction(()=>document.querySelector('#manualStop')?.innerText==='撤销手动核验'&&!document.querySelector('.score .busy'),{timeout:45000})
  await pause(350)
  const changed=await row(n)
  console.log('manual',n,changed.manualStop,changed.dnf,changed.stopCheck,changed.result?.info?.frames)
  assert.equal(changed.manualStop,true);assert.equal(changed.dnf,n===3)
  if(n===2){
    assert.equal(changed.result.info.frames,meta.N)
    assert.equal(changed.stopCheck.status,'manual')
    await close();await page.reload();await ready(page);await open(n)
  }
  await page.click('#manualStop')
  await page.waitForFunction(()=>document.querySelector('#manualStop')?.innerText==='手动核验通过')
  const undone=await row(n)
  assert.equal(undone.manualStop,false);assert.equal(undone.dnf,n===2||n===3)
  assert.equal(undone.stopCheck.status,n===2?'unsolved':'pending')
  await close()
 }
 console.log('standard PASS',await page.$eval('#stats',e=>e.innerText))
})
