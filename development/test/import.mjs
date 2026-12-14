import {run,pause} from './edge.mjs'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {relativePath} from '../src/adapters/puzzles/333/review/relative.js'
import {parseBackup} from '../src/storage/archive.js'
const ready=page=>page.waitForSelector('#engineStatus[data-state=ready]',{timeout:32000})
const dbname=process.env.GE_DB||'GodsEYE.modular.v1'
await run('GodsEye-Wired-Blind.html',async page=>{
 await ready(page)
 if(process.env.GE_CPU){
   await page.click('#settings')
   await page.select('#computeProvider','wasm')
   await page.evaluate(()=>[...document.querySelectorAll('#content button')].find(b=>b.textContent==='保存设置').click())
   await page.waitForFunction(()=>document.querySelector('#engineStatus[data-state=ready]')?.textContent.includes('CPU'),{timeout:45000})
 }
 const read=async()=>page.evaluate(async dbname=>{
   const q=data=>new Promise((ok,no)=>{data.onsuccess=()=>ok(data.result);data.onerror=()=>no(data.error)})
   const db=await q(indexedDB.open(dbname))
   const rows=await q(db.transaction('rows').objectStore('rows').getAll())
   db.close()
   return rows.sort((a,b)=>b.num-a.num)
 },dbname)
 const close=async()=>{await page.keyboard.press('Escape');await pause(120)}
 const done=async()=>{await page.waitForFunction(()=>document.querySelector('#manualStop')&&!document.querySelector('.score .busy'),{timeout:65000});await pause(250)}
 let records=[]
 for(let n of [3,2,0,1]){
  const meta=JSON.parse(readFileSync('assets/test-'+n+'.json'))
  await page.click('#importVideo')
  await page.waitForSelector('#movieFile')
  await (await page.$('#movieFile')).uploadFile(resolve('assets/test-'+n+'.mp4'))
  await page.waitForFunction(()=>document.querySelector('.input-preview').readyState>=1)
  await page.evaluate(({n,meta})=>{
    document.querySelector('#importScramble').value=meta.scramble
    if(n!==0){document.querySelector('#importStart').value='0';document.querySelector('#importEnd').value=meta.at.toFixed(3)}
  },{n,meta})
  await page.click('#submitVideo');await done()
  const r=(await read())[0]
  if(process.env.GE_CPU)assert.equal(r.result.info.provider,'wasm')
  const seq=r.result.events?.map(x=>x.display).join(' ')
  console.log(n, r.analysis,r.stopCheck?.status, r.result?.method,r.dnf,seq,r.result.blind?.chapters.map(ch=>ch.kind).join(' '),r.result.reason||'')
  assert.equal(r.dnf,n===1)
  assert.equal(r.result.ok,n!==1)
  assert.equal(r.mode,'blind')
  assert.equal(seq,n===1?meta.expected.split(' ').slice(0,12).join(' '):meta.expected)
  // 现行版默认显示选手视角。先校验转体和相对动作，再切回编码视角逐步核对原序列。
  if(await page.$('#viewMode')){
    const path=relativePath(r,{side:r.cameraSide})
    const shown=await page.$$eval('.move',items=>items.map(x=>x.textContent).join(' '))
    assert.equal(shown,path.formula)
    await page.click('#viewMode button[value=original]')
    await page.waitForSelector('#viewMode button[value=original][aria-pressed=true]')
  }
  const ui=await page.$$eval('.move',items=>items.map(x=>x.textContent).join(' '))
  assert.equal(seq,ui)
  await page.click('.model-tabs .mode button:nth-child(2)')
  await page.click('.move:last-child')
  await pause(190)
  const ending=await page.$eval('.bld-now',e=>e.textContent)
  assert.equal(ending,n===1?'已到最后一组':'已复原')
  if(n===3||n===1)await page.screenshot({path:'assets/actual-'+n+'.png'})
  records.push(r)
  if(n===1){
    await page.click('#manualStop')
    await page.waitForFunction(()=>document.querySelector('#manualStop')?.textContent==='撤销手动核验'&&!document.querySelector('.score .busy'),{timeout:65000})
    const manual=(await read())[0]
    assert.equal(manual.manualStop,true)
    assert(!manual.dnf&&manual.stopBefore.dnf)
    const backup=JSON.stringify({version:1,records:[manual]})
    const [restored]=await parseBackup(backup)
    assert.equal(restored.manualStop,true);assert(restored.stopBefore.dnf&&restored.stopBefore.result.events.length===12)
    await page.click('#manualStop')
    await page.waitForFunction(()=>document.querySelector('#manualStop')?.textContent==='手动核验通过')
    const undo=(await read())[0]
    assert(undo.dnf)
    assert.equal(undo.result.events.length,12)
  }
  await close()
 }
 const backup=await parseBackup(JSON.stringify({version:1,records}))
 for(const r of records){
   const rr=backup.find(x=>x.record_id===r.record_id)
   assert.deepEqual(rr.result.events.map(x=>x.display),r.result.events.map(x=>x.display))
   assert.deepEqual(rr.result.blind.chapters.map(c=>c.kind),r.result.blind.chapters.map(c=>c.kind))
 }
 await page.click('#blindSettings');await page.select('#bldTop','U')
 await page.select('#bldEdgeBuffer','5');await page.click('#saveBlind');await pause(200)
 await page.click('.score');await page.waitForSelector('.bld-frame-summary')
 const t=await page.$eval('.bld-frame-summary',e=>e.textContent)
 assert(t.includes('黄顶绿前')&&t.includes('UF '))
 console.log('import, groups, snapshot, manual, backup PASS',t)
})
