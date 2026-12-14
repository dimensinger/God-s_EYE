import {run,pause} from './edge.mjs'
import {example} from '../src/adapters/puzzles/333/blind/bld-examples.js'
import {defaultScheme} from '../src/adapters/puzzles/333/blind/bld-cube.js'
import assert from 'node:assert/strict'
await run('GodsEye-Wired-Blind.html',async page=>{
  const ready=()=>page.waitForSelector('#engineStatus[data-state=ready]',{timeout:30000})
  await ready()
  const sample=example(defaultScheme())
  await page.evaluate(async sample=>{
    const q=r=>new Promise((ok,no)=>{r.onsuccess=()=>ok(r.result);r.onerror=()=>no(r.error)})
    const db=await q(indexedDB.open('GodsEYE.modular.v1'))
    if(await q(db.transaction('rows').objectStore('rows').count()))throw Error('test profile not empty')
    const tx=db.transaction('rows','readwrite')
    for(const num of [1,2,3,4,5,6]){
      const row={...sample,demo:false,record_id:crypto.randomUUID(),stopped_at:Date.now()+num,num,camera:'external',
        media:'ready',videoHealth:{frames:163,hz:8.76,gap:.464,issue:'录像不完整 · 共 163 帧，最长有 0.46 秒没有新画面。'}}
      if(num!==1){
        row.mode='standard';row.analysis='failed';row.result={ok:false,reason:'未找到完整手序'}
      }
      if(num===3)row.result.late_turns={count:1,ms:250}
      if(num===4)row.result.tailCaution={remaining:1,ms:20}
      if(num===5)row.imported=true
      if(num===6)row.videoHealth.issue=''
      tx.objectStore('rows').put(row)
    }
    await new Promise((ok,no)=>{tx.oncomplete=ok;tx.onerror=no})
    db.close()
  },sample)
  await page.reload();await ready()
  const check=async()=>{
    const rows=await page.$$eval('.score',els=>els.map(el=>[el.innerText,el.title]))
    assert.doesNotMatch(JSON.stringify(rows),/缺帧|录像不完整|0\.46|没有新画面/)
    return rows
  }
  const detail=async n=>{
    await page.evaluate(n=>[...document.querySelectorAll('.score')].find(b=>b.querySelector('.ordinal').firstChild.textContent===String(n)).click(),n)
    await page.waitForSelector('.review-alerts')
    const info=await page.$eval('.review-alerts',e=>e.innerText)
    if(n===6)assert.doesNotMatch(info,/缺帧|0\.46/)
    else assert.match(info,/录像缺帧 · 共 163 帧，最长有 0.46 秒没有新画面/)
    await page.keyboard.press('Escape');await pause(80)
  }
  assert.equal((await check()).length,1)
  await detail(1)
  await page.select('#practiceGroup','standard')
  await page.waitForFunction(()=>document.querySelectorAll('.score').length===5)
  const rows=await check()
  for(const tag of ['抢表','待核','导入'])assert(rows.some(([s])=>s.includes(tag)))
  await detail(2);await detail(3);await detail(6)
  console.log('PASS standard, blind, tooltip, details, healthy recording and other flags')
})
