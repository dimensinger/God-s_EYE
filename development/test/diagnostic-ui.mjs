import {run,pause} from './edge.mjs'
import assert from 'node:assert/strict'
import {readdirSync,mkdtempSync,rmSync} from 'node:fs'
import {resolve,join} from 'node:path'
import {execFileSync} from 'node:child_process'
import {tmpdir} from 'node:os'

await run(process.env.GE_HTML||'dist/GodsEYE-community.html',async page=>{
  const wait=sel=>page.waitForSelector(sel,{visible:true,timeout:10000})
  const click=async sel=>{await wait(sel);await page.click(sel)}
  const shot=async tag=>{if(process.env.GE_SHOTS)await page.screenshot({path:'assets/zip-'+tag+'.png'})}
  const dir=mkdtempSync(join(tmpdir(),'godseye-export-'))
  try{
    const session=await page.createCDPSession()
    await session.send('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:dir})
    await wait('#practiceGroup:enabled')
    await page.evaluate(async()=>{
      const db=await new Promise(resolve=>{const r=indexedDB.open('GodsEYE.modular.v1');r.onsuccess=()=>resolve(r.result)})
      const tx=db.transaction(['settings','rows','media'],'readwrite')
      tx.objectStore('settings').put({mode:'standard',activeGroup:'standard'},'cfg')
      const store=tx.objectStore('rows')
      for(let n=1;n<=105;n++){
        const id=crypto.randomUUID(),failure=n===104,hasMovie=n===103
        const info={record_id:id,num:n,groupNum:n,groupId:'standard',mode:'standard',puzzleId:'333',
          duration_ms:12500,inspection_ms:3125,sync:{start:3.125},stopped_at:1700000000000+n,
          analysis:failure?'failed':'none',media:hasMovie?'ready':'released',bytes:hasMovie?5:0,
          result:failure?{ok:false,reason:'测试 · 无法复原',attempts:[{name:'normal',count:9}]}:null,
          scramble:n===105?'R U':"R U'",initial:'fixture-'+n}
        if(n===101)info.wrong=true
        if(hasMovie){
          tx.objectStore('media').put(new Blob(['movie'],{type:'video/webm;codecs=vp8'}),id)
          info.perception=new Blob([JSON.stringify({version:1,origin:'recorded',frames:[{t:.123,points:[]}]})],{type:'application/json'})
        }
        store.add(info)
      }
      await new Promise(resolve=>tx.oncomplete=resolve)
      db.close()
    })
    await page.reload()
    await wait('#batchSelect')
    const selected=()=>page.$$eval('.score[aria-checked=true]',els=>els.length)
    await shot('idle')
    await click('#batchSelect')
    assert.equal(await selected(),0)
    assert(await page.$eval('#batchZip',b=>b.disabled))
    await click('#batchAll')
    assert.equal(await selected(),100)
    assert.equal(await page.$eval('#batchCount',e=>e.textContent),'已选 105 把')
    await click('#more')
    assert.equal(await selected(),105)
    await click('#batchIssues')
    assert.equal(await selected(),2)
    await page.keyboard.press('Escape')
    await wait('#batchSelect')
    await click('#batchSelect')
    await page.select('#filter','import')
    await wait('#empty')
    assert.equal(await page.$eval('#batchFooter',s=>s.hidden),true)
    await page.select('#filter','all')
    await click('#batchSelect')
    await click('#rows button:nth-child(2)')
    await click('#rows button:nth-child(3)')
    assert.equal(await selected(),2)
    await shot('selected')
    await click('#batchZip')
    await wait('#buildZip')
    assert.match(await page.$eval('#content',e=>e.innerText),/1 把没有录像/)
    await shot('confirmation')
    await page.keyboard.press('Escape')
    assert.equal(await selected(),2)
    await click('#batchZip')
    await click('#buildZip')
    let filename
    for(let i=0;i<100&&!filename;i++){await pause(60);filename=readdirSync(dir).find(n=>n.endsWith('.zip'))}
    assert(filename,'应生成 ZIP 文件')
    const path=resolve(dir,filename)
    const read=name=>execFileSync('unzip',['-p',path,name],{encoding:'utf8'})
    execFileSync('unzip',['-t',path])
    const m=JSON.parse(read('manifest.json'))
    assert.deepEqual(m.records.map(r=>r.number),[104,103])
    assert.equal(JSON.parse(read('0001/record.json')).timing.stop_s,15.625)
    assert.equal(JSON.parse(read('0001/solver.json')).result.attempts[0].count,9)
    assert.equal(JSON.parse(read('0001/perception.json')).origin,'unavailable')
    assert.equal(JSON.parse(read('0002/perception.json')).frames[0].t,.123)
    assert.equal(read('0002/video.webm'),'movie')
    await wait('#batchSelect')
    for(const w of [375,800,1024,1440]){
      await page.setViewport({width:w,height:850})
      await click('#batchSelect')
      await click('#rows button:nth-child(2)')
      await click('#rows button:nth-child(3)')
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1&&
        ['batchFooter','batchTools','rows'].every(id=>{const el=document.getElementById(id);return el.scrollWidth<=el.clientWidth+1})))
      if(w===375)await shot('mobile')
      await click('#batchCancel')
    }
    console.log('PASS offline batch selection, filter, pagination, archive, timestamps, missing video, responsive layout')
  }finally{rmSync(dir,{recursive:true,force:true})}
})
