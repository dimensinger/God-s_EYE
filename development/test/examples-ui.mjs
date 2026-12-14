import assert from 'node:assert/strict'
import {run,pause} from './edge.mjs'
import {parseArchive} from '../src/storage/archive.js'
const runtime=process.argv.includes('--runtime')
await run(runtime?'dist/GodsEYE-runtime.html':'dist/GodsEYE-examples.html',async page=>{
  page.setDefaultTimeout(9000)
  const close=async()=>{await page.keyboard.press('Escape');await page.waitForSelector('#dialog:not([open])')}
  const startGroup=async id=>{
    await page.click('#newGroup')
    await page.select('#groupPuzzle',id)
    await page.type('#groupName','扩展 '+id)
    await page.click('#saveGroup')
    await page.waitForSelector('#dialog:not([open])')
    await page.waitForFunction(id=>document.body.dataset.puzzle===id,{},id)
  }
  await page.waitForSelector('#practiceGroup:enabled')
  await startGroup('666')
  assert.equal(await page.$$eval('#formula span',items=>items.length),80)
  assert.equal(await page.$$eval('#diagram rect',items=>items.length),111)
  await startGroup('222')
  await page.click('#settings')
  assert(await page.$('#computeProvider option[value=single-cpu]'))
  if(runtime){
    await page.select('#computeProvider','single-cpu')
    await page.evaluate(()=>[...document.querySelectorAll('#content button')].find(b=>b.textContent==='保存设置').click())
    await page.waitForSelector('#dialog:not([open])')
  }else await close()
  await page.evaluate(()=>{
    navigator.mediaDevices.enumerateDevices=async()=>[{deviceId:'lab',label:'GE Lab UVC',kind:'videoinput'}]
  })
  await page.click('#usb')
  await page.waitForSelector('#usbFormat option[value="1280x720x120"]')
  await page.select('#cameraList','adapter:test-pattern:bars')
  await page.click('#connectUSB')
  await page.waitForSelector('.camera-view')
  assert.equal(await page.$eval('#live',video=>video.videoWidth),640)
  await page.evaluate(()=>[...document.querySelectorAll('button')].find(b=>b.textContent==='断开相机').click())
  await page.waitForSelector('#dialog:not([open])')
  assert.equal(await page.$eval('#live',video=>video.srcObject),null)
  // 红、绿、蓝三段表示 F'、U'、R'，两端标记保证仅匹配协议视频。
  await page.evaluate(async()=>{
    const sleep=ms=>new Promise(ok=>setTimeout(ok,ms))
    const canvas=document.createElement('canvas')
    canvas.width=240;canvas.height=120
    const c=canvas.getContext('2d')
    const stream=canvas.captureStream(24)
    const rec=new MediaRecorder(stream,{mimeType:'video/webm;codecs=vp8'})
    const chunks=[]
    rec.ondataavailable=e=>chunks.push(e.data)
    const done=new Promise(resolve=>{rec.onstop=resolve})
    rec.start()
    for(const color of ['#000','#f00','#000','#0f0','#000','#00f','#000']){
      for(let i=0;i<5;i++){
        c.fillStyle='#f0f';c.fillRect(0,0,80,120)
        c.fillStyle=color;c.fillRect(80,0,80,120)
        c.fillStyle='#0ff';c.fillRect(160,0,80,120)
        await sleep(55)
      }
    }
    rec.stop()
    await done
    stream.getTracks().forEach(t=>t.stop())
    window.fixtureFile=new File(chunks,'test.webm',{type:rec.mimeType})
  })
  async function submit(scramble){
    await page.click('#importVideo')
    await page.evaluate(scramble=>{
      const picker=document.querySelector('#movieFile')
      const data=new DataTransfer()
      data.items.add(fixtureFile)
      picker.files=data.files
      picker.dispatchEvent(new Event('change'))
      document.querySelector('#importScramble').value=scramble
      document.querySelector('#importStart').value='0'
      document.querySelector('#importEnd').value='1.7'
    },scramble)
    await page.waitForFunction(()=>document.querySelector('.input-preview').readyState>=1)
    await page.click('#submitVideo')
    await page.waitForFunction(()=>document.querySelector('.record-tools')&&!document.querySelector('.score .busy'))
    await pause(100)
    return page.evaluate(async()=>{
      const q=req=>new Promise((resolve,reject)=>{req.onsuccess=()=>resolve(req.result);req.onerror=()=>reject(req.error)})
      const db=await q(indexedDB.open('GodsEYE.modular.v1'))
      const tx=db.transaction(['settings','rows'])
      const [records,groups]=await Promise.all([q(tx.objectStore('rows').getAll()),q(tx.objectStore('settings').get('practiceGroups'))])
      db.close()
      return {records:records.sort((a,b)=>b.num-a.num),groups,version:1}
    })
  }
  const good=await submit('R U F')
  const r=good.records[0]
  console.log('test video',r.analysis,r.result)
  assert.equal(r.result.ok,true)
  assert.equal(r.result.driver,'marker-222')
  assert.deepEqual(r.result.events.map(e=>e.move),["F'","U'","R'"])
  // 测试进程仍是未安装 666 的公共源码。空白浏览器使用包含 666 的示例 HTML 恢复整份备份。
  await assert.rejects(parseArchive(JSON.stringify(good)),/未安装项目 · 666/)
  const subset={...good,groups:good.groups.filter(g=>g.puzzleId!=='666')}
  assert.equal((await parseArchive(JSON.stringify(subset))).rows[0].result.final,r.result.final)
  const context=await page.browser().createBrowserContext()
  const fresh=await context.newPage()
  await fresh.setOfflineMode(true)
  await fresh.goto(page.url())
  await fresh.waitForSelector('#practiceGroup:enabled')
  fresh.on('dialog',d=>d.accept())
  await fresh.click('#storage')
  await fresh.$eval('#restoreResults',(el,json)=>{
    const data=new DataTransfer()
    data.items.add(new File([json],'backup.json',{type:'application/json'}))
    el.files=data.files;el.dispatchEvent(new Event('change'))
  },JSON.stringify(good))
  await fresh.waitForSelector('#dialog:not([open])',{timeout:5000})
  await fresh.select('#practiceGroup',r.groupId)
  await fresh.waitForSelector('.score .good',{timeout:5000})
  await context.close()
  await page.click('.project-move:last-child')
  assert.match(await page.$eval('.project-step',e=>e.textContent),/已复原/)
  await close()
  const bad=await submit('R U')
  assert.equal(bad.records[0].analysis,'failed')
  assert.match(bad.records[0].result.reason,/未复原/)
  assert.equal(bad.records[1].result.ok,true)
  console.log('PASS added 666, camera, provider and video decoder. Wrong initial state rejected.')
})
