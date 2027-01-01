// 用两段本地录像模拟同一支相机。页面离线运行，模型、录像和复盘使用正式实现。
import {run,pause} from './edge.mjs'
import assert from 'node:assert/strict'
import {resolve} from 'node:path'
const clips=process.argv.slice(2,4)
if(clips.length!==2)throw Error('请提供展示六面和跟拧测试的两段 640×480 视频')
await run(process.env.GE_HTML||'dist/GodsEYE.html',async page=>{
  const wait=s=>page.waitForSelector(s,{visible:true,timeout:40000})
  const show=async name=>{
    console.log(name,await page.$eval('.env-bottom',node=>node.innerText))
    if(process.env.GE_CHECK_SHOTS)await page.screenshot({path:'dist/env-'+name+'.png'})
  }
  const db=()=>page.evaluate(async()=>{
    const database=await new Promise((ok,no)=>{
      const req=indexedDB.open('GodsEYE.modular.v1')
      req.onsuccess=()=>ok(req.result);req.onerror=no
    })
    const read=(s,key)=>new Promise((ok,no)=>{
      const store=database.transaction(s).objectStore(s)
      const req=key?store.get(key):store.count()
      req.onsuccess=()=>ok(req.result);req.onerror=no
    })
    const data=[await read('rows'),await read('media'),(await read('settings','cfg'))?.environmentCalibration]
    database.close()
    return data
  })
  await wait('#engineStatus[data-state=ready]')
  await page.click('#settings')
  await page.select('#computeProvider','wasm')
  await page.click('#content .actions .primary')
  await wait('#engineStatus[data-state=ready]')
  await page.evaluate(()=>{
    const picker=document.createElement('input')
    picker.id='clips';picker.hidden=true;picker.multiple=true;picker.type='file';document.body.append(picker)
    const media=navigator.mediaDevices,source=document.createElement('video')
    window.source=source
    source.muted=true;source.playsInline=true
    window.clip=i=>new Promise((resolve,reject)=>{
      source.onloadeddata=()=>resolve()
      source.onerror=reject
      source.src=URL.createObjectURL(picker.files[i])
      source.loop=i===0
    })
    media.enumerateDevices=async()=>[{kind:'videoinput',label:'USB Test',deviceId:'check-input'}]
    media.getUserMedia=async opts=>{
      if(opts.audio!==false)throw Error('No microphone expected')
      const canvas=document.createElement('canvas')
      canvas.width=640;canvas.height=480
      const ctx=canvas.getContext('2d',{alpha:false})
      const stream=canvas.captureStream(26),track=stream.getVideoTracks()[0]
      const settings=track.getSettings()
      track.getSettings=()=>({...settings,deviceId:'check-input'})
      Object.defineProperty(track,'label',{value:'USB Test'})
      const pump=setInterval(()=>{
        if(!stream.active)return clearInterval(pump)
        if(source.readyState>=2)ctx.drawImage(source,0,0)
        else ctx.fillRect(0,0,640,480)
      },40)
      return stream
    }
  })
  await (await page.$('#clips')).uploadFile(...clips.map(c=>resolve(c)))
  await page.evaluate(()=>clip(0))
  await page.evaluate(()=>source.play())
  await page.waitForFunction(()=>source.currentTime>.10)
  await page.evaluate(()=>source.pause())
  const before=await db()
  await page.click('#environment')
  await wait('#connectExternal:enabled');await page.click('#connectExternal')
  await wait('#environmentNext');await show('start')
  await page.click('#environmentNext')
  await page.evaluate(()=>source.play())
  await page.waitForSelector('.turn-guide[data-step="1"]',{timeout:8000})
  await pause(900);await show('turn')
  await wait('#environmentNext')
  await show('colors')
  await page.evaluate(()=>clip(1))
  // Chrome 暂停在第零秒时可能尚未把首帧提交给画布。先送入真实的复原图，再点击跟拧。
  await page.evaluate(()=>source.play())
  await page.waitForFunction(()=>source.currentTime>.20)
  await page.evaluate(()=>source.pause())
  await page.click('#environmentNext')
  await wait('.eg-guide canvas')
  await pause(1000);await show('guide')
  await page.setViewport({width:390,height:844})
  await show('mobile')
  assert(await page.$eval('#dialog',n=>n.scrollWidth<=n.clientWidth+1))
  await page.setViewport({width:1420,height:930})
  await page.click('#environmentNext')
  await wait('#environmentNext')
  await page.evaluate(async()=>{source.playbackRate=.5;await source.play()})
  await pause(3700);await show('recording')
  await page.waitForFunction(()=>source.ended)
  if(process.env.GE_MANUAL_FINISH)await page.click('#environmentNext')
  await page.waitForSelector('.env-grid[data-stage="2"] + .env-bottom #environmentNext',{timeout:100000})
  await show('verdict')
  const results=await page.$eval('.env-side',n=>n.innerText)
  console.log(results)
  assert(results.includes('标定完成'))
  assert(results.includes('标定前')&&results.includes('标定后'))
  assert.equal(await page.$$eval('.env-pair b',bs=>bs.filter(b=>b.textContent==='通过').length),2)
  const after=await db()
  assert.deepEqual(after.slice(0,2),before.slice(0,2))
  assert.equal(after[2].profile.colors.length,6)
  assert.equal(after[2].profile.version,2)
  assert(after[2].profile.components.every(c=>c.length>=2))
  console.log('components per color',after[2].profile.components.map(c=>c.length))
  assert(!after[2].key.includes('check-input'))
  await page.click('#environmentNext')
  await wait('#environment.connected')
  await page.click('#environment')
  await wait('#environmentNext')
  await page.click('#environmentNext')
  await page.keyboard.press('Escape')
  await pause(500)
  assert.deepEqual(await db(),after)
  await page.click('#importVideo')
  assert.equal(await page.$eval('.import-options .check-field input',n=>n.checked),false)
  await page.keyboard.press('Escape')
  await page.reload()
  await wait('#environment')
  assert.deepEqual(await db(),after)
  console.log('PASS: live color capture, 3D guide, solved verification, persistence, cancellation, no scores, imports opt in')
})
