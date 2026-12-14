import {run,pause} from './edge.mjs'
import {mkdirSync} from 'node:fs'
import assert from 'node:assert/strict'
import {parseArchive} from '../src/storage/archive.js'
mkdirSync('assets',{recursive:true})
const target=process.env.GE_HTML||'dist/GodsEYE-community.html'
await run(target,async(page,browser)=>{
  page.setDefaultTimeout(7500)
  const wait=sel=>page.waitForSelector(sel,{visible:true})
  const close=async()=>{await page.keyboard.press('Escape');await page.waitForSelector('#dialog:not([open])')}
  const clickName=async label=>assert(await page.evaluate(label=>{
    const button=[...document.querySelectorAll('button')].find(b=>b.offsetWidth&&b.innerText.trim()===label)
    if(!button)return false
    button.click()
    return true
  },label),label)
  const text=selector=>page.$eval(selector,e=>e.textContent)
  const count=selector=>page.$$eval(selector,n=>n.length)
  const pick=async id=>{
    await page.select('#practiceGroup',id)
    await page.waitForFunction(id=>document.querySelector('#practiceGroup:enabled')?.value===id,{},id)
  }
  const ready=()=>wait('#practiceGroup:enabled')
  const input=(sel,value)=>page.$eval(sel,(e,v)=>{e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}))},value)
  const width=async()=>assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1))
  const shot=async name=>{
    if(!process.env.GE_SHOTS)return
    await pause(150);await page.screenshot({path:'assets/'+name+'.png'})
  }
  const read=()=>page.evaluate(async()=>{
    const q=r=>new Promise((resolve,reject)=>{r.onsuccess=()=>resolve(r.result);r.onerror=()=>reject(r.error)})
    const db=await q(indexedDB.open('GodsEYE.modular.v1'))
    const tx=db.transaction(['rows','settings','media'])
    const [records,groups,ids]=await Promise.all([q(tx.objectStore('rows').getAll()),q(tx.objectStore('settings').get('practiceGroups')),q(tx.objectStore('media').getAllKeys())])
    db.close()
    return {version:1,groups,records,ids}
  })
  const timed=async(delay=80)=>{
    await page.keyboard.press('Space')
    assert.equal(await page.$eval('body',e=>e.dataset.phase),'inspection')
    assert.equal(await page.$eval('#practiceGroup',e=>e.disabled),true)
    await page.keyboard.press('Space')
    assert.equal(await page.$eval('body',e=>e.dataset.phase),'running')
    await pause(delay)
    await page.keyboard.press('Space')
  }
  await ready()
  const build=await page.evaluate(()=>GE_BUILD)
  assert.equal(await page.title(),'GodsEYE')
  if(build.classic)await wait('#engineStatus[data-state=ready]')
  else assert.equal(await page.evaluate(()=>document.getElementById('assets')?.textContent.includes('A.onnx')||false),false)
  console.log('standalone',build.profile,await browser.version())
  const ids=[]
  for(const [id,n,size,alg,seq] of [['222',2,11,"R U2 F'","F U2 R'"],['444',4,40,"Rw U2 F'","F U2 Rw'"],['555',5,60,"3Rw Uw2 F'","F Uw2 3Rw'"]]){
    await page.click('#newGroup')
    await page.select('#groupPuzzle',id)
    assert.deepEqual(await page.$$eval('#groupMode option',opts=>opts.map(o=>o.value)),['standard'])
    await input('#groupName','训练 '+n)
    if(n===4)await shot('project-picker')
    await page.click('#saveGroup')
    await page.waitForSelector('#dialog:not([open])')
    ids.push(await page.$eval('#practiceGroup',e=>e.value))
    assert.equal(await page.$eval('body',e=>e.dataset.puzzle),id)
    assert.equal(await count('#formula span'),size)
    assert.equal(await count('#diagram rect'),3*(n*n+1))
    assert.equal(await count('.score'),0)
    assert.equal(await text('#trainingMode'),'普通魔方')
    assert.match(await text('.algorithm h2'),new RegExp(n+'×'+n))
    if(n===5){
      await shot('project-5')
      await page.setViewport({width:375,height:812})
      await width()
      await shot('project-mobile')
      await page.setViewport({width:1420,height:930})
    }
    await page.click('#diagram')
    assert.equal(await count('.big-net rect'),6*(n*n+1))
    await close()
    await page.click('#paste')
    await input('#content textarea',n===2?'Rw':'5Rw')
    await clickName('应用打乱')
    assert.match(await text('.dialog-alert'),/不支持/)
    await input('#content textarea',alg)
    await clickName('应用打乱')
    await page.waitForSelector('#dialog:not([open])')
    await timed()
    await wait('.score')
    assert.equal(await text('.ordinal'),'1')
    await page.click('.score');await wait('#manualMoves')
    assert.equal(await count('#manualStop'),0)
    assert.equal(await count('.project-net rect'),6*(n*n+1))
    await input('#manualMoves','U')
    await page.click('#saveManual')
    assert.match(await text('.project-entry .dialog-alert'),/未复原/)
    await input('#manualMoves',seq)
    await page.click('#saveManual');await wait('#projectNext')
    assert.equal(await count('.project-move'),3)
    await page.click('#projectNext')
    assert.match(await text('.project-step span'),/1 \/ 3/)
    await page.click('.project-move:last-child')
    assert.match(await text('.project-step span'),/已复原/)
    if(n===4)await shot('manual-review')
    await close()
    await page.select('#practiceGroup','@rename')
    assert.equal(await count('#groupPuzzle,#groupMode'),0)
    await close()
    await pick('standard')
    assert.equal(await count('.score'),0)
    assert.equal(await count('#diagram rect'),30)
    await pick(ids.at(-1))
    assert.equal(await count('.score'),1)
  }
  const saved=await read()
  assert.equal(saved.records.length,3)
  assert(saved.records.every(r=>r.result.ok&&r.result.origin==='manual'&&r.result.events.every(e=>e.sec==null)))
  assert.equal((await parseArchive(JSON.stringify(saved))).rows.length,3)
  await page.reload();await ready()
  await page.waitForFunction(()=>document.body.dataset.puzzle==='555')
  await page.click('.score');await wait('#projectNext');await close()
  console.log('PASS practice, validation, 3 orders, 3 manual replays, roundtrip and persistence')
  await page.evaluate(()=>{
    const media=navigator.mediaDevices
    const real=media.getUserMedia.bind(media)
    const devices=[
      {kind:'videoinput',label:'OBS Virtual Camera',deviceId:'virtual'},
      {kind:'videoinput',label:'USB webcam',deviceId:'other'},
      {kind:'videoinput',label:'DJI pocket (private)',deviceId:'selected-private'}
    ]
    media.enumerateDevices=async()=>devices
    window.calls=[]
    media.getUserMedia=async opts=>{
      calls.push(opts)
      if(opts.video.frameRate?.exact)throw new DOMException('unsupported','OverconstrainedError')
      const stream=await real({audio:false,video:{width:640,height:480,frameRate:30}})
      const track=stream.getVideoTracks()[0],settings=track.getSettings()
      track.getSettings=()=>({...settings,deviceId:'selected-private'})
      Object.defineProperty(track,'label',{value:devices[2].label})
      window.testTrack=track
      return stream
    }
  })
  await page.click('#usb')
  await wait('#connectExternal:enabled')
  assert.equal(await count('#cameraList option'),2)
  await page.select('#usbFormat','1280x720x50')
  await page.click('#connectExternal')
  await wait('.camera-view')
  const calls=await page.evaluate(()=>window.calls)
  assert.equal(calls.length,2)
  assert.equal(calls[0].video.frameRate.exact,50)
  assert(calls.every(c=>!c.audio&&c.video.deviceId.exact==='selected-private'))
  await clickName('返回计时器')
  assert(await page.$eval('#track',e=>e.hidden))
  await page.click('#settings')
  await page.click('.device-details summary')
  const compatibility=await page.evaluate(async()=>{
    const before=URL.createObjectURL
    let result
    URL.createObjectURL=blob=>{result=blob;return before.call(URL,blob)}
    const click=HTMLAnchorElement.prototype.click
    HTMLAnchorElement.prototype.click=()=>{}
    try{document.querySelector('#exportDevice').click();return await result.text()}
    finally{URL.createObjectURL=before;HTMLAnchorElement.prototype.click=click}
  })
  assert(!/private|deviceId|DJI pocket|scramble|record_id/.test(compatibility))
  assert.equal(JSON.parse(compatibility).input.driver,'dji')
  await close()
  await timed(700)
  await pick('blind')
  await pause(1300)
  assert.equal(await count('.score'),0)
  await pick(ids[2])
  await page.waitForFunction(()=>document.querySelectorAll('.score').length===2)
  const {records,ids:media}=await read()
  const r=records.find(row=>row.camera)
  assert.equal(r.puzzleId,'555')
  assert.equal(r.groupId,ids[2]);assert.equal(r.analysis,'none')
  assert(!r.result&&!r.stopCheck)
  assert.equal(r.media,'ready');assert.deepEqual(media,[r.record_id])
  await page.click('.score');await wait('.project-video')
  assert.equal(await count('[aria-label="重算模型"],#manualStop'),0)
  await close()
  await page.click('#usb');await wait('.camera-view');await clickName('断开相机')
  assert.equal(await page.evaluate(()=>testTrack.readyState),'ended')
  console.log('PASS camera fallback, redacted diagnostics, recording isolated across group switch',r.videoHealth.frames,'frames')
  // 模拟升级到没有某个插件的新构建。在本地保留原组，但不能拿三阶解释它。
  await page.evaluate(async()=>{
    const q=req=>new Promise((ok,no)=>{req.onsuccess=()=>ok(req.result);req.onerror=()=>no(req.error)})
    const db=await q(indexedDB.open('GodsEYE.modular.v1'))
    const tx=db.transaction(['settings'],'readwrite'),store=tx.objectStore('settings')
    const groups=await q(store.get('practiceGroups')),cfg=await q(store.get('cfg'))
    const id=crypto.randomUUID()
    store.put([...groups,{id,puzzleId:'uninstalled',name:'保留扩展',mode:'standard'}],'practiceGroups')
    store.put({...cfg,activeGroup:id,mode:'standard'},'cfg')
    await new Promise((ok,no)=>{tx.oncomplete=ok;tx.onerror=no})
    db.close()
  })
  await page.reload();await ready()
  assert.notEqual(await page.$eval('body',e=>e.dataset.puzzle),'uninstalled')
  assert.match(await text('#practiceGroup option:disabled'),/缺少 uninstalled/)
  await page.click('#newGroup');await input('#groupName','下一组');await page.click('#saveGroup')
  await page.waitForSelector('#dialog:not([open])')
  const remaining=await read()
  assert(remaining.groups.some(g=>g.puzzleId==='uninstalled'))
  assert.equal(remaining.records.length,records.length)
  console.log('PASS graceful startup with uninstalled project, previous groups preserved')
})
