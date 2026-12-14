import {run,pause} from './edge.mjs'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
await run('GodsEye-Wired-Blind.html',async page=>{
 await page.waitForSelector('#engineStatus[data-state=ready]',{timeout:32000})
 await page.evaluate(()=>{
  const input=document.createElement('input');input.type='file';input.id='fixtures';input.multiple=true;input.hidden=true;document.body.append(input)
  const devices=[{kind:'videoinput',deviceId:'fixture',label:'USB 测试视频'}]
  navigator.mediaDevices.enumerateDevices=async()=>devices
  const source=window.source=document.createElement('video')
  source.muted=true;source.playsInline=true;source.preload='auto'
  const canvas=document.createElement('canvas')
  canvas.width=640;canvas.height=360
  const ctx=canvas.getContext('2d',{alpha:false})
  navigator.mediaDevices.getUserMedia=async opts=>{
    if(opts.audio!==false)throw Error('no audio')
    const stream=canvas.captureStream(30)
    const track=stream.getVideoTracks()[0]
    const settings=track.getSettings()
    track.getSettings=()=>({...settings,deviceId:'fixture'})
    Object.defineProperty(track,'label',{value:devices[0].label})
    const timer=setInterval(()=>{
      if(!stream.active){clearInterval(timer);return}
      if(source.readyState>=2)ctx.drawImage(source,0,0)
      else ctx.fillRect(0,0,640,360)
    },31)
    return stream
  }
  window.loadFile=n=>new Promise((ok,no)=>{
    source.onloadeddata=()=>ok();source.onerror=no
    source.src=URL.createObjectURL(input.files[n])
  })
 })
 const ids=[0,1,2]
 await (await page.$('#fixtures')).uploadFile(...ids.map(n=>resolve('assets/test-'+n+'.mp4')))
 const button=async label=>{assert(await page.evaluate(label=>{
  const b=[...document.querySelectorAll('button')].find(node=>node.offsetWidth&&node.innerText.trim()===label)
  if(!b)return false;b.click();return true
 },label))}
 await page.evaluate(()=>loadFile(0))
 await page.click('#usb')
 await page.waitForSelector('#connectExternal:enabled',{timeout:5000})
 await page.click('#connectExternal')
 await page.waitForSelector('.camera-view',{timeout:8000})
 await button('返回计时器')
 await pause(600)
 await page.click('#newGroup')
 await page.type('#groupName','盲拧录像测试')
 await page.click('#saveGroup')
 await page.waitForSelector('#dialog:not([open])')
 const session=await page.$eval('#practiceGroup',e=>e.value)
 assert.notEqual(session,'blind')
 for(const i of ids){
  await page.evaluate(i=>loadFile(i),i)
  const meta=JSON.parse(readFileSync('assets/test-'+i+'.json'))
  await page.click('#paste')
  await page.$eval('#content textarea',(t,s)=>{t.value=s},meta.scramble)
  await button('应用打乱')
  await pause(240)
  await page.keyboard.press('Space')
  assert.equal(await page.$eval('body',e=>e.dataset.phase),'running')
  await page.evaluate(()=>source.play())
  await page.waitForFunction(t=>source.currentTime>=t,{timeout:16000,polling:12},meta.at)
  await page.keyboard.press('Space')
  assert.equal(await page.$eval('body',e=>e.dataset.phase),'idle')
  if(i===0){
   // 停表后还有 410 ms 录像尾段，立刻切到另一组，确认延迟保存和解算都跟随起表分组。
   await page.select('#practiceGroup','blind')
   await page.waitForFunction(()=>document.querySelector('#practiceGroup').value==='blind')
   await pause(900)
   assert.equal(await page.$$eval('.score',els=>els.length),0)
   await page.select('#practiceGroup',session)
  }
  await page.waitForFunction(n=>document.querySelectorAll('.score').length===n&&!document.querySelector('.score .busy'),{timeout:39000},i+1)
  await pause(600)
  const row=await page.evaluate(async()=>{
   const q=d=>new Promise((ok,no)=>{d.onsuccess=()=>ok(d.result);d.onerror=()=>no(d.error)})
   const db=await q(indexedDB.open('GodsEYE.modular.v1'))
   const rows=await q(db.transaction('rows').objectStore('rows').getAll())
   db.close()
   return rows.sort((a,b)=>b.num-a.num)[0]
  })
  const result=row.result
  console.log(i,row.analysis,row.stopCheck?.status,row.duration_ms.toFixed(1),'rec',row.videoHealth?.frames,'live',result?.info?.source,result?.info?.frames,result?.info?.drops,'ms',result?.feedback,result?.events?.map(e=>e.display).join(' '),result?.reason)
  assert.equal(row.groupId,session)
  assert.equal(row.groupNum,i+1)
  assert.equal(row.inspection_ms,0)
  assert.equal(row.dnf,i===1)
  assert.equal(result?.events?.map(e=>e.display).join(' '),i===1?meta.expected.split(' ').slice(0,12).join(' '):meta.expected)
  assert.equal(row.media,'ready')
 }
 console.log('live and recorder PASS')
})
