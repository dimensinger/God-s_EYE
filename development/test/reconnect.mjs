import {run,pause} from './edge.mjs'
import {readFileSync,writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
const variant=process.env.BASELINE?'before.html':'GodsEye-Wired-Blind.html'
const ids=[0,0,2,0,3,0]
await run(variant,async page=>{
 await page.waitForSelector('#engineStatus[data-state=ready]',{timeout:32000})
 await page.evaluate(()=>{
  const input=document.createElement('input');input.type='file';input.id='fixtures';input.multiple=true;input.hidden=true;document.body.append(input)
  const devices=[{kind:'videoinput',deviceId:'fixture',label:'USB 模拟输入'}]
  navigator.mediaDevices.enumerateDevices=async()=>devices
  const source=window.source=document.createElement('video')
  source.muted=true;source.playsInline=true;source.preload='auto'
  const canvas=document.createElement('canvas')
  canvas.width=1920;canvas.height=1080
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
      if(source.readyState>=2)ctx.drawImage(source,0,0,canvas.width,canvas.height)
      else ctx.fillRect(0,0,canvas.width,canvas.height)
    },31)
    return stream
  }
  window.loadFile=n=>new Promise((ok,no)=>{
    source.onloadeddata=()=>ok();source.onerror=no
    source.src=URL.createObjectURL(input.files[n])
  })
  window.startOther=async()=>{
    const config={codec:'avc1.640034',width:3840,height:2160,bitrate:23000000,framerate:60,latencyMode:'realtime',hardwareAcceleration:'prefer-hardware'}
    if(!(await VideoEncoder.isConfigSupported(config)).supported)return false
    const canvas=document.createElement('canvas');canvas.width=3840;canvas.height=2160
    const ctx=canvas.getContext('2d',{alpha:false})
    const stats=window.other={in:0,out:0}
    const enc=new VideoEncoder({output(){stats.out++},error(e){console.error(e)}})
    enc.configure(config)
    const timer=setInterval(()=>{
      if(enc.state!=='configured'||enc.encodeQueueSize>=4)return
      const i=stats.in++
      ctx.fillStyle='hsl('+i*16+' 70% 60%)';ctx.fillRect(15+(i*30)%2500,80,860,1900)
      const f=new VideoFrame(canvas,{timestamp:Math.round(i*1e6/60)})
      enc.encode(f,{keyFrame:i%60===0});f.close()
    },16)
    window.stopOther=()=>{clearInterval(timer);enc.close()}
    return true
  }
 })
 await (await page.$('#fixtures')).uploadFile(...[0,1,2,3].map(n=>resolve('assets/test-'+n+'.mp4')))
 const button=async label=>{assert(await page.evaluate(label=>{
  const b=[...document.querySelectorAll('button')].find(node=>node.offsetWidth&&node.innerText.trim()===label)
  if(!b)return false;b.click();return true
 },label))}
 const connect=async()=>{
   await page.click('#usb');await page.waitForSelector('#connectExternal:enabled',{timeout:5000})
   await page.click('#connectExternal');await page.waitForSelector('.camera-view',{timeout:8000})
   await button('返回计时器');await pause(600)
 }
 const disconnect=async()=>{
   await page.click('#usb');await page.waitForSelector('.camera-view')
   await button('断开相机');await pause(400)
 }
 const out=[]
 for(const [j,i] of ids.entries()){
  await page.evaluate(i=>loadFile(i),i)
  if(j===0)await connect()
  if(j===1||j===3){await disconnect();if(j===3)assert(await page.evaluate(()=>startOther()));await connect()}
  if(j===5)await page.evaluate(()=>stopOther())
  const meta=JSON.parse(readFileSync('assets/test-'+i+'.json'))
  const standard=j===0||j===1||j===3||j===5
  await page.select(process.env.BASELINE?'#trainingMode':'#practiceGroup',standard?'standard':'blind')
  await pause(180)
  await page.click('#paste')
  await page.$eval('#content textarea',(t,s)=>{t.value=s},meta.scramble)
  await button('应用打乱')
  await pause(200)
  await page.keyboard.press('Space')
  if(standard){
    assert.equal(await page.$eval('body',e=>e.dataset.phase),'inspection')
    await pause(2200)
    await page.keyboard.press('Space')
  }
  assert.equal(await page.$eval('body',e=>e.dataset.phase),'running')
  await page.evaluate(()=>source.play())
  await page.waitForFunction(t=>source.currentTime>=t,{timeout:22000,polling:12},meta.at)
  await page.keyboard.press('Space')
  assert.equal(await page.$eval('body',e=>e.dataset.phase),'idle')
  const row=await page.evaluate(async expected=>{
   const q=d=>new Promise((ok,no)=>{d.onsuccess=()=>ok(d.result);d.onerror=()=>no(d.error)})
   const db=await q(indexedDB.open('GodsEYE.modular.v1'))
   for(let k=0;k<450;k++){
     const rows=await q(db.transaction('rows').objectStore('rows').getAll())
     const r=rows.sort((a,b)=>b.num-a.num)[0]
     if(r?.num===expected&&r.media==='ready'&&!['queued','pending','working','none'].includes(r.analysis)){
       db.close();return r
     }
     await new Promise(ok=>setTimeout(ok,100))
   }
   db.close();throw Error('save timeout')
  },j+1)
  const r=row.result||{},live=r.liveInfo||(r.info?.source==='live'?r.info:{})
  const stats={num:row.num,mode:row.mode,analysis:row.analysis,live:live.frames,drop:live.drops,other:await page.evaluate(()=>window.other||null),file:row.videoHealth}
  out.push(stats)
  console.log(JSON.stringify(stats));writeFileSync('assets/'+variant+'-reconnect.json',JSON.stringify(out,null,2))
  assert.equal(row.num,j+1)
  if(!process.env.BASELINE){
    const h=row.videoHealth
    assert.equal(h.issue,'')
    assert.equal(h.capture.received,h.frames)
    assert.equal(h.capture.encoded,h.frames)
    assert.equal(h.capture.drops,0)
    assert(h.hz>22)
    if(!standard){assert.equal(r?.events?.map(e=>e.display).join(' '),meta.expected)}
    const video=await page.evaluate(async id=>{
      const q=d=>new Promise((ok,no)=>{d.onsuccess=()=>ok(d.result);d.onerror=()=>no(d.error)})
      const db=await q(indexedDB.open('GodsEYE.modular.v1'))
      const file=await q(db.transaction('media').objectStore('media').get(id))
      db.close()
      const v=document.createElement('video')
      v.muted=true
      const url=URL.createObjectURL(file)
      try{
        await new Promise((ok,no)=>{v.onloadeddata=ok;v.onerror=no;v.src=url})
        await new Promise((ok,no)=>{v.onseeked=ok;v.onerror=no;v.currentTime=v.duration*.8})
        return [v.videoWidth,v.videoHeight,v.readyState>=2,Math.abs(v.duration*.8-v.currentTime)<.05]
      }finally{v.removeAttribute('src');v.load();URL.revokeObjectURL(url)}
    },row.record_id)
    assert.deepEqual(video,[1920,1080,true,true])
    if(j===3){
      await page.click('.score')
      await page.waitForSelector('.source-info')
      assert.match(await page.$eval('.source-info',e=>e.textContent),/录像排队/)
      await page.keyboard.press('Escape');await pause(200)
    }
  }
 }
 console.log('reconnect PASS')
})
