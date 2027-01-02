// 竖画面连接、预览、录像、识别、复盘走完一把，以及开不了竖画面时退到横的。只用假相机，按请求的规格给画面。
import {run,pause} from './edge.mjs'
import assert from 'node:assert/strict'

await run(process.env.GE_HTML||'dist/GodsEYE.html',async(page,browser)=>{
  page.setDefaultTimeout(20000)
  const lab=await browser.newPage();await lab.goto(page.url().replace(/[^/]+$/,'portrait.html'));await lab.evaluate(()=>init())
  // 魔方宽 200 像素，靠近下边，和真机上的坐姿相同。
  assert.deepEqual(await lab.evaluate(()=>trial({w:1080,h:1920,size:200,y:.84})),{ok:true})
  const movie=await lab.evaluate(async()=>({at:window.movie.at,moves:window.movie.moves,scramble:window.movie.scramble,
    data:await new Promise(ok=>{const r=new FileReader;r.onload=()=>ok(r.result.split(',')[1]);r.readAsDataURL(window.movie.file)})}))
  await lab.close()
  await page.bringToFront()
  const ready=()=>page.waitForSelector('#practiceGroup:enabled')
  await ready();await page.select('#practiceGroup','standard');await page.waitForSelector('#engineStatus[data-state=ready]',{timeout:45000})
  await page.evaluate(async data=>{
    const v=document.createElement('video');v.muted=true
    v.src=URL.createObjectURL(new Blob([Uint8Array.from(atob(data),c=>c.charCodeAt(0))],{type:'video/mp4'}))
    await new Promise(ok=>v.onloadeddata=ok)
    // native 是相机自己的规格，held 是别的页面正占着的规格，此时浏览器只肯给这一种。
    const s=window.scene={movie:v,opened:[],asked:0,label:'MacBook Pro Camera',native:['1920x1080','1552x1552','1328x1760','1080x1920'],held:null}
    const max=i=>Math.max(...s.native.map(n=>Number(n.split('x')[i])))
    navigator.mediaDevices.enumerateDevices=async()=>[{kind:'videoinput',deviceId:'cam',label:s.label,getCapabilities:()=>({width:{max:max(0)},height:{max:max(1)}})}]
    navigator.mediaDevices.getUserMedia=async({audio,video})=>{
      if(audio!==false)throw Error('no audio')
      s.asked++
      const exact=video.width.exact,w=exact||video.width.ideal,h=exact?video.height.exact:video.height.ideal,name=w+'x'+h
      if(exact&&(video.resizeMode?.exact!=='none'||!s.native.includes(name)||s.held&&s.held!==name))throw new DOMException('','OverconstrainedError')
      s.opened.push(name)
      const c=document.createElement('canvas');c.width=w;c.height=h
      const g=c.getContext('2d',{alpha:false}),stream=c.captureStream(30),track=stream.getVideoTracks()[0],settings=track.getSettings(),stop=track.stop.bind(track)
      track.getSettings=()=>({...settings,width:w,height:h,deviceId:'cam'});Object.defineProperty(track,'label',{value:s.label})
      const timer=setInterval(()=>{g.fillStyle='#77736b';g.fillRect(0,0,w,h);if(h>w)g.drawImage(v,0,0,w,h)},31)
      track.stop=()=>{clearInterval(timer);stop()}
      return stream
    }
  },movie.data)
  const opened=()=>page.evaluate(()=>scene.opened.splice(0)),set=v=>page.evaluate(v=>Object.assign(scene,v),v)
  const close=async()=>{await page.evaluate(()=>document.querySelector('#dismiss').click());await page.waitForSelector('#dialog:not([open])')}
  const drop=async()=>{await page.click('#usb');await page.waitForSelector('.camera-view');await page.evaluate(()=>[...document.querySelectorAll('.camera-box .actions')].at(-1).children[1].click());await page.waitForSelector('#dialog:not([open])')}
  const connect=async(spec,button='#connectUSB')=>{
    await page.click('#usb');await page.waitForSelector('#connectUSB:enabled')
    await page.waitForFunction(()=>document.querySelector('#cameraList').value)
    const was=await page.$eval('#usbFormat',e=>e.value)
    if(spec)await page.select('#usbFormat',spec)
    await page.click(button);await page.waitForSelector('.camera-view')
    return was
  }
  // 列表第一项的写法。没连过只写自动，连过写上次实际挑中的。
  const auto=async()=>{
    await page.click('#usb');await page.waitForFunction(()=>document.querySelector('#cameraList')?.value)
    const text=await page.$eval('#usbFormat option',o=>o.textContent);await close();return text
  }
  const message=()=>page.$eval('.camera-box~.note',e=>e.textContent)
  // 一、点内置摄像头，默认就是 1080×1920，只开一次。整幅显示，不裁不拉伸。
  assert.equal(await auto(),'自动')
  assert.equal(await connect(null,'#connectBuiltin'),'auto');assert.deepEqual(await opened(),['1080x1920'])
  const plain=await message();assert.match(await page.$eval('.camera-name small',e=>e.textContent),/1080 × 1920/)
  assert.equal(await page.$eval('.camera-view video',v=>getComputedStyle(v).objectFit),'contain')
  if(process.env.GE_SHOTS)await page.screenshot({path:process.env.GE_SHOTS+'/portrait-view.png'})
  await close();if(process.env.GE_SHOTS)await page.screenshot({path:process.env.GE_SHOTS+'/portrait-main.png'})
  // 二、录像、实时识别、复盘。
  await page.click('#paste');await page.$eval('#content textarea',(t,s)=>{t.value=s},movie.scramble);await page.click('#content .primary')
  await page.waitForSelector('#dialog:not([open])')
  await page.keyboard.press('Space');await pause(500);await page.keyboard.press('Space');await page.evaluate(()=>scene.movie.play())
  await page.waitForFunction(t=>scene.movie.currentTime>=t,{polling:15,timeout:15000},movie.at);await page.keyboard.press('Space')
  await page.waitForFunction(()=>document.querySelector('.score')&&!document.querySelector('.score .busy'),{timeout:60000});await pause(500)
  const row=await page.evaluate(async()=>{
    const q=d=>new Promise((ok,no)=>{d.onsuccess=()=>ok(d.result);d.onerror=()=>no(d.error)}),db=await q(indexedDB.open('GodsEYE.modular.v1')),t=db.transaction(['rows','media'])
    const [r]=await q(t.objectStore('rows').getAll()),file=await q(t.objectStore('media').get(r.record_id)),v=document.createElement('video');db.close()
    v.src=URL.createObjectURL(file);await new Promise(ok=>v.onloadedmetadata=ok)
    return {ok:r.result?.ok,reason:r.result?.reason,moves:r.result?.events?.length,size:v.videoWidth+'x'+v.videoHeight,frames:r.videoHealth?.frames,drops:r.videoHealth?.capture?.drops,source:r.result?.info?.source}
  })
  console.log(row);assert(row.ok&&row.moves===movie.moves&&row.size==='1080x1920'&&!row.drops)
  await page.click('.score');await page.waitForSelector('.phase-row');await pause(300)
  assert.equal(await page.$eval('.screen video',v=>v.videoWidth+'x'+v.videoHeight),'1080x1920')
  if(process.env.GE_SHOTS)await page.screenshot({path:process.env.GE_SHOTS+'/portrait-review.png'})
  await close();await drop()
  assert.equal(await auto(),'自动（1080×1920 竖画面）')
  // 三、竖画面被占着，悄悄退到横的，说明文字和平时一样。放开后下次又是竖的。
  await set({held:'1920x1080'});await opened();await connect();assert.deepEqual(await opened(),['1920x1080']);assert.equal(await message(),plain)
  assert(await page.$eval('#toast',e=>e.hidden));await close();await drop()
  assert.equal(await auto(),'自动（1080p）')
  await set({held:null});await connect();assert.deepEqual(await opened(),['1080x1920']);await close();await drop();assert.equal(await auto(),'自动（1080×1920 竖画面）')
  // 四、手动选过的按相机记住。选的开不出来也照样往下退。改回自动又是竖的。
  assert.equal(await connect('1552x1552x30'),'auto');assert.deepEqual(await opened(),['1552x1552']);await close();await drop()
  // 手动选的不改自动后面写的。
  assert.equal(await auto(),'自动（1080×1920 竖画面）')
  assert.equal(await connect(),'1552x1552x30');assert.deepEqual(await opened(),['1552x1552']);await close();await drop()
  await set({native:['1920x1080','1080x1920']});await connect();assert.deepEqual(await opened(),['1080x1920']);await close();await drop()
  assert.equal(await connect('auto'),'1552x1552x30');assert.deepEqual(await opened(),['1080x1920']);await close();await drop()
  // 五、别的相机同一套规则，且不受上一台的选择影响。
  for(const [native,want] of [[['1920x1080','1280x720','1280x960'],'1280x960'],[['1920x1080','1280x720'],'1920x1080'],[['1920x1080','720x1280'],'720x1280']]){
    await set({label:'USB webcam',native});if(want==='1280x960')assert.equal(await auto(),'自动')
    assert.equal(await connect(),'auto');assert.deepEqual(await opened(),[want]);await close();await drop()
    assert.equal(await auto(),{'1280x960':'自动（1280×960）','1920x1080':'自动（1080p）','720x1280':'自动（720×1280 竖画面）'}[want])
  }
  // 六、规格列表标明竖和方。
  await set({label:'MacBook Pro Camera'});await page.click('#usb');await page.waitForFunction(()=>document.querySelector('#cameraList')?.value)
  const list=await page.$$eval('#usbFormat option',v=>v.map(o=>o.textContent));console.log(list.join(' | '))
  assert(list[0]==='自动（1080×1920 竖画面）'&&list.includes('1080×1920 竖画面 · 30 FPS')&&list.includes('1552×1552 方画面 · 30 FPS'));await close()
  console.log('PASS portrait capture, live detection, reconstruction, silent fallback, per-camera choice')
})
