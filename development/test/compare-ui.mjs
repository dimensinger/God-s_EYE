// 隔离浏览器，使用第 5 把原片副本及测量结果，不接触浏览器正式数据。
import {run,pause} from './edge.mjs'
const catalog=JSON.parse(readFileSync('assets/private/cases.json'))
import {analyze,solved} from '../src/adapters/puzzles/333/review/phases.js'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
const [folder,poses,html='GodsEye-Wired-Blind.html']=process.argv.slice(2)
const r=JSON.parse(readFileSync(resolve(folder,'edge22.json'))).find(s=>s.num===5)
assert.equal(r.file,'edge-05.mp4')
const {viewTrace}=JSON.parse(readFileSync(resolve(poses,'edge-05.json')))
globalThis.GE_PHASES=JSON.parse(readFileSync('src/data/phases.json','utf8'))
const {initial,events,duration_ms,sync,options,videoSeconds,mode,scramble,num,mirror}=r
const phases=await analyze(initial,events,duration_ms,r.bottom)
const row={initial,duration_ms,sync,mode,scramble,options,videoSeconds,num,analysis:'ready',camera:'usb',cameraSide:'left',media:'ready',bytes:r.bytes,tps:phases.tps,
  stopped_at:Date.now(),record_id:crypto.randomUUID(),result:{ok:true,events,phases,final:solved,mirror,viewTrace}}
const at=name=>events[phases.chapters.find(c=>c.name===name).start-1].sec
await run(html,async page=>{
 page.setDefaultTimeout(12000)
 const ready=()=>page.waitForSelector('#engineStatus[data-state=ready]',{timeout:45000})
 const shot=async name=>{if(process.env.UI_SHOTS)await page.screenshot({path:resolve(process.env.UI_SHOTS,name+'.png')})}
 const requests=[]
 page.on('request',r=>{if(r.url().includes('GodsEye100/'))requests.push(r.url())})
 await ready()
 await page.evaluate(()=>{const input=document.createElement('input');input.id='example';input.type='file';document.body.append(input)})
 await (await page.$('#example')).uploadFile(resolve(folder,r.file))
 await page.evaluate(async row=>{
   const q=req=>new Promise((yes,no)=>{req.onsuccess=()=>yes(req.result);req.onerror=()=>no(req.error)})
   const db=await q(indexedDB.open('GodsEYE.modular.v1'))
   if(await q(db.transaction('rows').objectStore('rows').count()))throw Error('Refuse to modify nonempty test database')
   const tx=db.transaction(['rows','settings','media'],'readwrite')
   tx.objectStore('rows').add(row)
   tx.objectStore('media').put(document.querySelector('#example').files[0],row.record_id)
   tx.objectStore('settings').put({mode:'standard',activeGroup:'standard'},'cfg')
   await new Promise((ok,no)=>{tx.oncomplete=ok;tx.onerror=no});db.close()
 },row)
 await page.reload();await ready()
 const check=s=>page.waitForSelector(s,{visible:true})
 const click=async s=>{await check(s);await page.click(s)}
 const loc=()=>page.$eval('.seek',e=>Number(e.value))
 const button=k=>'.ll-compare[data-stage='+k+']'
 const pin=(side,k)=>'.ll-pane:'+side+'-of-type .ll-pin[data-stage='+k+'] span'
 const videos=()=>page.$$eval('.ll-screen video',v=>v.map(e=>({src:e.currentSrc,t:e.currentTime,duration:e.duration,paused:e.paused})))
 const settled=()=>page.waitForFunction(()=>[...document.querySelectorAll('.ll-screen video')].every(v=>v.readyState>=2&&!v.seeking)&&!document.querySelector('.ll-wait:not([hidden])'))
 const aligned=async(t,s)=>{
   await settled()
   const v=await videos()
   assert.equal(v.length,2)
   assert(Math.abs(v[0].t-t)<.015&&Math.abs(v[1].t-s)<.015,JSON.stringify(v))
   assert(v[0].paused&&v[1].paused)
   return v
 }
 await click('.score');await check('#wideNotation')
 await check('.track .ll-scale')
 await page.focus('.track .seek')
 const before=await loc()
 await page.keyboard.press('ArrowRight')
 assert(Math.abs(await loc()-before-.1)<.001)
 assert.deepEqual(await page.$$eval('.ll-compare',l=>l.map(e=>e.textContent)),['高手实例','高手实例'])
 assert.deepEqual(await page.$$eval('.ll-compare',l=>l.map(e=>e.dataset.stage)),['OLL','PLL'])
 await click('.ll-row .chapter')
 assert(Math.abs(await loc()-at('OLL'))<.03)
 assert.deepEqual(requests,[])
 await page.waitForFunction(()=>document.querySelector('.screen video')?.readyState>=2&&!document.querySelector('.screen video').seeking)
 await shot('ll-review')
 const prior=await loc()
 await click(button('OLL'))
 await check('.ll-dialog[open]')
 await settled()
 const formula=()=>page.$eval('.ll-formula code',e=>e.textContent)
 assert.equal(await formula(),"R' U2 L U L' U R")
 assert.equal(await page.$eval('.ll-hold',e=>e.textContent),'蓝顶黄前')
 assert((await page.$eval('.ll-formula-head',e=>e.textContent)).includes("预转 B'"))
 if(process.env.NO_LIBRARY){
   await check('.ll-error')
   assert((await page.$eval('.ll-error',e=>e.textContent)).includes('GodsEye100'))
   await page.keyboard.press('Escape')
   await check('#dialog[open]')
   console.log('reference folder missing: handled')
   return
 }
 const v=await aligned(at('OLL'),3.36)
 assert(v[1].src.endsWith('/GodsEye100/097.mp4'))
 assert(v[0].src.startsWith('blob:'))
 assert(v[0].duration>at('PLL')&&v[1].duration>5.8)
 assert.deepEqual(await page.$$eval('.ll-pane h2',l=>l.map(e=>e.textContent)),['我的','Andrew Y.Feng'])
 assert.equal(await page.$$eval('.ll-pin',l=>l.length),4)
 console.log('OLL',v)
 await shot('ll-compare')
 await page.keyboard.press('Space')
 await page.waitForFunction(()=>[...document.querySelectorAll('.ll-screen video')].every(v=>!v.paused))
 await page.keyboard.press('Space')
 await page.evaluate(()=>Object.defineProperty(navigator,'clipboard',{value:{writeText:async v=>window.copied=v}}))
 await click('.ll-copy')
 assert.equal(await page.evaluate(()=>window.copied),await formula())
 for(const side of ['first','last']){
   const css='.ll-pane:'+side+'-of-type'
   const canvas=await page.$(css+' .ll-scale')
   const b=await canvas.boundingBox()
   const duration=await page.$eval(css+' video',e=>e.duration)
   assert(await canvas.evaluate(e=>e.width>220&&e.getContext('2d').getImageData(0,0,e.width,1).data.some(v=>v)))
   await page.mouse.move(b.x+b.width*2.3/duration,b.y+9)
   assert.equal(await page.$eval(css+' .ll-hint',e=>e.innerText),'2.3')
   await page.mouse.down()
   await page.mouse.move(b.x+b.width*2.7/duration,b.y+9,{steps:4})
   await page.mouse.up()
   assert(await page.$eval(css+' input',e=>document.activeElement===e))
   const now=()=>page.$eval(css+' input',e=>Number(e.value))
   assert(Math.abs(await now()-2.7)<.001)
   await page.keyboard.press('ArrowRight')
   assert(Math.abs(await now()-2.8)<.001)
   await page.keyboard.press('ArrowLeft')
   assert(Math.abs(await now()-2.7)<.001)
 }
 console.log('expert formula, copy, both time scales, scrubbing and 0.1s keys passed')
 await click(pin('first','OLL'));await click(pin('last','OLL'))
 await aligned(at('OLL'),3.36)
 await click(pin('first','PLL'));await aligned(at('PLL'),3.36)
 assert.equal(await formula(),"R' U2 L U L' U R")
 await click(pin('last','PLL'));await aligned(at('PLL'),4.2)
 assert.equal(await formula(),"R U' R' D R U R' D2 L' U L D L' U' L")
 await click(pin('first','OLL'));await click(pin('last','OLL'))
 await aligned(at('OLL'),3.36)
 await page.select('.ll-pane:first-of-type select','0.5')
 await click('.ll-pane:last-of-type .ll-play')
 await page.waitForFunction(()=>document.querySelector('.ll-pane:last-of-type video').currentTime>4.35)
 await click('.ll-pane:last-of-type .ll-play')
 const played=await videos()
 assert(played[0].paused&&played[1].paused&&Math.abs(played[0].t-at('OLL'))<.02)
 await page.$eval('.ll-pane:last-of-type input',el=>{el.value=0;el.dispatchEvent(new Event('input'))})
 await aligned(at('OLL'),0)
 await page.keyboard.press('Escape')
 assert(!await page.$('.ll-dialog'))
 await check('#dialog[open]')
 assert.equal(await loc(),prior)
 await click('#viewMode button[value=original]');await check('#viewMode button[aria-pressed=true][value=original]')
 await click(button('PLL'))
 const second=await aligned(at('PLL'),5.44)
 assert.equal(await formula(),"R' U R' D2 R U' R' D2 R2")
 assert(second[1].src.endsWith('/GodsEye100/074.mp4'))
 console.log('PLL',second)
 await page.setViewport({width:390,height:844})
 await pause(100)
 await shot('ll-mobile')
 assert(await page.$eval('.ll-dialog',e=>e.scrollWidth<=e.clientWidth+1))
 assert(await page.$$eval('.ll-rail',rails=>rails.every(el=>{
   const marks=[...el.querySelectorAll('.ll-pin span')].map(e=>e.getBoundingClientRect())
   return marks[0].right<=marks[1].left
 })))
 await click('.ll-close')
 assert(!await page.$('.ll-dialog'))
 await check('#dialog[open]')
 assert(requests.every(url=>/(097|074)\.mp4$/.test(url)))
 await page.evaluate(async id=>{
   const q=req=>new Promise((yes,no)=>{req.onsuccess=()=>yes(req.result);req.onerror=()=>no(req.error)})
   const db=await q(indexedDB.open('GodsEYE.modular.v1'))
   const tx=db.transaction(['rows','media'],'readwrite')
   const r=await q(tx.objectStore('rows').get(id))
   tx.objectStore('rows').put({...r,media:'none',bytes:0})
   tx.objectStore('media').delete(id)
   await new Promise((ok,no)=>{tx.oncomplete=ok;tx.onerror=no});db.close()
 },row.record_id)
 await page.reload();await ready();await click('.score');await click(button('OLL'))
 await check('.ll-model canvas')
 await click(pin('first','PLL'))
 await click('.ll-pane:first-of-type .ll-play')
 await pause(150)
 assert(await page.$eval('.ll-pane:first-of-type input',e=>Number(e.value)>0))
 await page.keyboard.press('Escape')
 assert(!await page.$('.ll-dialog'))
 console.log('independent nodes, full playback, model fallback, ESC and X passed')
 if(process.env.CATALOG_TEST){
   const results=await page.evaluate(async rows=>{
     const check=r=>new Promise((ok,no)=>{
       const v=document.createElement('video')
       v.muted=true
       const timer=setTimeout(()=>no(Error('timeout '+r.id)),10000)
       v.onerror=()=>no(Error('unreadable '+r.id))
       v.onloadedmetadata=()=>{v.currentTime=r.PLL?.at||r.solve/2000}
       v.onseeked=()=>{
         clearTimeout(timer)
         ok(v.duration>(r.PLL?.at||0)&&v.videoWidth===1280&&v.videoHeight===720)
         v.removeAttribute('src');v.load()
       }
       v.src='GodsEye100/'+r.id+'.mp4'
     })
     const verified=[]
     for(let i=0;i<rows.length;i+=4)verified.push(...await Promise.all(rows.slice(i,i+4).map(check)))
     return verified
   },catalog)
   assert.equal(results.filter(Boolean).length,100)
   console.log('all 100 full videos loaded and seeked offline')
 }
})
