// Exercise the real timer, camera and storage against deterministic worker observations.
import assert from 'node:assert/strict'
import {run,pause} from './edge.mjs'
import physics from '../src/vendor/min2phase.js'

const scramble="R U2 F' L D R' B2 U F L'"
const expected=physics.fromScramble(scramble)
const other=physics.fromScramble("R U2 B L D R' B2 U F L'")
await run('GodsEye-Wired-Blind.html',async page=>{
  page.setDefaultTimeout(15000)
  await page.evaluateOnNewDocument(()=>{
    window.Worker=class{
      postMessage({type,id,image,stamp,opts}){
        image?.close()
        if(type==='init')window.observer??=this
        const value=type==='init'?{provider:'wasm'}:type==='preview'?{grid:null,points:[],stamp,session:opts.session}:null
        queueMicrotask(()=>this.onmessage({data:{type:'done',id,value}}))
      }
      terminate(){}
    }
  })
  await page.reload()
  const phase=()=>page.$eval('body',e=>e.dataset.phase)
  const closed=()=>page.waitForSelector('#dialog:not([open])')
  const press=()=>page.keyboard.press('Space')
  await page.waitForSelector('#practiceGroup:enabled')
  await page.select('#practiceGroup','standard')
  await page.waitForSelector('body[data-practice=standard] #engineStatus[data-state=ready]')
  await page.click('#usb');await page.waitForSelector('#connectUSB:enabled')
  await page.click('#connectUSB');await page.waitForSelector('.camera-view')
  await page.click('#dismiss');await closed()
  await page.click('#paste')
  await page.$eval('#content textarea',(e,s)=>e.value=s,scramble)
  await page.click('#content .primary');await closed()
  const show=state=>page.evaluate(state=>{
    const grid=new Float32Array(324)
    if(state)for(let i=0;i<27;i++)grid[6*i+'URFDLB'.indexOf(state[i])]=.9
    const end=performance.now()/1000
    for(let i=10;i>=0;i--)window.observer.onmessage({data:{type:'points',points:[],grid,stamp:end-i*.1,live:false}})
  },state)
  const empty=()=>page.evaluate(async()=>{
    const get=req=>new Promise((resolve,reject)=>{req.onsuccess=()=>resolve(req.result);req.onerror=()=>reject(req.error)})
    const db=await get(indexedDB.open('GodsEYE.modular.v1'))
    const tx=db.transaction(['rows','media']),counts=await Promise.all(['rows','media'].map(k=>get(tx.objectStore(k).count())))
    db.close();return counts
  })
  await show(other);await press()
  assert.equal(await phase(),'idle')
  assert.equal(await page.$eval('#verification',e=>e.dataset.status),'misscramble')
  await page.click('#language button[lang=en]')
  assert.equal(await page.$eval('#verification',e=>e.textContent),'Misscramble detected')
  await page.click('#language button[lang=zh]')
  await show(expected);await press()
  assert.equal(await phase(),'inspection')
  await pause(1150);await show(other)
  assert.equal(await phase(),'idle')
  assert.deepEqual(await empty(),[0,0])
  await pause(800);await show(null);await press()
  assert.equal(await phase(),'inspection')
  await page.keyboard.press('Escape')
  await page.click('#settings')
  await page.click('#blockWrong');await page.click('#content .primary');await closed()
  await show(other);await press()
  assert.equal(await phase(),'inspection')
  await page.keyboard.press('Escape')
  await page.click('#track');await page.waitForSelector('#track[aria-checked=true]')
  await page.reload();await page.waitForSelector('#practiceGroup:enabled')
  assert.equal(await page.$eval('#track',e=>e.getAttribute('aria-checked')),'true')
  await page.click('#settings');assert.equal(await page.$eval('#blockWrong',e=>e.checked),false)
  assert.deepEqual(await empty(),[0,0])
  console.log('PASS block, translated warning, correction, cancel during inspection, lost view, settings and discarded media')
})
