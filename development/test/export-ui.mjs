// 命令行传入本地录像清单、已测量的姿态目录、导出目录。只在隔离的离线测试浏览器中运行。
import {run,pause} from './edge.mjs'
import {readFileSync,mkdirSync,readdirSync,statSync} from 'node:fs'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
import {analyze,solved} from '../src/adapters/puzzles/333/review/phases.js'
import {relativePath} from '../src/adapters/puzzles/333/review/relative.js'
import {animationPlan,reconstruction} from '../src/adapters/puzzles/333/review/export-path.js'
const [folder,source,dest,target='GodsEye-Wired-Blind.html']=process.argv.slice(2)
const r=JSON.parse(readFileSync(resolve(folder,'edge22.json'))).find(x=>x.num===5)
const v=JSON.parse(readFileSync(resolve(source,'edge-05.json')))
globalThis.GE_PHASES=JSON.parse(readFileSync('src/data/phases.json','utf8'))
const {initial,scramble,duration_ms,mode,events,videoSeconds,num,sync}=r
const phases=await analyze(initial,events,duration_ms,r.bottom)
const row={record_id:crypto.randomUUID(),mode,num,stopped_at:Date.now(),duration_ms,sync,
  analysis:'ready',media:'none',initial,scramble,videoSeconds,tps:phases.tps,camera:'usb',cameraSide:'left',
  result:{ok:true,events,phases,viewTrace:v.viewTrace,final:solved}}
const expected=relativePath(row,{notation:'r'})
const plan=animationPlan(row,expected)
const dir=resolve(dest)
mkdirSync(dir,{recursive:true})
assert.equal(readdirSync(dir).length,0,'请指定空输出目录')
await run(target,async(page,browser)=>{
 page.setDefaultTimeout(18000)
 const cdp=await browser.target().createCDPSession()
 await cdp.send('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:dir})
 const engine=()=>page.waitForSelector('#engineStatus[data-state=ready]',{timeout:35000})
 const val=s=>page.$eval(s,x=>x.value)
 const text=s=>page.$eval(s,x=>x.innerText)
 const check=s=>page.waitForSelector(s,{visible:true})
 const click=async s=>{await check(s);await page.click(s)}
 const shot=async name=>{if(process.env.UI_SHOTS)await page.screenshot({path:resolve(process.env.UI_SHOTS,name+'.png')})}
 const pick=async(s,v)=>{await click(s+' button[value="'+v+'"]');await check(s+' button[value="'+v+'"][aria-pressed=true]')}
 const copy=async()=>{await page.evaluate(()=>window.copied=null);await click('#copyReplay');await page.waitForFunction(()=>!!window.copied);return page.evaluate(()=>window.copied)}
 const snapshot=()=>page.$eval('.export-preview canvas',e=>e.toDataURL('image/png').length)
 const noOverflow=async s=>assert(await page.$eval(s,e=>e.scrollWidth<=e.clientWidth+1),s+' overflow')
 const captured=async ext=>{
   const begin=Date.now()
   await click('#saveModel')
   await page.waitForFunction(()=>document.querySelector('.export-state')?.textContent.startsWith('已生成')||!!document.querySelector('.export-dialog .dialog-alert')?.textContent,{timeout:160000})
   assert.equal(await text('.export-dialog .dialog-alert'),'')
   for(let i=0;i<140;i++){
     const file=readdirSync(dir).find(k=>k.endsWith('.'+ext))
     if(file){
       console.log(file,statSync(resolve(dir,file)).size,'bytes',Date.now()-begin,'ms',await text('.export-spec'))
       return
     }
     await pause(100)
   }
   throw Error('文件未下载')
 }
 await engine()
 await page.evaluate(async row=>{
   const q=req=>new Promise((yes,no)=>{req.onsuccess=()=>yes(req.result);req.onerror=()=>no(req.error)})
   const db=await q(indexedDB.open('GodsEYE.modular.v1'))
   if(await q(db.transaction('rows').objectStore('rows').count()))throw Error('Refuse to modify nonempty test database')
   const tx=db.transaction(['rows','settings'],'readwrite')
   tx.objectStore('rows').add(row)
   tx.objectStore('settings').put({mode:'standard',activeGroup:'standard',wideNotation:'r'},'cfg')
   await new Promise((ok,no)=>{tx.oncomplete=ok;tx.onerror=no});db.close()
 },row)
 await page.reload()
 await engine()
 await page.evaluate(()=>Object.defineProperty(navigator,'clipboard',{value:{writeText:async s=>window.copied=s}}))
 await click('.score');await check('#viewMode')
 await shot('export-header')
 assert.equal(await copy(),reconstruction(row,expected))
 assert((await text('#viewMode')).includes('白顶绿前'))
 await pick('#viewMode','original')
 assert.equal(await copy(),reconstruction(row))
 await click('#exportModel')
 await check('#exportView')
 assert.equal(await val('#exportView'),'left')
 assert((await text('.export-spec')).includes('黄顶橙前'))
 const first=await snapshot()
 for(const side of ['right','front','back','absolute']){
   await page.select('#exportView',side)
   const pic=await snapshot()
   assert.notEqual(first,pic)
   assert(pic>1000)
   assert.equal(await text('.export-dialog .dialog-alert'),'')
 }
 assert((await text('.export-spec')).includes('白顶绿前'))
 await page.select('#exportView','left')
 assert.equal(await snapshot(),first)
 await pick('#exportStyle','shadow')
 assert.notEqual(await snapshot(),first)
 await pick('#exportStyle','full')
 await pick('#exportFormat','mp4')
 await shot('export-mp4')
 console.log('clipboard, orientation, full, shadow, expected seconds',plan.duration)
 await captured('mp4')
 await pick('#exportFormat','gif')
 await pick('#exportStyle','shadow')
 await page.$eval('.export-range',e=>{e.value='0';e.dispatchEvent(new Event('input'))})
 await shot('export-gif')
 await captured('gif')
 await page.click('.export-title .icon')
 await check('#viewMode button[value="original"][aria-pressed=true]')
 await pick('#viewMode','relative')
 await page.setViewport({width:390,height:844})
 await noOverflow('#dialog')
 await shot('export-small')
 await click('#exportModel')
 await check('#modelExport')
 await noOverflow('#modelExport')
 await shot('export-small-panel')
 await pick('#exportFormat','gif')
 await click('#saveModel')
 await page.waitForFunction(()=>document.querySelector('.export-progress').value>.03)
 await click('.export-footer .light')
 await page.waitForFunction(()=>document.querySelector('.export-state').textContent==='已停止')
 await page.keyboard.press('Escape')
 await page.waitForSelector('#modelExport',{hidden:true})
 await click('#dismiss')
 assert.equal(await page.$('.replay-actions'),null)
 assert.equal(readdirSync(dir).length,2)
 console.log('PASS desktop, mobile, cancellation, cleanup')
 // 用隔离配置检查无 H.264 编码器和无 WebGL2 的环境，保持正式浏览器不变。
 await page.evaluateOnNewDocument(()=>{
   Object.defineProperty(window,'VideoEncoder',{value:undefined,configurable:true})
   const context=HTMLCanvasElement.prototype.getContext
   HTMLCanvasElement.prototype.getContext=function(k,...a){return k==='webgl2'?null:context.call(this,k,...a)}
 })
 await page.reload()
 await engine()
 await click('.score')
 await check('#reviewSide')
 await page.select('#reviewSide','right')
 await page.waitForFunction(()=>document.querySelector('#reviewHold')?.options[0]?.text.includes('黄顶红前'))
 await click('#exportModel')
 await check('#exportFormat button[value="gif"][aria-pressed=true]')
 assert.equal(await val('#exportView'),'right')
 assert(await page.$eval('#exportFormat button[value="mp4"]',b=>b.disabled))
 assert(await snapshot()>10000)
 await page.select('#exportView','absolute')
 await page.keyboard.press('Escape')
 await page.waitForSelector('#modelExport',{hidden:true})
 assert.equal(await val('#reviewSide'),'right')
 console.log('PASS GIF fallback, Canvas, default selected camera, temporary override')
})
