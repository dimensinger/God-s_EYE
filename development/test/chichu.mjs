import {run,pause} from './edge.mjs'
import assert from 'node:assert/strict'
import {validScheme,defaultScheme,codeCells,sticker,stickerIndex,letterPlans,labelAt,basis} from '../src/adapters/puzzles/333/blind/bld-cube.js'
import {planName} from '../src/local/labels.js'
import {example} from '../src/adapters/puzzles/333/blind/bld-examples.js'
import {parseBackup} from '../src/storage/archive.js'
const expected={edge:'EGAC DTLX BQJS HZPR FWNY IOMK',corner:'DGJA ECMQ BLYN KISZ HFPT WXRO'}
const plan=letterPlans.chichu
const chi=validScheme({...defaultScheme(),front:'R',edge:[...plan.edge],corner:[...plan.corner]})
const net={L:['EDC','X.T','QLM'],F:['BBL','S.Q','NJY'],R:['KHI','R.Z','ZPS'],U:['DEG','C.G','AAJ'],D:['WIX','K.O','OMR'],B:['PNT','W.Y','FFH']}
const colors='DFRUBL'
assert.equal(basis(chi).colors.join(''),colors)
for(const [n,f] of Array.from('URFDLB').entries()){
  const grid=net[f].join('')
  for(let j=0;j<9;j++){
    if(j===4)continue
    assert.equal(labelAt(chi,n*9+(f==='B'?8-j:j)),grid[j])
  }
}
assert.equal(planName(chi),'彳亍')
assert.equal(labelAt(chi,stickerIndex('UF')),'A')
assert.equal(labelAt(chi,stickerIndex('UFR')),'J')
for(const kind of ['edge','corner'])assert.equal(chi[kind].join(''),expected[kind].replaceAll(' ',''))
const sample=example(chi)
Object.assign(sample,{record_id:crypto.randomUUID(),stopped_at:Date.now()})
const [restored]=await parseBackup(JSON.stringify({version:1,records:[sample]}))
assert.deepEqual(restored.scheme,chi)
assert.deepEqual(restored.result.blind.chapters.map(ch=>ch.targets),sample.result.blind.chapters.map(ch=>ch.targets))
await run('GodsEye-Wired-Blind.html',async page=>{
 const wait=()=>page.waitForSelector('#engineStatus[data-state=ready]',{timeout:35000})
 const click=async s=>{await page.waitForSelector(s,{visible:true,timeout:5000});await page.click(s);await pause(120)}
 const get=async s=>page.$eval(s,e=>e.value)
 const screenshot=async name=>page.screenshot({path:'assets/'+name+'.png'})
 await wait()
 assert.equal(await page.title(),'GodsEYE')
 await click('#blindSettings')
 assert.equal(await get('#bldLetterPlan'),'speffz')
 await page.$eval('input[data-sticker=UF]',e=>{e.value='云';e.dispatchEvent(new Event('input',{bubbles:true}))})
 assert.equal(await get('#bldLetterPlan'),'custom')
 await page.select('#bldLetterPlan','chichu')
 assert.equal(await get('#bldFront'),'F')
 await click('#useChiChuView')
 assert.equal(await get('#bldTop'),'D')
 assert.equal(await get('#bldFront'),'R')
 assert.equal(await page.$eval('#bldEdgeBuffer',e=>e.selectedOptions[0].text),'UF · A')
 assert.equal(await page.$eval('#bldCornerBuffer',e=>e.selectedOptions[0].text),'UFR · J')
 for(const k of ['edge','corner']){
   await click('button[data-group='+k+']')
   const arr=await page.$$eval('.bld-cell input',xs=>xs.map(e=>[e.dataset.sticker,e.value]))
   assert.deepEqual(arr,codeCells[k].map(i=>[sticker(i),labelAt(chi,i)]))
 }
 await click('button[data-group=edge]')
 await screenshot('chichu')
 await click('#saveBlind');await page.reload();await wait()
 assert.match(await page.$eval('#blindBasis',e=>e.textContent),/黄顶红前 · 彳亍/)
 await click('#blindSample')
 const labels=await page.$$eval('.bld-label b',xs=>xs.map(x=>x.textContent))
 assert.deepEqual(labels.slice(0,2),['棱三循环 · I E','角三循环 · G Z'])
 await screenshot('chichu-replay')
 await page.keyboard.press('Escape')
 await pause(200)
 await page.setViewport({width:390,height:844})
 await click('#blindSettings')
 assert.equal(await get('#bldLetterPlan'),'chichu')
 assert(await page.$eval('#content',e=>e.scrollWidth<=e.clientWidth))
 await screenshot('chichu-small')
 await page.select('#bldLetterPlan','custom')
 assert.equal(await get('input[data-sticker=UF]'),'云')
 await page.select('#bldLetterPlan','speffz')
 assert.equal(await get('input[data-sticker=UF]'),'C')
 assert.equal(await get('#bldFront'),'R')
 await page.select('#bldEdgeBuffer','5')
 await page.select('#bldLetterPlan','chichu')
 assert.equal(await get('#bldEdgeBuffer'),'5')
 await click('#saveBlind');await page.reload();await wait()
 await click('#blindSettings')
 assert.equal(await get('#bldEdgeBuffer'),'5')
 assert.equal(await get('#bldLetterPlan'),'chichu')
 console.log('PASS 48 facelets, user scheme, UF, UFR, independent axes, persistence, backup, labels',labels)
})
