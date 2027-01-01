// The fixture creates a genuine MediaStream. Only the final RGB raster changes.
// The app receives neither colour/pose hints nor corrections in the review UI.
import assert from 'node:assert/strict'
import {run,pause} from '../../test/edge.mjs'
import {loadSix,awaitReview,checkEntered} from './face-camera.mjs'
import {scrambled} from './motion.mjs'
import {FACES,list,names,play,turn} from '../cube.mjs'
import {key} from '../learner.mjs'
import {rotateFace,splitFaces} from '../vision/face-order.mjs'
import {normalize} from './normalize.mjs'

const order=process.argv.includes('--last')?[2,0,3,4,5,1]:[2,1,0,3,4,5]
const fromName=Object.fromEntries([...FACES].map(f=>[names[f],f]))
const faces=splitFaces(scrambled)
const variant=process.argv.find(v=>/^--coupling=[0-3]$/.test(v))?.at(-1)
const html='dist/GodsEye-Coach'+(variant?'-V'+variant:'')+(process.argv.includes('--no-demo')?'-standalone':'')+'.html'
await run(html,async page=>{
  page.setDefaultTimeout(75000)
  await loadSix(page,scrambled)
  await page.evaluate(({order,amber})=>{
    const draw=feed.draw
    feed.draw=data=>{
      const raw=draw(data)
      const ctx=raw.getContext('2d')
      const image=ctx.getImageData(0,0,raw.width,raw.height)
      const p=image.data
      for(let i=0;i<p.length;i+=4){
        const r=p[i],g=p[i+1],b=p[i+2]
        if(r<60||g>.68*r||b>.34*r)continue
        // Collapse two hue bands to almost the same hue while retaining
        // the illumination gradient and changes of exposure between views.
        const bright=g>.33*r
        const light=(r-2)/(bright?250:210)
        if(amber){
          p[i]=(bright?236:140)*light
          p[i+1]=(bright?116:69)*light
          p[i+2]=(bright?12:7)*light
        }else{
          p[i]=(bright?224:140)*light
          p[i+1]=(bright?40:26)*light
          p[i+2]=(bright?30:20)*light
        }
      }
      ctx.putImageData(image,0,0)
      return raw
    }
    // Change the first view so the fixture refreshes its static-frame cache.
    window.initialFaces=order.map(i=>initialFaces[i])
  },{order,amber:process.argv.includes('--amber')})
  try{
    await page.waitForFunction(()=>document.querySelector('#approveFace,#pairView .pairPick'))
    assert.equal(await page.$('#pairView .pairPick'),null,'Unexpected manual centre disambiguation')
    await awaitReview(page)
  }finally{
    console.log('scan',await page.evaluate(()=>scanEvents.slice(-12)))
  }

  // Read every photo even if an earlier one contains unknowns. Never use
  // a swatch to pass this test. Only quarter turns are allowed for matching.
  const report=[]
  for(const [slot,view] of order.entries()){
    await page.click('#reviewStrip [data-photo="'+slot+'"]')
    const {labels,rgb}=await page.evaluate(()=>{
      const canvas=document.getElementById('facePhoto')
      const pixel=canvas.getContext('2d').getImageData(canvas.width>>1,canvas.height>>1,1,1).data
      const labels=Array.from(document.querySelectorAll('#faceColors [data-square]'),e=>e.textContent)
      return {labels,rgb:[...pixel].slice(0,3)}
    })
    const face='FRLDBU'[view]
    const grid=labels.map(label=>fromName[label]||'?').join('')
    const matches=[0,1,2,3].map(n=>{
      const expected=rotateFace(faces[FACES.indexOf(face)],n)
      const wrong=[...expected].flatMap((f,i)=>f===grid[i]?[]:[i+1])
      return {expected,wrong}
    })
    const {expected,wrong}=matches.sort((a,b)=>a.wrong.length-b.wrong.length)[0]
    report.push({slot,face,centre:grid[4],rgb,expected,grid,wrong})
  }
  console.log('review',JSON.stringify(report))
  assert.equal(report.filter(row=>row.face===row.centre).length,6,'Incorrect centre(s)')
  assert.equal(report.reduce((n,row)=>n+row.wrong.length,0),0,'Incorrect or unknown sticker(s)')
  await page.click('#reviewStrip [data-photo="0"]')
  for(let i=0;i<6;i++){
    assert.equal(await page.$eval('#scanBody',b=>+b.dataset.slot),i)
    assert.equal(await page.$eval('#approveFace',b=>b.disabled),false)
    await page.click('#approveFace')
  }
  await checkEntered(page,scrambled)
  console.log('entered 54/54')

  const read=()=>page.evaluate(k=>({
    steps:Array.from(document.querySelectorAll('#moves .token'),e=>e.textContent.replace('′',"'")),
    count:JSON.parse(localStorage.getItem(k)).sessions[0].seq.length,
    status:document.getElementById('trackStatus')?.textContent
  }),key)
  await page.waitForFunction(()=>document.getElementById('trackStatus')?.textContent==='跟踪中')
  await pause(450)
  assert.deepEqual((await read()).steps,[])
  const trial=[]
  let state=scrambled
  for(const move of list("L' U2 R")){
    const next=turn(state,move)
    await page.evaluate(async({state,move,next})=>{
      for(const amount of [.25,.5,.75]){
        window.current={state,move,amount}
        await new Promise(resolve=>setTimeout(resolve,85))
      }
      window.current={state:next}
    },{state,move,next})
    trial.push(move)
    try{
      await page.waitForFunction(n=>document.querySelectorAll('#moves .token').length>=n,{timeout:5000},trial.length)
      await pause(310)
    }finally{
      console.log('action',move,await read())
    }
    const {steps,count}=await read()
    assert.deepEqual(normalize(steps),normalize(trial))
    assert.equal(play(scrambled,steps),next)
    assert.equal(count,steps.length)
    state=next
  }
  await page.click('#camOff')
  console.log('PASS automatic six-face capture and live tracking with red/orange hue collision')
})
