// Run from development. Reuse the locked assets only. Never execute script in the input HTML.
import {readFileSync as read,writeFileSync,existsSync,mkdirSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {build} from 'esbuild'
import {generate} from '../tools/catalog.mjs'
import {bundle} from '../tools/bundle.mjs'
import {root,lock,check,pack,jsonScript} from '../tools/assets.mjs'
import {home,play,list} from './cube.mjs'
if(process.argv.includes('--legacy'))throw Error('智能陪练已统一为多帧取色。请去掉 --legacy 后再构建。')
const trials=process.argv.filter(a=>a.startsWith('--coupling'))
if(trials.length>1||trials.length&&!/^--coupling=[0-3]$/.test(trials[0]))
  throw Error('请选择一个实验组，例如 --coupling=3。')
const variant=trials.length?trials[0].at(-1):null
process.chdir(root)
generate()
// Git may check out HTML, styles and notices with CRLF on Windows. Keep the
// bundled page identical across checkouts, without transforming binary assets.
const text=p=>read(p,'utf8').replace(/\r\n/g,'\n'),base=p=>read(p).toString('base64')
// A.onnx is the production sticker detector used by Observer. The separate
// colour and segmentation models are not part of the coaching application.
const runtime=['ort.js','runtime.mjs','runtime.wasm','A.onnx','engine.wasm','bank.dat']
let source
function asset(name){
  const file='assets/private/'+name
  const size=lock.files[name].size
  if(existsSync(file)&&!process.argv.includes('--from-page'))return check(name,read(file))
  if(!source){
    const block=text('../GodsEYE.html').match(/<script id="assets" type="application\/json">([^<]+)<\/script>/)
    if(!block)throw Error('未找到原版内嵌资源，请先准备 assets/private')
    source=JSON.parse(block[1])
  }
  const data=name==='ort.js'?Buffer.from(source.worker).subarray(0,size):
    gunzipSync(Buffer.from(source.files[name].data,'base64'),{maxOutputLength:size})
  return check(name,data)
}
const files={}
for(const f of runtime.slice(1))files[f]=pack(asset(f))
const worker=textWorker()
async function textWorker(){return asset('ort.js').toString('utf8')+'\n'+await bundle('coach/vision/worker.mjs')}
const demoDir='assets/coach/'
mkdirSync(demoDir,{recursive:true})
const real=['events.json','demo.mp4','cover.jpg'].every(f=>existsSync(demoDir+f))&&!process.argv.includes('--no-demo')
const example=real?JSON.parse(text(demoDir+'events.json')):{start:play(home,list("L F2 R' B2 U L D2 U' F D R2 B'")),events:[]}
if(real&&play(example.start,example.events.map(e=>e[1]))!==home)throw Error('请检查本地示例文件')
const app=await build({entryPoints:['coach/main.mjs'],write:false,format:'iife',target:'es2021',bundle:true,
  define:{COACH_COUPLING:variant??'undefined'},
  legalComments:'inline',minify:true,charset:'utf8',plugins:[{
    name:'coach-view-only',setup(b){
      b.onResolve({filter:/^coach-demo$/},()=>({path:'sample',namespace:'demo'}))
      b.onLoad({filter:/.*/,namespace:'demo'},()=>({contents:JSON.stringify(example),loader:'json'}))
      // This variant only changes the coach view. Daily practice continues using the unmodified renderer.
      b.onLoad({filter:/model-renderer\.js$/},({path})=>{
        const view=text(path)
          .replace('const palette={U:',"const palette={'-':[.72,.77,.84],U:")
          .replace('yaw=slotYaw(face,slot);pitch=.49;zoom=1','yaw=Array.isArray(slot)?slot[0]:slotYaw(face,slot);pitch=Array.isArray(slot)?slot[1]:.49;zoom=1.04')
          .replace("if(!['w','a','s','d','r'].includes(e.key.toLowerCase()))return","if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Home'].includes(e.key))return")
          .replace("const key=e.key.toLowerCase()","const key=({ArrowLeft:'a',ArrowRight:'d',ArrowUp:'w',ArrowDown:'s',Home:'r'})[e.key]")
          .replace("W、A、S、D","方向键")
          .replace("Math.min(2.5,window.devicePixelRatio||1)","Math.max(1.5,Math.min(2.5,window.devicePixelRatio||1))")
          .replace('return {reset,render(next){','return {camera:()=>({rows:basis(bottom,yaw,pitch),zoom}),reset,render(next){')
        if(!view.includes('camera:()=>({rows:'))throw Error('请核对魔方组件的投影接口')
        return {contents:view,loader:'js'}
      })
    }
  }]})
const data=jsonScript({files,worker:await worker})
const html=text('coach/page.html').replace('/*STYLE*/',()=>['base','overlays','responsive','camera','profile'].map(n=>text('coach/'+n+'.css')).join('\n'))
 .replaceAll('@@LOGO@@',base('src/logo.png'))
 .replace('@@VISION@@',()=>data)
 .replace('@@NOTICES@@',()=>jsonScript(text('THIRD_PARTY_NOTICES.txt')))
 .replace('@@VIDEO@@',real?base(demoDir+'demo.mp4'):'').replace('@@POSTER@@',real?base(demoDir+'cover.jpg'):'')
 .replace('/*BUNDLE*/',()=>app.outputFiles[0].text.replace(/<\/script/gi,'<\\/script'))
if((html.match(/<script\b/gi)||[]).length!==4||(html.match(/<\/script>/gi)||[]).length!==4)throw Error('页面打包出错')
mkdirSync('dist',{recursive:true})
const path='dist/GodsEye-Coach'+(variant===null?'':'-V'+variant)+(process.argv.includes('--no-demo')?'-standalone':'')+'.html'
writeFileSync(path,html)
console.log(path,Buffer.byteLength(html),real?'含本地示例':'仅陪练')
