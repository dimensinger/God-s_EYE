import {bundle} from './bundle.mjs'
import {existsSync,mkdirSync,readFileSync,writeFileSync,renameSync} from 'node:fs'
import {join} from 'node:path'
import {generate} from './catalog.mjs'
import {root,sha256,lock,check,pack,jsonScript} from './assets.mjs'

process.chdir(root)
const [profile='community',...flags]=process.argv.slice(2)
if(!['community','full','plugins'].includes(profile)||flags.some(f=>!['--runtime','--local-engine','--hevc','--ffv1'].includes(f)))
  throw Error('用法 node tools/build.mjs community | full [--local-engine] [--hevc] [--ffv1] | plugins [--runtime]')
const classic=profile==='full',runtime=classic||flags.includes('--runtime')
const decoders=['hevc','ffv1'].filter(codec=>flags.includes('--'+codec))
if(profile==='community'&&flags.length||!classic&&(flags.includes('--local-engine')||decoders.length))
  throw Error('构建参数与资源模式不相符')
const target={community:'GodsEYE-community',full:'GodsEYE',plugins:'GodsEYE-plugins'}[profile]
const text=p=>readFileSync(p,'utf8')
const catalog=generate()
const assets={files:{},worker:'',decoder:''}
let extraNotice=''
if(decoders.length){
  for(const codec of decoders){
    const wasm=readFileSync('assets/compiled/'+codec+'.wasm')
    if(!WebAssembly.validate(wasm))throw Error(codec+' 组件格式无效')
    assets.files[codec+'.wasm']=pack(wasm)
  }
  assets.preview=await bundle('src/capture/compat-worker.js')
  extraNotice='\n\nFFmpeg 7.1.6 · libavcodec / libavutil · LGPL 2.1+\n'+
    'https://ffmpeg.org/releases/ffmpeg-7.1.6.tar.xz\n'+text('assets/compiled/COPYING.LGPLv2.1')
}
let pre='',cases=[]
if(runtime){
  for(const name of Object.keys(lock.files)){
    if(!classic&&!['ort.js','runtime.mjs','runtime.wasm'].includes(name))continue
    const dir=!classic?'assets/runtime/':flags.includes('--local-engine')&&name==='engine.wasm'?'assets/compiled/':'assets/private/'
    if(!classic&&!existsSync(dir+name))throw Error('请先用 npm run runtime -- ORT目录 准备独立运行库')
    if(!existsSync(dir+name))throw Error('资源缺失 · '+name+'。请使用 npm run assets -- 旧版HTML，或 npm run build 构建社区版。')
    const bytes=readFileSync(dir+name)
    if(dir==='assets/compiled/'){
      if(!WebAssembly.validate(bytes))throw Error('本机编译内核无效')
    }else check(name,bytes)
    if(name==='ort.js')pre=bytes.toString('utf8')+'\n'
    else assets.files[name]=pack(bytes)
  }
}
for(const kind of ['compute','decoders'])for(const {id,files=[]} of catalog[kind]){
  for(const {name,sha256:expected} of files){
    if(profile==='community')throw Error('社区构建禁止嵌入本机插件资产。请使用 plugins 构建 · '+id)
    const key=[kind,id,name].join('/')
    const bytes=readFileSync(join('assets/plugins',key))
    if(sha256(bytes)!==expected)throw Error('插件资源校验失败 · '+key)
    assets.files[key]=pack(bytes)
  }
}
if(classic){
  assets.worker=pre+await bundle('src/adapters/puzzles/333/worker.js')
  if(existsSync('assets/private/cases.json'))cases=JSON.parse(text('assets/private/cases.json'))
}
if(catalog.decoders.length)assets.decoder=pre+await bundle('src/core/decoder-worker.js')
const info={api:1,profile,classic,runtime,localEngine:flags.includes('--local-engine'),caseCount:cases.length}
const logo=readFileSync('src/logo.png').toString('base64')
const shell=text('src/shell.html')
  .replace('src="logo.png"','src="data:image/png;base64,'+logo+'"')
  .replace('/*blindStyle*/',()=>['blind','station','local/environment-guide','local/turn-guide','local/environment-panel'].map(file=>text('src/'+file+'.css')).join('\n'))
const client=await bundle('src/local/app.js')
info.revision=sha256(client+assets.worker+assets.decoder+(assets.preview||'')+shell).slice(0,16)
const values={GE_BUILD:info,GE_PHASES:JSON.parse(text('src/data/phases.json')),
  GE_CASES:cases,GE_NOTICES:text('THIRD_PARTY_NOTICES.txt')+extraNotice}
const init=Object.entries(values).map(([k,v])=>'globalThis.'+k+'='+jsonScript(v)+';').join('\n')
const html=shell+'<script id="assets" type="application/json">'+jsonScript(assets)+
  '</script><script>'+init+'\n' +client+'</script></body></html>\n'
if((html.match(/<script\b/gi)||[]).length!==2||(html.match(/<\/script>/gi)||[]).length!==2)
  throw Error('脚本边界校验失败')
const report={...info,sha256:sha256(html),size:Buffer.byteLength(html),
  modules:Object.fromEntries(Object.entries(catalog).map(([k,list])=>[k,list.map(m=>m.id)])),
  assets:Object.fromEntries(Object.entries(assets.files).map(([k,{size,sha256}])=>[k,{size,sha256}]))}
mkdirSync('dist',{recursive:true})
const path='dist/'+target
writeFileSync(path+'.html.tmp',html)
renameSync(path+'.html.tmp',path+'.html')
writeFileSync(path+'.json',JSON.stringify(report,null,2)+'\n')
console.log(path+'.html',report.size+' bytes',report.sha256)
