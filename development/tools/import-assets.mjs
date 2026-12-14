// 仅迁移已核实的发行包，不加载旧脚本，不读取成绩、浏览器或视频。
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {check,lock,root,sha256} from './assets.mjs'

const file=process.argv[2]
if(!file)throw Error('用法 npm run assets -- /path/to/GodsEye-Wired-Blind.html')
const html=check('原单文件',readFileSync(file),lock.source).toString('utf8')
const block=html.match(/<script id="assets" type="application\/json">([^<]+)<\/script>/)
if(!block)throw Error('未找到资源块')
const {worker,files}=JSON.parse(block[1])
const end='typeof exports=="object"&&typeof module=="object"&&(module.exports=ort);'
if(worker.indexOf(end)<0||worker.indexOf(end)!==worker.lastIndexOf(end))throw Error('无法确定运行库边界')
const bytes={}
for(const [name,info] of Object.entries(lock.files)){
  const value=name==='ort.js'?Buffer.from(worker.slice(0,worker.indexOf(end)+end.length)):
    gunzipSync(Buffer.from(files[name].data,'base64'),{maxOutputLength:info.size})
  bytes[name]=check(name,value)
}
// 可选的历史案例只有清单，没有视频。只解析 JSON 字面量，不执行旧的 JS。
if(process.argv[3]){
  const legacy=readFileSync(process.argv[3])
  if(sha256(legacy)!=='92ecb337860230112a69c90290cf769c6ffbd3d83fd9bb3d7f88d0ad8fcedc34')
    throw Error('不是对应版本的案例清单')
  const rows=JSON.parse(legacy.toString('utf8').split('export default ')[1])
  bytes['cases.json']=Buffer.from(JSON.stringify(rows)+'\n')
}
mkdirSync(root+'assets/private',{recursive:true})
for(const [name,value] of Object.entries(bytes))writeFileSync(root+'assets/private/'+name,value)
console.log('已校验并导入 '+Object.keys(bytes).length+' 项本地资源。模型和构建结果均在忽略列表内。')
