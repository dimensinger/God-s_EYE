// 从独立的 ORT Web 发行目录复制浏览器运行库，不需要旧页面、项目模型或内核。
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {root,check} from './assets.mjs'
const dir=process.argv[2]||join(root,'node_modules/onnxruntime-web/dist')
const names={
  'ort.js':'ort.webgpu.min.js',
  'runtime.mjs':'ort-wasm-simd-threaded.asyncify.mjs',
  'runtime.wasm':'ort-wasm-simd-threaded.asyncify.wasm'
}
const checked=[]
for(const [target,source] of Object.entries(names)){
  const data=readFileSync(join(dir,source))
  // 本地脚本不请求外部 source map。去除注释后必须仍与锁文件完全相等。
  const bytes=target==='ort.js'?Buffer.from(data.toString('utf8').replace(/\s*\/\/# sourceMappingURL=ort\.webgpu\.min\.js\.map\s*$/,'')):data
  checked.push([target,check(target,bytes)])
}
mkdirSync(root+'assets/runtime',{recursive:true})
for(const [name,bytes] of checked)writeFileSync(join(root,'assets/runtime',name),bytes)
console.log('ONNX Runtime Web 1.23.2 · 三项均已核验。未读取项目模型。')
