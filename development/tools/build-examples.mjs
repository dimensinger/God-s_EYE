// 在忽略目录中模拟第三方添加模块，不改变正常构建或 src/generated。
import {cpSync,mkdirSync,mkdtempSync,rmSync,readFileSync,writeFileSync,renameSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {join} from 'node:path'
import {root,sha256} from './assets.mjs'
import {identity,wrapped} from '../test/fixtures/tensor-probe.mjs'
const runtime=process.argv.includes('--runtime')
const dist=join(root,'dist')
mkdirSync(dist,{recursive:true})
const temp=mkdtempSync(join(dist,'example-'))
try{
  for(const file of ['src','tools','package.json','assets.lock.json','THIRD_PARTY_NOTICES.txt'])
    cpSync(join(root,file),join(temp,file),{recursive:true})
  cpSync(join(root,'examples'),join(temp,'src/adapters'),{recursive:true,errorOnExist:true,force:false})
  if(runtime){
    cpSync(join(root,'assets/runtime'),join(temp,'assets/runtime'),{recursive:true})
    const dir=join(temp,'src/adapters/decoders/marker-222')
    const file=join(dir,'adapter.json')
    const def=JSON.parse(readFileSync(file))
    const dest=join(temp,'assets/plugins/decoders/marker-222')
    mkdirSync(dest,{recursive:true})
    writeFileSync(join(dest,'identity.onnx'),identity)
    def.files=[{name:'identity.onnx',sha256:sha256(identity)}]
    writeFileSync(file,JSON.stringify(def))
    renameSync(join(dir,'index.js'),join(dir,'marker.js'))
    writeFileSync(join(dir,'index.js'),wrapped)
  }
  const args=runtime?['plugins','--runtime']:['community']
  execFileSync(process.execPath,['tools/build.mjs',...args],{cwd:temp,stdio:'inherit'})
  for(const suffix of ['html','json'])
    cpSync(join(temp,'dist/GodsEYE-'+args[0]+'.'+suffix),join(dist,(runtime?'GodsEYE-runtime':'GodsEYE-examples')+'.'+suffix))
  console.log('独立示例已构建到 dist/'+(runtime?'GodsEYE-runtime':'GodsEYE-examples')+'.html')
}finally{
  rmSync(temp,{recursive:true,force:true})
}
