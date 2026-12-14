import {test} from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {mkdirSync,mkdtempSync,writeFileSync,rmSync} from 'node:fs'
import {readCatalog,kinds} from '../tools/catalog.mjs'
import {root,jsonScript,check,pack} from '../tools/assets.mjs'
import {Assets} from '../src/core/assets.js'
import {defaultGroups,editGroups,checkedGroups,mergeGroups} from '../src/storage/practice-groups.js'

test('API、目录与标识、训练模式、资源摘要、重复解码器在打包前检查',t=>{
  mkdirSync(join(root,'assets'),{recursive:true})
  const dir=mkdtempSync(join(root,'assets/catalog-test-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  for(const kind of kinds)mkdirSync(join(dir,kind))
  const put=(kind,id,m={})=>{
    const path=join(dir,kind,id)
    mkdirSync(path,{recursive:true})
    writeFileSync(join(path,'adapter.json'),JSON.stringify({id,label:id,api:1,...m}))
    writeFileSync(join(path,'index.js'),"throw Error('目录扫描不得执行模块')")
  }
  put('platforms','generic');put('cameras','generic');put('compute','wasm')
  put('puzzles','333',{modes:['smart','blind','standard']})
  put('puzzles','222',{modes:['standard']})
  const read=()=>readCatalog(dir)
  assert.equal(read().puzzles.length,2)
  put('puzzles','222',{api:2,modes:['standard']});assert.throws(read,/API/)
  put('puzzles','222',{id:'x'});assert.throws(read,/目录/)
  put('puzzles','222',{modes:['standard','blind']});assert.throws(read,/模式/)
  put('puzzles','222',{modes:['standard']})
  put('decoders','d',{puzzle:'333'});assert.throws(read,/三阶/)
  put('decoders','d',{puzzle:'222',files:[{name:'../x',sha256:'f'.repeat(64)}]});assert.throws(read,/资源名/)
  put('decoders','d',{puzzle:'222'});put('decoders','e',{puzzle:'222'})
  assert.throws(read,/一个默认复盘/)
})
test('本地保留暂时缺失的模块，外部备份仍要求项目可核验',()=>{
  const group={id:crypto.randomUUID(),mode:'standard',puzzleId:'missing-test',name:'保留'}
  const old=[...defaultGroups(),group]
  assert.throws(()=>checkedGroups(old),/未安装项目/)
  assert.throws(()=>editGroups(defaultGroups(),group,true),/未安装项目/)
  const edited=editGroups(old,{...old[0],name:'普通'},false)
  assert.deepEqual(edited.at(-1),group)
  assert.deepEqual(mergeGroups(edited,defaultGroups()).at(-1),group)
})
test('脚本边界转义，构建端和浏览器端都拒绝校验失败的资产',async()=>{
  const source={x:'</ScRipt><script>test</script>'}
  const encoded=jsonScript(source)
  assert(!encoded.includes('<'))
  assert.deepEqual(JSON.parse(encoded),source)
  const bytes=Buffer.from('standalone')
  const entry=pack(bytes),assets=new Assets({sample:entry})
  assert.equal(Buffer.compare(bytes,await assets.bytes('sample')),0)
  assert.throws(()=>check('test',bytes,{...entry,size:0}))
  await assert.rejects(assets.bytes('unknown'))
  entry.sha256='0'.repeat(64)
  await assert.rejects(assets.bytes('sample'),/校验失败/)
})
