import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {root,sha256,lock} from './assets.mjs'

const base=process.argv[2]||'GodsEYE-community'
const file=root+'dist/'+base
const page=readFileSync(file+'.html','utf8')
const manifest=JSON.parse(readFileSync(file+'.json'))
assert.equal(sha256(page),manifest.sha256)
assert.equal(Buffer.byteLength(page),manifest.size)
assert.match(page,/<title>GodsEYE<\/title>/)
assert.equal((page.match(/<script\b/gi)||[]).length,2)
assert.equal((page.match(/<\/script>/gi)||[]).length,2)
const shell=page.split('<script id="assets"')[0]
const logo=shell.match(/<div class="brand"><img src="data:image\/png;base64,([^"]+)"/)
assert(logo,'页面缺少内嵌的 GodsEYE 标志')
assert.deepEqual(Buffer.from(logo[1],'base64'),readFileSync(root+'src/logo.png'))
assert(!/<(?:script|iframe|img|video|audio|source|link)\b[^>]*\b(?:src|href)=["'](?!data:)/i.test(shell))
assert(!/url\(\s*['"]?(?!data:)[a-z]+:\/\//i.test(shell))
const bundle=JSON.parse(page.match(/<script id="assets" type="application\/json">([^<]+)<\/script>/)[1])
assert.deepEqual(Object.keys(bundle.files).sort(),Object.keys(manifest.assets).sort())
for(const [name,entry] of Object.entries(bundle.files)){
  const bytes=gunzipSync(Buffer.from(entry.data,'base64'))
  assert.equal(bytes.length,entry.size,name)
  assert.equal(sha256(bytes),entry.sha256,name)
  assert.deepEqual({size:entry.size,sha256:entry.sha256},manifest.assets[name])
}
if(manifest.profile==='community'){
  assert.equal(bundle.worker,'')
  assert.deepEqual(bundle.files,{})
  assert.equal(manifest.caseCount,0)
  assert(page.includes('globalThis.GE_CASES=[];'))
  for(const file of Object.values(lock.files))assert(!page.includes(file.sha256))
}
if(manifest.classic){
  assert(bundle.worker.includes('ONNX Runtime Web'))
  for(const [name,meta] of Object.entries(lock.files)){
    if(name==='ort.js'||name==='engine.wasm'&&manifest.localEngine)continue
    assert.deepEqual(manifest.assets[name],meta,name)
  }
}
assert.equal(!!bundle.decoder,manifest.modules.decoders.length>0)
console.log('PASS',base,manifest.profile,manifest.size,'bytes',Object.keys(bundle.files).length,'inline assets')
