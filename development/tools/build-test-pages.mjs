import {existsSync,mkdirSync,readFileSync,writeFileSync} from 'node:fs'
import {generate} from './catalog.mjs'
import {bundle} from './bundle.mjs'
import {root,jsonScript} from './assets.mjs'

process.chdir(root)
generate()
mkdirSync('dist',{recursive:true})
mkdirSync('assets',{recursive:true})
const head='<!doctype html><meta charset="utf-8"><title>GodsEYE Test</title>'
const script=async file=>'<script>'+await bundle(file)+'</script>'
writeFileSync('dist/pressure.html',head+await script('test/pressure.js'))
if(existsSync('dist/GodsEYE.html')){
  const full=readFileSync('dist/GodsEYE.html','utf8')
  const block=full.match(/<script id="assets" type="application\/json">[^<]+<\/script>/)
  if(!block)throw Error('请先构建完整版')
  const data=JSON.parse(readFileSync('src/data/phases.json'))
  const shell=head+'<body><canvas id="render" width="640" height="360"></canvas>'+block[0]+
    '<script>globalThis.GE_PHASES='+jsonScript(data)+'</script>'
  writeFileSync('dist/render.html',shell+await script('test/render.js'))
  writeFileSync('dist/portrait.html',shell+await script('test/portrait.js'))
}
