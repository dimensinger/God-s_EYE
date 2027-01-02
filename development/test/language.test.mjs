import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync,readdirSync} from 'node:fs'
import {build} from 'esbuild'
import languages from '../src/generated/languages.js'
import {stored,zh} from '../src/core/stored-text.js'
import {say,sayStored,placeholders,chooseLanguage} from '../src/core/i18n.js'
import {groupName} from '../src/local/labels.js'
import {defaultGroups} from '../src/storage/practice-groups.js'
import {compareCapture} from '../src/capture/video-health.js'

const chinese=/[\u3000-\u303f\u3400-\u9fff\uff00-\uffef]/
const byCode=Object.fromEntries(languages.map(l=>[l.code,l]))
const speak=code=>{chooseLanguage(code)}
globalThis.document??={documentElement:{},querySelectorAll:()=>[]}
const source=[]
;(function walk(dir){
  for(const e of readdirSync(dir,{withFileTypes:true})){
    if(['vendor','generated','locales'].includes(e.name))continue
    if(e.isDirectory())walk(dir+'/'+e.name)
    else if(/\.(js|html)$/.test(e.name))source.push([dir+'/'+e.name,readFileSync(dir+'/'+e.name,'utf8')])
  }
})('src')

test('每份语言文件的条目与占位符一一对应',()=>{
  const base=byCode.zh.messages,keys=Object.keys(base).sort()
  assert(keys.length>900)
  for(const {code,messages} of languages){
    assert.deepEqual(Object.keys(messages).sort(),keys,code)
    for(const key of keys)assert.deepEqual(placeholders(messages[key]),placeholders(base[key]),code+' '+key)
  }
  for(const [key,text] of Object.entries(byCode.en.messages))assert(!chinese.test(text),key+' '+text)
})

test('源码用到的条目都存在，语言文件没有多余条目',()=>{
  const all=source.map(([,text])=>text).join('\n'),keys=Object.keys(byCode.zh.messages)
  for(const [,fn,key] of all.matchAll(/\b(say|zh)\('([\w.]+)'(?=[,)])/g))
    assert(fn==='zh'?Object.hasOwn(stored,key):keys.includes(key),fn+' '+key)
  for(const [,key] of all.matchAll(/data-say(?:-title|-aria-label)?="([\w.]+)"/g))assert(keys.includes(key),key)
  // 由数据拼出的条目名，例如 'color.'+face。
  const prefixes=[...all.matchAll(/'([\w.]+\.)'/g)].map(m=>m[1])
  const unused=keys.filter(k=>!all.includes("'"+k+"'")&&!all.includes('"'+k+'"')&&!prefixes.some(p=>k.startsWith(p)))
  // 旧成绩、第三方模块和运行库里可能出现的原句只用于反查，源码不直接引用。
  assert.deepEqual(unused.filter(k=>!['adapter.generic','vendor.badState','hint.recordingEsc','hint.recordingLiveEsc',
    'blind.partialBecause','blind.noGroupBecause'].includes(k)),[])
})

test('打进网页的程序不再夹带中文界面文字',async()=>{
  const stub={name:'stub',setup(b){
    b.onLoad({filter:/(locales\/\w+|core\/stored-text)\.js$/},({path})=>({contents:path.includes('stored-text')?
      'export const stored={};export const zh=k=>k':'export default {code:"'+path.slice(-5,-3)+'",messages:{}}'}))
    b.onLoad({filter:/\/(vendor|generated)\/[\w-]+\.js$/},({path})=>path.includes('languages')?null:
      {contents:readFileSync(path,'utf8').replace(/\/\/ .*$/gm,'')})
  }}
  const {outputFiles}=await build({entryPoints:['src/local/app.js'],bundle:true,write:false,format:'iife',
    charset:'utf8',minify:true,legalComments:'none',plugins:[stub]})
  const left=[...outputFiles[0].text.matchAll(/[^\s'"`;{}]*[\u3400-\u9fff][^'"`;{}]*/g)].map(m=>m[0])
  // 认相机名字的正则、对旧成绩原句的判断、导出数据里的颜色代号、控制台日志和内核报错都不是界面文字。
  const known=/虚拟\|连续互通|iphone\|ipad|osmo\|pocket|usb\|uvc|facetime\|isight|\^录像不完整|帧率\|录像不完整|停表\|拍表|^[白黄绿蓝红橙]$|通用电脑|通用摄像头|内置相机|采集卡|三维着色器不可用|持方校验失败|^无效动作$|^无效魔方状态$/
  assert.deepEqual(left.filter(s=>!known.test(s)),[])
  const shell=readFileSync('src/shell.html','utf8')
  assert(!chinese.test(shell.slice(shell.indexOf('</head>'))))
})

test('入库原句在中文下一字不差，在其他语言下全部有译文',()=>{
  const cases=Object.entries(stored).map(([key,text])=>[key,zh(key,Object.fromEntries(placeholders(text).map(name=>
    [name,{reason:stored['job.noVideo'],issue:stored['blind.gap'],detail:stored['health.few'],kind:'棱',slots:'FR、FL',label:'搜索手序'}[name]||'12'])))])
  speak('zh')
  for(const [,text] of cases)assert.equal(sayStored(text),text)
  speak('en')
  for(const [key,text] of cases)assert(!chinese.test(sayStored(text)),key+' '+sayStored(text))
  assert.equal(sayStored('WebGPU · 未检测到硬件 WebGPU / CPU · 没有可用的计算模块'),
    'WebGPU · No hardware WebGPU found / CPU · No compute module is available')
  assert.equal(sayStored('Some browser error'),'Some browser error')
  assert.equal(sayStored('我自己写的备注'),'我自己写的备注')
  speak('zh')
})

test('录像检查写入成绩的句子与抽取前完全相同，可以整句翻译',()=>{
  const result={frames:5,seconds:.9,hz:4.4,gap:.6,issue:'录像不完整 · 共 5 帧，最长有 0.60 秒没有新画面。',usable:false}
  const {issue}=compareCapture(result,{received:40,drops:4,switched:true})
  assert.equal(issue,'录像不完整 · 共 5 帧，最长有 0.60 秒没有新画面。 录像队列积压，跳过 4 帧。 下一把将尝试备用编码。')
  assert.equal(compareCapture({...result,issue:''},{received:40}).issue,'录像不完整 · 采集 40 帧，文件仅保存 5 帧。')
  speak('en')
  assert.equal(sayStored(issue),'Incomplete video · 5 frames, no new frame for up to 0.60 s. The encoder fell behind and skipped 4 frames. The next solve will try another encoder.')
  speak('zh')
})

test('单复数、数字和分组名按语言显示',()=>{
  const groups=defaultGroups()
  assert.deepEqual(groups.map(g=>g.name),['日常练习','盲拧练习','智能练习'])
  assert.equal(say('ledger.count',{n:1}),'1 把')
  assert.equal(say('ledger.count',{n:1234}),'1234 把')
  assert.deepEqual(groups.map(groupName),groups.map(g=>g.name))
  speak('en')
  assert.equal(say('ledger.count',{n:0}),'0 solves')
  assert.equal(say('ledger.count',{n:1}),'1 solve')
  assert.equal(say('ledger.count',{n:1234}),'1,234 solves')
  assert.equal(say('ledger.rowTip',{num:1234,status:'x'}),'Solve 1234 · x')
  assert.deepEqual(groups.map(groupName),['Daily practice','3BLD practice','Smart cube practice'])
  assert.equal(groupName({name:'日常练习 (2)',mode:'standard'}),'Daily practice (2)')
  for(const name of ['赛前热身','日常练习改','日常练习 (二)'])assert.equal(groupName({name,mode:'standard'}),name)
  assert.equal(groupName({name:'日常练习',mode:'blind'}),'日常练习')
  speak('zh')
})
