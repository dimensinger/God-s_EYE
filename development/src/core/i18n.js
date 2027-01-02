// 界面文字的唯一出口。语言文件在 src/locales/，新增语言只需放一个文件，目录由构建扫描。
// 条目语法是 ICU 的一个小子集：{name} 原样代入，{n, plural, one {# solve} other {# solves}} 按语言选单复数，
// # 是按语言写法格式化的数字，=0 之类可以指定确切数值。
import languages from '../generated/languages.js'
import {stored} from './stored-text.js'

const storageKey='godseye.modular.language'
const byCode=new Map(languages.map(l=>[l.code,l]))
const listeners=new Set()
const compiled=new Map()
const seen=new Map()
// 单元测试和计算线程不选语言，一律得到中文原文。
let current=byCode.get('zh'),locale=current.locale,plurals,numbers,dates

function parse(text){
  let i=0
  function read(inPlural){
    const parts=[]
    let word=''
    const flush=()=>{if(word)parts.push(word);word=''}
    while(i<text.length&&text[i]!=='}'){
      if(text[i]==='#'&&inPlural){flush();parts.push({number:inPlural});i++;continue}
      if(text[i]!=='{'){word+=text[i++];continue}
      flush()
      const head=/^\{(\w+)(\}|, plural,)/.exec(text.slice(i))
      if(!head)throw Error('Bad message · '+text)
      i+=head[0].length
      if(head[2]==='}'){parts.push({name:head[1]});continue}
      const cases={}
      for(let m;(m=/^\s*(=\d+|\w+)\s*\{/.exec(text.slice(i)));){
        i+=m[0].length
        cases[m[1]]=read(head[1])
        i++
      }
      const end=/^\s*\}/.exec(text.slice(i))
      if(!end||!cases.other)throw Error('Bad plural · '+text)
      i+=end[0].length
      parts.push({name:head[1],cases})
    }
    flush()
    return parts
  }
  const parts=read(null)
  if(i<text.length)throw Error('Unbalanced braces · '+text)
  return parts
}
function fill(parts,values){
  return parts.map(p=>{
    if(typeof p==='string')return p
    if(p.number)return numbers.format(Number(values[p.number]))
    if(!p.cases)return String(values[p.name])
    const n=Number(values[p.name])
    return fill(p.cases['='+n]||p.cases[plurals.select(n)]||p.cases.other,values)
  }).join('')
}
// 语言检查要列出每个条目用到的占位符。
export function placeholders(text){
  const names=new Set()
  const walk=parts=>parts.forEach(p=>{
    if(typeof p==='string')return
    names.add(p.name||p.number)
    for(const list of Object.values(p.cases||{}))walk(list)
  })
  walk(parse(text))
  return [...names].sort()
}

export function say(key,values={}){
  let parts=compiled.get(key)
  if(!parts){
    const text=current.messages[key]??byCode.get('zh').messages[key]
    if(text==null)return key
    compiled.set(key,parts=parse(text))
  }
  return fill(parts,values)
}
export const sayDate=time=>dates.format(time)

// 成绩、备份和线程传来的都是中文原句。按原句反查条目，再用当前语言说一遍。
const chinese=/[\u3000-\u303f\u3400-\u9fff\uff00-\uffef]/
const exact=new Map(),patterns=[]
for(const [key,text] of Object.entries(stored)){
  if(!text.includes('{')){exact.set(text,key);continue}
  const names=[]
  const source=text.split(/(\{\w+\})/).map(part=>{
    if(!/^\{\w+\}$/.test(part))return part.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')
    names.push(part.slice(1,-1))
    return '(.+?)'
  }).join('')
  patterns.push({key,names,match:RegExp('^'+source+'$','s'),weight:text.replace(/\{\w+\}/g,'').length})
}
// 固定文字越多的句式越具体，先试。
patterns.sort((a,b)=>b.weight-a.weight)

// 数据里的槽位和阶数写法固定，这里只换显示。
export const saySlot=slot=>current.slotOrder?[...slot].sort((a,b)=>current.slotOrder.indexOf(a)-current.slotOrder.indexOf(b)).join(''):slot
export const sayPuzzle=label=>current.puzzleTimes?label.replace(/(\d)×(\d)/g,'$1'+current.puzzleTimes+'$2'):label

function translate(text){
  const key=exact.get(text)
  if(key)return say(key)
  for(const {key,names,match} of patterns){
    const found=match.exec(text)
    if(found)return say(key,Object.fromEntries(names.map((name,i)=>[name,name==='slots'?found[i+1].split('、').map(saySlot).join(say('list.comma')):sayStored(found[i+1])])))
  }
  for(const mark of [' / ',' · '])
    if(text.includes(mark))return text.split(mark).map(sayStored).join(mark)
  if(text.includes('、'))return text.split('、').map(sayStored).join(say('list.comma'))
  // 用户自己写的字、浏览器或插件给的提示，原样显示。
  return text
}
export function sayStored(text){
  if(typeof text!=='string'||!chinese.test(text))return text
  if(!seen.has(text)){
    if(seen.size>800)seen.clear()
    seen.set(text,translate(text))
  }
  return seen.get(text)
}

function use(next){
  current=next
  compiled.clear();seen.clear()
  const tags=globalThis.navigator?.languages||[]
  // 日期跟随用户所在地区的写法，如 en-GB。中文界面一直固定为 zh-CN。
  locale=next.code==='zh'?next.locale:tags.find(tag=>tag.split('-')[0]===next.code)||next.locale
  plurals=new Intl.PluralRules(locale)
  numbers=new Intl.NumberFormat(locale,{useGrouping:next.grouping})
  dates=new Intl.DateTimeFormat(locale,next.date)
}
use(current)

export const languageList=languages.map(({code,name})=>({code,name}))
export const languageCode=()=>current.code
export function onLanguage(run){
  listeners.add(run)
  return ()=>listeners.delete(run)
}
// 页面里固定不变的文字只写条目名，由这里填入。
export function sayPage(root=document){
  document.documentElement.lang=current.locale
  document.title=say('app.title')
  for(const node of root.querySelectorAll('[data-say]'))node.textContent=say(node.dataset.say)
  for(const name of ['title','aria-label'])
    for(const node of root.querySelectorAll('[data-say-'+name+']'))
      node.setAttribute(name,say(node.getAttribute('data-say-'+name)))
}
export function startLanguage(){
  let saved
  try{saved=localStorage.getItem(storageKey)}catch{}
  const wanted=(navigator.languages?.length?navigator.languages:[navigator.language||'']).map(tag=>tag.split('-')[0].toLowerCase())
  use(byCode.get(saved)||wanted.map(code=>byCode.get(code)).find(Boolean)||byCode.get('en'))
  sayPage()
}
export function chooseLanguage(code){
  const next=byCode.get(code)
  if(!next||next===current)return
  use(next)
  try{localStorage.setItem(storageKey,code)}catch{}
  sayPage()
  for(const run of listeners)run()
}
