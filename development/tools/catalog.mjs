// 只发现本地源码。新增一个目录即可，JS 清单在构建时生成，浏览器不访问文件系统。
import {readdirSync,readFileSync,mkdirSync,writeFileSync,realpathSync,lstatSync} from 'node:fs'
import {resolve,join,relative,isAbsolute} from 'node:path'
import {fileURLToPath} from 'node:url'
import {root} from './assets.mjs'

export const kinds=['puzzles','cameras','platforms','compute','decoders']
const required={puzzles:'333',cameras:'generic',platforms:'generic',compute:'wasm'}
const idPattern=/^[a-z0-9][a-z0-9_-]{0,47}$/
const assert=(ok,s)=>{if(!ok)throw Error(s)}
export function readCatalog(folder=join(root,'src/adapters')){
  const all={}
  for(const kind of kinds){
    const dir=join(folder,kind),found=new Set()
    all[kind]=[]
    for(const entry of readdirSync(dir,{withFileTypes:true})){
      if(entry.name.startsWith('.'))continue
      assert(!entry.isSymbolicLink(),'不接受符号链接 · '+entry.name)
      if(!entry.isDirectory())continue
      const base=join(dir,entry.name)
      const checkFile=f=>{
        const path=join(base,f),rel=relative(realpathSync(base),realpathSync(path))
        assert(lstatSync(path).isFile()&&!isAbsolute(rel)&&!rel.startsWith('..'),'入口路径无效 · '+path)
        return path
      }
      const m=JSON.parse(readFileSync(checkFile('adapter.json'),'utf8'))
      assert(typeof m.id==='string'&&idPattern.test(m.id)&&!['auto','constructor','prototype'].includes(m.id)&&
        !found.has(m.id),'标识重复或不合法 · '+kind+'/'+entry.name)
      found.add(m.id)
      assert(m.id===entry.name&&m.api===1&&typeof m.label==='string'&&m.label.trim()&&m.label.length<=64,
        '目录、名称或 API 版本无效 · '+base)
      assert(Number.isSafeInteger(m.priority??0),'优先级必须为整数 · '+base)
      if(kind==='puzzles'){
        assert(Array.isArray(m.modes)&&m.modes.includes('standard')&&new Set(m.modes).size===m.modes.length&&
          m.modes.every(mode=>mode==='standard'||(m.id==='333'&&['smart','blind'].includes(mode))),
          '训练模式不受支持 · '+base)
        assert(m.id!=='333'||m.modes.length===3,'需保留 333 的三种训练模式')
      }
      if(kind==='decoders'){
        assert(m.puzzle!=='333'&&all.puzzles.some(p=>p.id===m.puzzle),'复盘插件的项目不存在或保留给三阶内核 · '+base)
        assert(!all.decoders.some(d=>d.puzzle===m.puzzle),'每个项目只能安装一个默认复盘插件 · '+m.puzzle)
      }
      if(m.files!==undefined){
        assert(['compute','decoders'].includes(kind)&&Array.isArray(m.files),'资源列表无效 · '+base)
        const names=new Set()
        for(const f of m.files){
          assert(typeof f.name==='string'&&/^[A-Za-z0-9][\w.-]{0,99}$/.test(f.name)&&
            /^[0-9a-f]{64}$/.test(f.sha256)&&!names.has(f.name),'资源名或 SHA-256 无效 · '+base)
          names.add(f.name)
        }
      }
      checkFile('index.js')
      all[kind].push(m)
    }
    if(required[kind])assert(found.has(required[kind]),'缺少默认适配器 · '+kind+'/'+required[kind])
    all[kind].sort((a,b)=>(b.priority??0)-(a.priority??0)||(a.id<b.id?-1:1))
  }
  return all
}

export function generate(){
  const all=readCatalog()
  const dir=join(root,'src/generated')
  mkdirSync(dir,{recursive:true})
  const header='// 自动生成。请修改 src/adapters 里的对应模块。\n'
  for(const kind of kinds){
    const list=all[kind]
    // main 只加载 UI 适配，Worker 只加载推理和解码适配。
    const lines=list.map((m,i)=>'import impl'+i+" from '../adapters/"+kind+'/'+m.id+"/index.js'")
    const rows=list.map((m,i)=>'  Object.freeze({impl:impl'+i+',meta:Object.freeze('+JSON.stringify(m)+')})')
    writeFileSync(join(dir,kind+'.js'),header+lines.join('\n')+'\nexport default Object.freeze([\n'+rows.join(',\n')+'\n])\n')
  }
  // 语言文件同样按目录扫描，中文排在最前，其余按代码排序。
  const languages=readdirSync(join(root,'src/locales')).filter(f=>/^[a-z]{2,3}\.js$/.test(f)).map(f=>f.slice(0,-3))
    .sort((a,b)=>(b==='zh')-(a==='zh')||(a<b?-1:1))
  writeFileSync(join(dir,'languages.js'),header+languages.map(c=>'import '+c+" from '../locales/"+c+".js'").join('\n')+
    '\nexport default Object.freeze(['+languages.join(',')+'])\n')
  writeFileSync(join(dir,'manifest.js'),header+'export default '+JSON.stringify(all,null,2)+'\n')
  return all
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  for(const [key,list] of Object.entries(generate()))console.log(key,list.map(m=>m.id).join(' ')||'—')
}
