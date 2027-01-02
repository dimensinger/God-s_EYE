import {createRequire} from 'node:module'
import {pathToFileURL} from 'node:url'
import {resolve} from 'node:path'
import {existsSync,mkdirSync} from 'node:fs'
mkdirSync('assets',{recursive:true})
const paths=[
  '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome','/usr/bin/chromium','/usr/bin/chromium-browser','/usr/bin/microsoft-edge',
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'
]
const chrome=process.env.CHROME||paths.find(path=>existsSync(path))
import assert from 'node:assert/strict'
const p=createRequire(import.meta.url)(process.env.PUPPETEER||'puppeteer-core')
export const pause=ms=>new Promise(ok=>setTimeout(ok,ms))
// 用例里的断言按中文界面书写。language 为 null 时不预设，由页面自己判断。
export async function run(target,fn,{language='zh',args=[]}={}){
 if(target==='GodsEye-Wired-Blind.html')target=process.env.GE_HTML||'dist/GodsEYE.html'
 if(!chrome)throw Error('请用 CHROME 指定已安装的 Chrome、Chromium 或 Edge 可执行文件')
 if(['pressure.html','render.html','portrait.html'].includes(target))target='dist/'+target
 const browser=await p.launch({executablePath:chrome,headless:true,args:[
  '--no-first-run','--no-default-browser-check','--disable-background-networking',
  '--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream','--disable-background-timer-throttling','--disable-renderer-backgrounding',...args]})
 let code=0
 const page=await browser.newPage()
 const problems=[]
 try{
  page.on('pageerror',e=>{console.log('ERROR',e);problems.push(String(e))})
  page.on('request',r=>{if(!/^(file:|data:|blob:)/.test(r.url()))problems.push(r.url())})
  page.on('console',m=>{if(m.type()==='error')console.log('console',m.text().substring(0,260))})
  await page.setOfflineMode(true)
  if(language)await page.evaluateOnNewDocument(code=>{try{localStorage.setItem('godseye.modular.language',code)}catch{}},language)
  await page.setViewport({width:1420,height:930})
  await page.goto(pathToFileURL(resolve(target)).href)
  await fn(page,browser)
  assert.deepEqual(problems,[])
 }catch(e){console.log(e,await page.evaluate(()=>document.body.innerText.slice(-330)));code=1}
 finally{await Promise.race([browser.close(),pause(3500)]);process.exit(code)}
}
