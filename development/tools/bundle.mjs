import {build} from 'esbuild'

// 表达式按脚本包处理，不依赖 import map、在线 CDN 或 file: 下的跨文件模块请求。
export async function bundle(entry){
  const result=await build({
    entryPoints:[entry],bundle:true,format:'iife',platform:'browser',target:'chrome120',
    charset:'utf8',minify:true,legalComments:'none',write:false
  })
  return result.outputFiles[0].text.replace(/<\/script/gi,'<\\/script')
}
