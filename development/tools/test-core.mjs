import {existsSync,mkdirSync} from 'node:fs'
mkdirSync('assets',{recursive:true})
if(!process.env.GE_WASM&&!existsSync('assets/private/engine.wasm')){
  if(existsSync('assets/compiled/engine.wasm'))process.env.GE_WASM='assets/compiled/engine.wasm'
  else{
    console.log('未提供三阶 Wasm。本次跳过 48 组内核搜索，保留 JS 坐标、分组和复盘校验。')
    process.env.GE_SKIP_NATIVE='1'
  }
}
await import('../test/core.mjs')
