import {existsSync,readFileSync} from 'node:fs'
import {lock,check} from './assets.mjs'
for(const name of Object.keys(lock.files))check(name,readFileSync('assets/private/'+name))
if(existsSync('assets/private/cases.json'))await import('../test/last-layer.mjs')
else console.log('未导入可选的 100 条同类案例，跳过本机案例索引验证。')
