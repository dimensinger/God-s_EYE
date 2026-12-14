import {run} from './edge.mjs'
import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
await run('pressure.html',async page=>{
 const out=await page.evaluate(()=>checkPressure())
 const [old,now,over,after]=out
 console.log(JSON.stringify(out))
 writeFileSync('assets/pressure.json',JSON.stringify(out,null,2))
 assert(old.frames<old.input)
 assert.equal(now.frames,now.input)
 assert.equal(now.stats.drops,0)
 assert.equal(now.issue,'')
 assert(over.stats.drops>0)
 assert.equal(over.input-over.frames,over.stats.drops)
 assert.match(over.issue,/录像队列积压/)
 assert(over.stats.switched)
 assert.equal(after.stats.drops,0)
 assert.equal(after.frames,after.input)
 assert.equal(after.issue,'')
})
