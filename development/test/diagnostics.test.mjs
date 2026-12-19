import assert from 'node:assert/strict'
import test from 'node:test'
import {crc32,gunzipSync} from 'node:zlib'
import {DiagnosticZip} from '../src/storage/diagnostic-zip.js'
import {exportDiagnostics,timing} from '../src/storage/diagnostics.js'
import {encodePoints,pointFrame} from '../src/adapters/puzzles/333/vision/diagnostics.js'
import {Ledger,storedBytes} from '../src/storage/ledger.js'

const group={id:'standard',name:'测试/../../'}
const base={mode:'standard',groupId:group.id,record_id:'id1',num:1,sync:{start:1.25},
  initial:'test only',scramble:"R U' D",duration_ms:2100,stopped_at:1700000002100}
async function unpack(file){
  const bytes=Buffer.from(await file.arrayBuffer())
  assert.equal(bytes.readUInt32LE(-22+bytes.length),0x06054b50)
  const n=bytes.readUInt16LE(bytes.length-12)
  let position=bytes.readUInt32LE(bytes.length-6)
  const result={}
  for(let i=0;i<n;i++){
    assert.equal(bytes.readUInt32LE(position),0x02014b50)
    const local=bytes.readUInt32LE(position+42),size=bytes.readUInt32LE(position+24)
    const length=bytes.readUInt16LE(position+28)
    const name=bytes.subarray(position+46,position+46+length).toString()
    assert.equal(bytes.readUInt32LE(local),0x04034b50)
    const data=bytes.subarray(local+30+length,local+30+length+size)
    assert.equal(crc32(data),bytes.readUInt32LE(position+16))
    assert.equal(crc32(data),bytes.readUInt32LE(local+14))
    result[name]=name.endsWith('.json')?JSON.parse(data):data
    position+=46+length
  }
  return result
}

test('现场、手动标记、自动估时和缺失时间不混用',()=>{
  const t=timing(base)
  assert.equal(t.start_unix_ms,1700000000000)
  assert.equal(t.stop_s,3.35)
  assert.equal(timing({...base,imported:true}).start_unix_ms,null)
  assert.equal(timing({...base,imported:true,estimated:true}).stop_s,null)
  assert.equal(timing({...base,estimated:true,sync:{estimated:true,start:2}}).stop_s,4.1)
  assert.equal(timing({...base,sync:undefined}).start_s,null)
})
test('感知按整幅画面换算坐标，保留低置信度、中心与六色概率，不包含打乱或手序',async()=>{
  const matrix=new Float32Array(22)
  matrix.set([.32,95.5,47.5,0,.1,0,.9,0,0]);matrix[21]=1
  const r={matrix,tiles:new Uint8Array([243,255,140])}
  const roi={x:.6,y:.5,w:.3,h:.4}
  assert.deepEqual(pointFrame(0,roi,r).points[0],[.6,.4,'D',.32,243,255,140,true,0,.1,0,.9,0,0])
  const blob=await encodePoints({rows:[r],times:[.19],rois:[roi],scramble:'private'},
    {locator:'auto',source:'live',model:'A'},'recorded')
  const p=JSON.parse(gunzipSync(Buffer.from(await blob.arrayBuffer())))
  assert.equal(p.frames[0].t,.19);assert.equal(p.timebase,'capture_seconds')
  assert(!('scramble' in p));assert(!('initial' in p))
})
test('导出恰好所选记录，原片字节一致，缺片、失败、补算失败分开标注',async()=>{
  const video=new Blob([new Uint8Array([0,255,29,12])],{type:'video/mp4'})
  const rows=[{...base,analysis:'failed',result:{ok:false,reason:'缺口',attempts:[{name:'near'}]}},
    {...base,num:2,record_id:'id2',wrong:true,analysis:'skipped'},
    {...base,num:3,record_id:'id3',dnf:true,stopCheck:{status:'unsolved'},verification:{status:'match'}}]
  let calls=0
  const {file}=await exportDiagnostics({rows,group,media:async id=>id==='id2'?null:video,
    recompute:async()=>{if(++calls===2)throw Error('视频损坏');return new Blob(['{"origin":"recomputed","frames":[]}'])}})
  assert.equal(calls,2)
  const d=await unpack(file)
  assert.equal(d['manifest.json'].records.length,3)
  assert.deepEqual([...d['0001/video.mp4']],[0,255,29,12])
  assert.equal(d['0001/record.json'].scramble,base.scramble)
  assert.equal(d['0001/solver.json'].result.attempts[0].name,'near')
  assert.equal(d['0001/perception.json'].origin,'recomputed')
  assert.equal(d['0002/record.json'].video,null)
  assert.equal(d['0002/perception.json'].origin,'unavailable')
  assert.match(d['0003/perception.json'].reason,/视频损坏/)
  assert.equal(d['0003/solver.json'].stop_check.status,'unsolved')
  assert(!Object.keys(d).some(k=>k.includes('..')))
})
test('限制选择范围，取消时停止打包，拒绝重复和目录穿越',async()=>{
  await assert.rejects(exportDiagnostics({rows:[base,base],group}))
  await assert.rejects(exportDiagnostics({rows:[base],group:{id:'other'}}))
  const controller=new AbortController(),zip=new DiagnosticZip(controller.signal)
  await assert.rejects(zip.add('../a.txt','x'))
  await zip.add('one.txt','x')
  await assert.rejects(zip.add('one.txt','x'))
  controller.abort()
  assert.throws(()=>zip.finish(),{name:'AbortError'})
  await assert.rejects(zip.add('two.txt','x'),{name:'AbortError'})
})
test('超过存储上限，旧录像和对应的逐帧数据一起释放',()=>{
  const rows=[{...base,bytes:50,perception:new Blob(['12345'])},{...base,num:2,record_id:'b',bytes:20}]
  const deleted=[]
  new Ledger().evict(rows,{put(){}},{delete:k=>deleted.push(k)},72)
  assert.deepEqual(deleted,['id1'])
  assert.equal(storedBytes(rows[0]),0)
  assert.equal(storedBytes(rows[1]),20)
})

