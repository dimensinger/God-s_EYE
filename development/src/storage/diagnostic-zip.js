// 录像已经压缩，使用 ZIP 的 STORE 模式。按流计算 CRC，输出直接引用源 Blob。
// 文件大小、偏移或目录数超过经典 ZIP 范围时，仅为超限字段写入 ZIP64 扩展。
import {zh} from '../core/stored-text.js'
const max32=0xffffffff, max16=0xffff
const table=Uint32Array.from({length:256},(_,i)=>{
  for(let j=0;j<8;j++)i=(i>>>1)^((i&1)?0xedb88320:0)
  return i
})
function bytes(...fields){
  const out=new Uint8Array(fields.reduce((n,[size])=>n+size,0))
  const v=new DataView(out.buffer)
  let offset=0
  for(const [size,x] of fields){
    if(size===8)v.setBigUint64(offset,BigInt(x),true)
    else if(size===4)v.setUint32(offset,x,true)
    else v.setUint16(offset,x,true)
    offset+=size
  }
  return out
}
async function checksum(file,signal,progress){
  let crc=max32,done=0
  const reader=file.stream().getReader()
  try{
    while(true){
      signal?.throwIfAborted()
      const chunk=await reader.read()
      if(chunk.done)break
      const a=chunk.value
      for(let i=0;i<a.length;i++)crc=(crc>>>8)^table[(crc^a[i])&255]
      done+=a.length
      progress?.(done,file.size)
    }
  }finally{reader.releaseLock()}
  if(done!==file.size)throw Error(zh('zip.shortRead'))
  return (crc^max32)>>>0
}
function extra(...values){
  if(!values.length)return new Uint8Array()
  return bytes([2,1],[2,8*values.length],...values.map(v=>[8,v]))
}
export class DiagnosticZip{
  constructor(signal){
    this.signal=signal
    this.parts=[];this.directory=[];this.offset=0;this.names=new Set()
  }
  async add(path,value,progress){
    this.signal?.throwIfAborted()
    if(this.names.has(path)||!/^[a-zA-Z0-9_-]+(?:\/[a-zA-Z0-9_-]+)*\.[A-Za-z0-9]+$/.test(path))
      throw Error(zh('zip.badName'))
    const name=new TextEncoder().encode(path)
    const file=value instanceof Blob?value:new Blob([typeof value==='string'?value:JSON.stringify(value,null,2)+'\n'])
    const size=file.size,crc=await checksum(file,this.signal,progress)
    const sizes=size>=max32?[size,size]:[],offsets=this.offset>=max32?[this.offset]:[]
    const local=extra(...sizes),central=extra(...sizes,...offsets)
    const version=central.length?45:20
    const fields=[[2,version],[2,0x800],[2,0],[2,0],[2,33],[4,crc],[4,Math.min(size,max32)],[4,Math.min(size,max32)],[2,name.length]]
    const header=bytes([4,0x04034b50],...fields,[2,local.length])
    this.parts.push(header,name,local,file)
    this.directory.push(bytes([4,0x02014b50],[2,version],...fields,[2,central.length],[2,0],[2,0],[2,0],[4,0],[4,Math.min(this.offset,max32)]),name,central)
    this.names.add(path)
    this.offset+=header.length+name.length+local.length+size
  }
  finish(){
    this.signal?.throwIfAborted()
    const n=this.names.size,cd=new Blob(this.directory),start=this.offset,tail=[]
    if(n>=max16||cd.size>=max32||start>=max32){
      tail.push(bytes([4,0x06064b50],[8,44],[2,45],[2,45],[4,0],[4,0],[8,n],[8,n],[8,cd.size],[8,start]),
        bytes([4,0x07064b50],[4,0],[8,start+cd.size],[4,1]))
    }
    tail.push(bytes([4,0x06054b50],[2,0],[2,0],[2,Math.min(n,max16)],[2,Math.min(n,max16)],
      [4,Math.min(cd.size,max32)],[4,Math.min(start,max32)],[2,0]))
    return new Blob([...this.parts,cd,...tail],{type:'application/zip'})
  }
}
