import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import {gzipSync} from 'node:zlib'
import {fileURLToPath} from 'node:url'

export const root=fileURLToPath(new URL('../',import.meta.url))
export const sha256=bytes=>createHash('sha256').update(bytes).digest('hex')
export const lock=JSON.parse(readFileSync(root+'assets.lock.json','utf8'))
export function check(name,bytes,expected=lock.files[name]){
  if(!expected||bytes.length!==expected.size||sha256(bytes)!==expected.sha256)
    throw Error('资源版本或校验和不符 · '+name)
  return bytes
}
export function pack(bytes){
  return {size:bytes.length,sha256:sha256(bytes),data:gzipSync(bytes,{level:6}).toString('base64')}
}
export function jsonScript(value){
  return JSON.stringify(value).replaceAll('<','\\u003c')
}
