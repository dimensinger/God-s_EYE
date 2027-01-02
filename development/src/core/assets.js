// 资源从当前 HTML 的只读块取出。WASM 运行时和动态模块均由内存生成。
import {zh} from './stored-text.js'
export class Assets {
  constructor(entries) { this.entries = entries }
  async bytes(name) {
    const entry = this.entries[name]
    if (!entry||!Object.hasOwn(this.entries,name)) throw Error(zh('assets.missing',{name}))
    const gzip = Uint8Array.fromBase64 ? Uint8Array.fromBase64(entry.data) :
      Uint8Array.from(atob(entry.data), c => c.charCodeAt(0))
    const stream = new Blob([gzip]).stream().pipeThrough(new DecompressionStream('gzip'))
    const bytes = new Uint8Array(await new Response(stream).arrayBuffer())
    const digest = await crypto.subtle.digest('SHA-256', bytes)
    const hash = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('')
    if (bytes.length!==entry.size||hash !== entry.sha256) throw Error(zh('assets.corrupt',{name}))
    return bytes
  }
}

