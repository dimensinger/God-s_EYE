import {zh} from '../../../core/stored-text.js'
export default {
  batch:{live:4,file:8},
  async create({navigator,onnx}){
    const adapter=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'})
    if(!adapter||adapter.info?.isFallbackAdapter)throw Error(zh('compute.noWebgpu'))
    const description=[adapter.info?.vendor,adapter.info?.architecture].filter(Boolean).join(' ')
    return onnx('webgpu',description)
  }
}
