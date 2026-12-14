export default {
  batch:{live:4,file:8},
  async create({navigator,onnx}){
    const adapter=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'})
    if(!adapter||adapter.info?.isFallbackAdapter)throw Error('未检测到硬件 WebGPU')
    const description=[adapter.info?.vendor,adapter.info?.architecture].filter(Boolean).join(' ')
    return onnx('webgpu',description)
  }
}
