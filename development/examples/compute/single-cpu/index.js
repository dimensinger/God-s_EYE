// 在“训练设置”中手动选择，适合单次推理占用过高的设备。需要含 ORT 的构建。
export default {
  batch:{live:1,file:1},
  create:({onnx})=>onnx('wasm','单帧 CPU')
}
