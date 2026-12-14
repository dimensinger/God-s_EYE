// 仅在浏览器明确报告内存不超过 4 GiB 时启用。未报告视为未知。
export default {
  matches:({memoryGB})=>memoryGB>0&&memoryGB<=4,
  tune:({cores})=>({bufferMiB:64,bufferSeconds:.45,maxPending:18,inferenceQueue:6,
    previewMs:cores>0&&cores<=4?180:130})
}
