export default {
  matches:()=>true,
  encoders:[['avc','no-preference'],['avc','prefer-software'],['vp8','prefer-software'],['vp8','no-preference']],
  bufferMiB:160, bufferSeconds:.65, maxPending:40, inferenceQueue:16, previewMs:85
}
