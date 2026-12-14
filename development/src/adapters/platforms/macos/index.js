// 系统录屏与硬件编码器可能争用，保留原版的软件优先策略。
export default {
  matches:({platform})=>/mac/i.test(platform),
  encoders:[['avc','prefer-software'],['vp8','prefer-software'],['avc','no-preference'],['vp8','no-preference']]
}
