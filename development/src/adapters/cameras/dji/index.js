export default {
  source:'external',
  matches:({label})=>/osmo|pocket|dji|大疆/i.test(label),
  formats:['1920x1080x50','1280x720x50'],
  // 不强制改变帧率。先争取用户指定的帧率，设备拒绝时再由浏览器协商。
  constraints:({width,height,fps})=>[
    {width:{ideal:width},height:{ideal:height},frameRate:{exact:fps}},
    {width:{ideal:width},height:{ideal:height},frameRate:{ideal:fps}}
  ]
}
