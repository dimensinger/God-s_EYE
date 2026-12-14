// 将匹配条件换为设备面板显示的型号。先请求指定帧率，再尝试相同机位的协商模式。
export default {
  source:'external',
  matches:({label})=>/GE Lab UVC/i.test(label),
  formats:['1280x720x120','640x480x120'],
  constraints:({width,height,fps})=>[
    {width:{exact:width},height:{exact:height},frameRate:{exact:fps}},
    {width:{ideal:width},height:{ideal:height},frameRate:{ideal:fps}}
  ]
}
