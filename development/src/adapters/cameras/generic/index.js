export default {
  source:'computer',
  matches:()=>true,
  formats:['1920x1080x30','1920x1080x60','1280x720x60','1280x720x30',
    '1920x1080x25','1920x1080x24','640x480x30'],
  constraints:({width,height,fps})=>[
    {width:{ideal:width},height:{ideal:height},frameRate:{ideal:fps,max:fps}},
    {width:{ideal:width},height:{ideal:height},frameRate:{ideal:fps}}
  ]
}
