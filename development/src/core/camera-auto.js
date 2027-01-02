// 默认画面怎么挑。竖的上下看得最多，其次 4:3 和方的，最后才是 16:9。
// 只认相机自己能开的规格，不让浏览器从横画面里裁一条冒充竖的。帧率至少 24。
export const tallSpecs=['1080x1920x30','1440x1920x30','1328x1760x30','720x1280x30']
export const squarishSpecs=['1552x1552x30','1920x1440x30','1760x1328x30','1600x1200x30','1280x960x30']
export const wideSpec='1920x1080x30'
const pause=ms=>new Promise(ok=>setTimeout(ok,ms))

export function nativePlan({width,height,fps}){
  return {width:{exact:width},height:{exact:height},resizeMode:{exact:'none'},frameRate:{min:Math.min(fps,24),ideal:fps,max:fps}}
}
async function limits(media,device){
  const list=await media?.enumerateDevices?.().catch(()=>[])||[]
  const caps=list.find(d=>d.kind==='videoinput'&&(d.deviceId===device?.deviceId||d.label===device?.label))?.getCapabilities?.()
  return caps?.width?.max&&caps?.height?.max?{width:caps.width.max,height:caps.height.max}:null
}
// 相机有竖画面时，报出来的最大高度不会小于最大宽度。
// 有却打不开，是别的页面或软件正占着它，浏览器只肯给对方在用的那种。
export async function occupied(media,device,spec){
  const [w,h]=spec.split('x').map(Number),max=await limits(media,device)
  return h>=w&&!!max&&max.height>=max.width&&max.height>=h
}
// 依次试竖的、4:3 或方的，都开不出来才用 16:9。
export async function openBest({cameras,media,device,active=()=>true}){
  const open=(spec,native)=>cameras.open({media,device,spec,active,native})
  if(cameras.ports.includes(device))return open(cameras.formats(device)[0][0])
  for(let round=0;;round++){
    for(const spec of [...tallSpecs,...squarishSpecs])try{return await open(spec,true)}
    catch(e){if(e.name!=='OverconstrainedError')throw e}
    // 刚关掉的相机，系统收回要一点时间。
    if(round<2&&active()&&await occupied(media,device,tallSpecs[0])){await pause(350);continue}
    return open(wideSpec)
  }
}
