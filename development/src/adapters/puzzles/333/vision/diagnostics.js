// 仅在计算结束后序列化实际送入搜索的格心，不把打乱、计时或手序写进感知数据。
const round=x=>Math.round(x*1e6)/1e6
const faces='URFDLB'
export function pointFrame(t,roi,{matrix,tiles}){
  const points=[]
  for(let i=0,j=0;i<matrix.length;i+=22,j+=3){
    let color=0
    for(let k=1;k<6;k++)if(matrix[i+3+k]>matrix[i+3+color])color=k
    const x=roi.x+((matrix[i+1]+.5)/192-.5)*roi.w
    const y=roi.y+((matrix[i+2]+.5)/192-.5)*roi.h
    points.push([round(x),round(y),faces[color],round(matrix[i]),tiles[j],tiles[j+1],tiles[j+2],
      matrix[i+21]>.5,...Array.from(matrix.subarray(i+3,i+9),round)])
  }
  return {t,roi:[roi.x,roi.y,roi.w,roi.h].map(round),points}
}
export async function encodePoints(clip,info,origin){
  const schema={version:1,origin,source:info.source,model:info.model,model_sha256:info.modelHash,
    locator:info.locator,provider:info.provider,color_retry:!!info.light?.ok,
    yellow_white:info.yellowWhite,recovery:info.recovery,
    timebase:info.source==='live'?'capture_seconds':'video_seconds',hz:info.hz,
    roi_columns:['center_x','center_y','width','height'],coordinates:'normalized_image_top_left',
    columns:['x','y','color','confidence','r','g','b','center','white','red','green','yellow','orange','blue'],
    colors:{U:'white',R:'red',F:'green',D:'yellow',L:'orange',B:'blue'}}
  // 分段生成，避免长片的整个对象树和副本同时驻留。
  const parts=[JSON.stringify(schema).slice(0,-1)+',"frames":[']
  const rows=clip.corrected||clip.rows
  for(let i=0;i<rows.length;i+=100){
    const group=rows.slice(i,i+100).map((r,j)=>pointFrame(clip.times[i+j],clip.rois[i+j],r))
    if(i)parts.push(',')
    parts.push(JSON.stringify(group).slice(1,-1))
  }
  const raw=new Blob([...parts,']}'],{type:'application/json'})
  if(typeof CompressionStream!=='function')return raw
  const compressed=raw.stream().pipeThrough(new CompressionStream('gzip'))
  return new Response(compressed,{headers:{'Content-Type':'application/gzip'}}).blob()
}
export function passLog(answer){
  const {ok,reason,stopCheck,attempts,method,summary,info}=answer
  return {ok,reason,stopCheck,attempts,method,summary,info}
}
