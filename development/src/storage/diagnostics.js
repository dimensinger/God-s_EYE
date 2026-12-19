import {DiagnosticZip} from './diagnostic-zip.js'
import {groupKey} from './practice-groups.js'
import {puzzleId} from '../core/projects.js'

const intro='GodsEYE 诊断包 v1\n每个目录对应一把成绩，目录和记录编号的关系见 manifest.json。\n'+
  'video.* 为原片。record.json 记录打乱、初态与计时。相对时间用秒，绝对时间为 Unix 毫秒。导入日期不当作拍摄日期。\n'+
  'solver.json 保存判定、运行参数、各次搜索尝试与手序。未执行或未保存的历史日志无法还原。\n'+
  'perception.json 每帧包含时间 t、取景框 roi 与格心 points。坐标按整幅画面归一化，原点在左上。字段顺序见 columns，RGB 为 0–255。\n'+
  'recorded 为实际计算数据，recomputed 仅根据原片重新感知，unavailable 详见 reason。实时采集时间与录像编码时间可能有偏差，请按时间戳对齐。\n'+
  '含私人录像和成绩，分享前请核对。推断手序不作为标注真值。\n'

export function timing(r){
  const duration=Number.isFinite(r.duration_ms)?r.duration_ms:null
  const estimated=!!(r.estimated||r.sync?.estimated)
  // 导入时 stopped_at 只是保存日期。缺少 sync 的旧现场记录可由观察时长还原。
  const wall=!r.imported&&Number.isFinite(r.stopped_at)?r.stopped_at:null
  const offset=Number.isFinite(r.sync?.start)?r.sync.start:
    !r.imported&&Number.isFinite(r.inspection_ms)?r.inspection_ms/1000:null
  const start=estimated&&!r.sync?.estimated?null:offset
  return {clock:estimated?'estimated':r.imported?'manual':'timer',duration_ms:duration,
    inspection_ms:r.inspection_ms??null,recorded_at_ms:r.stopped_at??null,
    start_unix_ms:wall!=null&&duration!=null?wall-duration:null,stop_unix_ms:wall,
    start_s:start,stop_s:start!=null&&duration>0?start+duration/1000:null}
}

function videoName(blob){
  const mime=blob.type.split(';')[0].trim().toLowerCase()
  const suffix=({'video/mp4':'mp4','video/webm':'webm','video/quicktime':'mov','video/x-m4v':'m4v',
    'video/x-matroska':'mkv','video/ogg':'ogv'})[mime]||blob.name?.match(/\.(mov|m4v|mp4|webm|mkv)$/i)?.[1].toLowerCase()
  return 'video.'+(suffix||'bin')
}

function log(r){
  const result=r.result
  const reason=result?.reason||(r.wrong?'打乱错误，未获得可用手序':
    r.stopCheck?.status==='unsolved'?'停表未复原':!result?'未执行解算或原记录没有保存解算日志':null)
  return {version:1,record_id:r.record_id,analysis:r.analysis,reason,job_started_ms:r.jobStarted??null,
    wrong:!!r.wrong,dnf:!!r.dnf,manual_flag:!!r.manualFlag,manual_stop:!!r.manualStop,
    verification:r.verification??null,check:r.check??null,stop_check:r.stopCheck??null,
    prestart:r.prestart??null,before_manual_stop:r.stopBefore??null,options:r.options??null,
    result:result??null,last_unsuccessful_retry:r.lastRetry??null}
}
async function unpack(blob){
  if(blob.type!=='application/gzip')return blob
  return new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).blob()
}
async function points(r,video,recompute,signal){
  let reason
  if(r.perception?.size){
    try{
      return {file:await unpack(r.perception),origin:'recorded'}
    }catch{reason='原感知数据无法读取'}
  }
  if(video&&recompute&&puzzleId(r)==='333'&&(r.mode!=='smart'||r.imported)){
    try{
      const blob=await recompute(video,r.options||{})
      if(!blob?.size)throw Error('未生成格心数据')
      return {file:await unpack(blob),origin:'recomputed'}
    }catch(e){signal?.throwIfAborted();reason='补算失败 · '+e.message}
  }
  reason||=video?'此版本或项目没有可用的三阶视觉模型':'缺少原片和历史感知结果'
  return {file:{version:1,origin:'unavailable',reason,frames:[]},origin:'unavailable',reason}
}

// 只按传入的成绩读取，归档内路径由序号生成，不使用分组名、录像名或用户输入。
export async function exportDiagnostics({rows,group,media,recompute,signal,progress=()=>{},build}){
  if(!rows.length)throw Error('请先勾选成绩')
  if(new Set(rows.map(r=>r.record_id)).size!==rows.length||rows.some(r=>groupKey(r)!==group.id))
    throw Error('所选成绩已变化，请重新选择')
  const zip=new DiagnosticZip(signal)
  const manifest={schema:'GodsEYE.diagnostics',version:1,exported_at:new Date().toISOString(),
    export_build:build,group:{id:group.id,name:group.name},records:[]}
  for(const [index,r] of rows.entries()){
    signal?.throwIfAborted()
    const dir=String(index+1).padStart(4,'0')+'/'
    const status=(text,part=0)=>progress({text,index,count:rows.length,number:r.num,part})
    status('读取录像')
    const blob=await media(r.record_id)
    const video=blob?.size?blob:null,filename=video?videoName(video):null
    if(video)await zip.add(dir+filename,video,(done,total)=>status('打包原片',.6*done/total))
    status(r.perception?.size?'读取感知结果':video&&recompute?'检查并补算感知':'整理日志',.65)
    const trace=await points(r,video,recompute,signal)
    const item={record_id:r.record_id,number:r.num,directory:dir,puzzle_id:puzzleId(r),mode:r.mode,
      analysis:r.analysis,dnf:!!r.dnf,wrong:!!r.wrong,video:filename,perception:trace.origin,
      perception_issue:trace.reason??null}
    const record={...item,group_id:group.id,scramble:r.scramble??null,initial:r.initial??null,
      timing:timing(r),imported:!!r.imported,restored:!!r.restored,camera:r.camera??null,
      camera_side:r.cameraSide??null,media:r.media,media_note:r.media_note??(!video?'没有保存可用原片':null),
      video_bytes:video?.size||0,mime:video?.type||null,video_health:r.videoHealth??null}
    await zip.add(dir+'record.json',record)
    await zip.add(dir+'perception.json',trace.file)
    await zip.add(dir+'solver.json',log(r))
    manifest.records.push(item)
    status('整理完成',1)
  }
  await zip.add('manifest.json',manifest)
  await zip.add('README.txt',intro)
  return {file:zip.finish(),manifest}
}
