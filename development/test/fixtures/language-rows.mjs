// 覆盖成绩栏每种徽标和详情里每条提示的合成成绩。原句按旧版写入的样子逐字保存，用来核对老数据的显示。
import {readFileSync} from 'node:fs'
import physics from '../../src/vendor/min2phase.js'
import {FRAMES,advance,viewBasis,mul} from '../../src/adapters/puzzles/333/review/view-math.js'
import {packPose} from '../../src/adapters/puzzles/333/vision/view-evidence.js'
import {analyze,solved} from '../../src/adapters/puzzles/333/review/phases.js'
import {lastLayer} from '../../src/adapters/puzzles/333/review/last-layer.js'
import {defaultScheme} from '../../src/adapters/puzzles/333/blind/bld-cube.js'
import {example} from '../../src/adapters/puzzles/333/blind/bld-examples.js'

globalThis.GE_PHASES=JSON.parse(readFileSync(new URL('../../src/data/phases.json',import.meta.url),'utf8'))
const moves="R U R' L' U' L R' U R U L U' L' F R U R' U' F' R U R' U' R' F R2 U' R' U' R U R' F' U'".split(' ')
const inverse=moves.slice().reverse().map(m=>m.endsWith("'")?m[0]:m.endsWith('2')?m:m+"'").join(' ')
const initial=physics.fromScramble(inverse)
const events=moves.map((move,i)=>({move,sec:5+i*.29,ms:680+i*290,frame:150+i*9}))
events.forEach(e=>{e.sec=3+e.ms/1000})
const duration=events.at(-1).ms+420
const phases=await analyze(initial,events,duration,'D')
const custom=structuredClone(phases)
custom.ambiguous=true
custom.chapters[0]={...custom.chapters[0],name:'XXC',note:'十字带入 FR、FL'}
custom.chapters[1].note='随十字完成';custom.chapters[2].note='初态已有';custom.chapters[3].note='与上一对同步'
custom.chapters[4].note='末槽后顶棱已定向';custom.chapters[5].note='疑似一段完成末层'
function trace(hz){
  const poses=[],times=[]
  let frame=FRAMES.find(g=>g.top==='D'&&g.front==='F')
  const next=advance(frame,'y')
  for(let k=0;k<14*hz;k++){
    const sec=k/hz
    if(sec>6.02)frame=next
    poses.push(...mul(viewBasis('left',31,7),frame.rows),.96);times.push(sec)
  }
  return packPose(poses,times)
}
const id=n=>'00000000-0000-4000-8000-'+String(n).padStart(12,'0')
const gate=(status,extra={})=>({status,frames:9,conflicts:4,slack:35,...extra})
const info={provider:'webgpu',adapter:'apple',model:'A',source:'video',frames:420,hz:30,stride:2,points:21.4,locator:'geometry',tracking:900,inference:2100,
  gateMs:3.2,search:800,poseMs:14.4,wall:4100,review:{ok:false,firstMs:1200,extraMs:2400,light:{retry:true,ok:false,ms:310}}}
const capture={codec:'avc',preference:'prefer-software',width:1280,height:720,encoded:400,received:420,inputGapMs:64,duplicates:1,peak:6,limit:39,drops:4,maxAddMs:22}
const good=(more={})=>({ok:true,events,phases,final:solved,...more})
const bad=(reason,more={})=>({ok:false,reason,...more})

export const video=[]
const list=[
  {analysis:'ready',tps:phases.tps,result:good()},
  {analysis:'ready',tps:phases.tps,result:good({phases:custom,late_turns:{count:3,ms:240.4},tailCaution:{remaining:1,ms:33}})},
  {analysis:'ready',tps:phases.tps,manualStop:true,stopCheck:gate('manual'),result:good({tailCaution:{remaining:0,ms:0},events:events.map((e,i)=>i>30?{...e,inferred:true}:e)}),
    prestart:null,stopBefore:{}},
  {analysis:'ready',tps:phases.tps,dnf:true,prestart:{count:2},manualStop:true,stopCheck:gate('manual'),result:good()},
  {analysis:'ready',tps:phases.tps,imported:true,estimated:true,result:good({viewTrace:trace(60)}),expandWide:true},
  {analysis:'ready',tps:phases.tps,camera:'phone',result:good({viewTrace:trace(10)})},
  {analysis:'failed',camera:'builtin',media:'failed',media_note:'录像保存失败，请检查浏览器存储空间。QuotaExceededError',
    result:bad('流式识别未复原，离线复查失败 · 有效画面共 40 帧，实测 3.2 FPS，解算需要 5 至 125 FPS。',{fallback:'流式画面不连续'})},
  {analysis:'failed',camera:'external',stopCheck:gate('assumed'),media_note:'录像已按上限自动清理，成绩和解算结果已保留。',media:'released',result:bad('未找到能复原的完整手序')},
  {analysis:'skipped',camera:'usb',dnf:true,stopCheck:gate('unsolved'),media_note:'录像失败 · 没有相机权限，请允许浏览器使用摄像头后重试',
    result:bad('连续多帧有明显混色。若确认拍表时已复原，可手动核验通过。')},
  {analysis:'skipped',wrong:true,check:'wrong',camera:'usb'},
  {analysis:'skipped',wrong:true,check:'wrong',camera:'usb',media:'ready',bytes:9},
  {analysis:'none',wrong:true,manualFlag:true,media:'released',media_note:'录像已手动删除。'},
  {analysis:'none',wrong:true,media:'none'},
  {analysis:'none'},
  {analysis:'none',media:'ready',bytes:9,camera:'computer'},
  {analysis:'failed',imported:true,estimated:true,result:bad('没有持续识别到魔方')},
  {analysis:'pending',media_note:'录像中途相机断开，手序可能不完整。'},
  {analysis:'ready',tps:phases.tps,camera:'external',media:'ready',bytes:9,result:good({info:{...info,source:'live',review:{ok:true,firstMs:1,extraMs:2}},method:'短缺口',mirror:true,feedback:2210,
    liveInfo:{frames:400,wall:5200}}),videoHealth:{frames:391,seconds:12.1,hz:29.4,gap:.41,capture,
    issue:'录像不完整 · 共 391 帧，最长有 0.41 秒没有新画面。 录像队列积压，跳过 4 帧。 下一把将尝试备用编码。'}},
  {analysis:'failed',camera:'external',media:'ready',bytes:9,result:bad('WebGPU · 未检测到硬件 WebGPU / CPU · WebAssembly · 没有可用的计算模块',{info,method:'前向',wait:4300}),
    videoHealth:{frames:null,issue:'无法核验录像的帧数和时长，请检查原片。',capture:{...capture,preference:'no-preference',duplicates:0}}}
]
export const rows=list.map((r,i)=>{
  const row={record_id:id(i+1),num:i+1,groupNum:i+1,groupId:'standard',mode:'standard',puzzleId:'333',scramble:inverse,initial,
    duration_ms:duration,inspection_ms:3000,sync:{start:3},stopped_at:1700000000000+i*60000,media:'none',bytes:0,cameraSide:'left',...r}
  if(row.media==='ready')video.push(row.record_id)
  return row
})
const other=(n,groupId,mode,more)=>({record_id:id(n),num:n,groupNum:n,groupId,mode,puzzleId:'333',scramble:inverse,initial,duration_ms:41230,inspection_ms:0,
  stopped_at:1700000000000+n*60000,media:'none',bytes:0,analysis:'none',...more})
const scheme=defaultScheme()
const strip=({demo,...r})=>r
rows.push(
  other(101,'blind','blind',{...strip(example(scheme,false)),scheme,camera:'usb'}),
  other(102,'blind','blind',{...strip(example(scheme,true)),scheme,camera:'usb'}),
  other(103,'blind','blind',{scheme,analysis:'failed',result:bad('画面时间中断。未找到可确认归位的完整块组。')}),
  other(104,'smart','smart',{analysis:'ready',tps:3.1,result:good()}),
  other(105,'smart','smart',{analysis:'failed',dnf:true,prestart:{count:1},result:bad('手序从打乱出发未能复原')})
)
for(const r of rows){r.record_id=r.record_id||id(999)}
export const bigGroup={id:id(900),name:'大阶训练',mode:'standard',puzzleId:'444'}
const scramble4="Rw U2 F'",r4={...other(201,bigGroup.id,'standard'),puzzleId:'444',scramble:scramble4}
const {createCube}=await import('../../src/core/cube.js')
const cube4=createCube({order:4,length:40})
r4.initial=cube4.parse(scramble4).initial
rows.push({...r4,analysis:'ready',result:{kind:'project',ok:true,origin:'manual',events:[{move:'F'},{move:'U2'},{move:"Rw'"}],final:cube4.home}},
  {...r4,record_id:id(202),num:202,groupNum:202})
export const groups=[{id:'standard',name:'日常练习',mode:'standard',puzzleId:'333'},{id:'blind',name:'盲拧练习',mode:'blind',puzzleId:'333'},
  {id:'smart',name:'智能练习',mode:'smart',puzzleId:'333'},bigGroup,{id:id(901),name:'旧模块',mode:'standard',puzzleId:'missing'}]
// 与第 1 把末层相同的合成案例，用来打开高手实例对比窗。没有影片，右侧显示读取失败。
const mine=lastLayer(rows[0]),alg={formula:"R U R' U'",top:'D',front:'F',pre:'U',post:"U'"}
export const cases=[{id:'001',solve:8000,...Object.fromEntries(['OLL','PLL'].map(k=>[k,{...mine[k],at:1,alg}]))}]
