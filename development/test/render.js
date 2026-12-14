import {BufferTarget,Output,Mp4OutputFormat,VideoSample,VideoSampleSource} from 'mediabunny'
import * as c from '../src/adapters/puzzles/333/blind/bld-cube.js'
import {drawCube} from '../src/adapters/puzzles/333/blind/bld-scene.js'
import {examples} from '../src/adapters/puzzles/333/blind/bld-examples.js'
import {LocalWorker} from '../src/core/client.js'
import {finishBlind} from '../src/adapters/puzzles/333/blind/bld-finish.js'
import phys from '../src/vendor/min2phase.js'
const client=new LocalWorker()
window.init=()=>client.init('auto','A')
window.generate=async function({words=examples.join(' '),cfg=c.defaultScheme(),cut=null,hold=6,tilt=31,yaw=33,scale=.66,rate=30,mask=false,jitter=2.5}={}){
 const seq=c.parseMoves(words),inv=[...seq].reverse().map(c.invert).reduce(c.turn,c.identity)
 const initial=c.toPhysical(c.aligned(inv),c.basis(cfg))
 const scramble=c.parseMoves(phys.solve(initial)).reverse().map(c.invert).join(' ')
 if(phys.fromScramble(scramble)!==initial)throw Error('scramble')
 const expected=seq.slice(0,cut??seq.length)
 const path=c.walk(initial,expected.map((move,i)=>({move,ms:i*hold/rate*1000})),cfg,true)
 const canvas=document.getElementById('render')
 const ctx=canvas.getContext('2d',{alpha:false})
 const target=new BufferTarget,output=new Output({target,format:new Mp4OutputFormat({fastStart:'in-memory'})})
 const video=new VideoSampleSource({codec:'avc',bitrate:3500000,latencyMode:'quality',keyFrameInterval:1})
 output.addVideoTrack(video);await output.start()
 const lead=Math.round(rate*.9),tail=Math.round(rate*.54),N=lead+hold*expected.length+tail
 const mark={at:(N-Math.round(rate*.38))/rate,slack:160,blind:true}
 const roi={x:.5,y:.5,size:Math.min(1.3,scale*1.55)}
 for(let i=0;i<N;i++){
  const pos=(i-lead)/hold,step=Math.max(0,Math.min(Math.floor(pos),expected.length))
  const u=pos<0||pos>=expected.length?0:Math.max(0,Math.min(1,(pos-step-.1)*1.66))
  const angle=u*u*(3-2*u)
  ctx.fillStyle='#534e49';ctx.fillRect(0,0,640,360)
  drawCube(ctx,640,360,cfg,{yaw:yaw+jitter*Math.sin(i*.048),pitch:tilt+jitter*Math.sin(i*.084),showShadow:false,modelScale:scale,
    state:path.states[step],move:expected[step],amount:angle,guide:false,letters:false})
  if(mask){
    ctx.fillStyle='#c49478'
    for(const x of [-1,1]){
      ctx.beginPath();ctx.ellipse(320+100*x,198+20*Math.sin(i*.06),46,85,x*.13,0,Math.PI*2);ctx.fill()
    }
  }
  const sample=new VideoSample(canvas,{timestamp:i/rate,duration:1/rate})
  await video.add(sample);sample.close()
 }
 await output.finalize()
 const file=new Blob([target.buffer],{type:'video/mp4'})
 window.movie={file,mark,initial,expected,roi,N,cfg,scramble}
 return {size:file.size,N,initial,scramble,at:mark.at,expected:expected.join(' ')}
}
window.testCase=async function(auto=true,imported=false){
 const {file,mark,initial,expected,roi,N,cfg}=window.movie
 const opts={model:'A',locator:'auto',roi:auto?null:roi}
 const answer=await client.ask('video',{file,initial,opts,deep:true,mark:imported?{...mark,slack:35}:mark})
 const out=finishBlind({initial,scheme:cfg,sync:{start:0},duration_ms:mark.at*1000},answer)
 const b=out.result.blind
 return {ok:out.result.ok,gate:answer.stopCheck,method:answer.method,source:answer.info.locator,ms:Math.round(answer.info.wall),net:answer.info.points,
   note:out.result.reason,score:answer.track?.quality,actual:out.result.events?.map(e=>e.display).join(' '),candidate:c.walk(initial,answer.events||[],cfg).steps.map(e=>e.display).join(' '),
   chapters:b?.chapters.map(ch=>[ch.kind,ch.end]),cut:b?.cut}
}
