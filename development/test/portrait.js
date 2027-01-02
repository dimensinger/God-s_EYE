// 合成一段复原录像，魔方可放在竖、方、横画面的任意位置，供 test/portrait-ui.mjs 当假相机的画面。
import {BufferTarget,Output,Mp4OutputFormat,VideoSample,VideoSampleSource} from 'mediabunny'
import * as c from '../src/adapters/puzzles/333/blind/bld-cube.js'
import {drawCube} from '../src/adapters/puzzles/333/blind/bld-scene.js'
import {LocalWorker} from '../src/core/client.js'
import phys from '../src/vendor/min2phase.js'
const client=new LocalWorker()
const cfg=c.defaultScheme()
window.init=()=>client.init('auto','A')
const surface=(w,h)=>new OffscreenCanvas(w,h).getContext('2d',{willReadFrequently:true})
// 魔方在 900 见方的画布上的实际外框，用来把“宽度”和“出画比例”换算成像素。
function extent(){
  const g=surface(900,900)
  drawCube(g,900,900,cfg,{yaw:33,pitch:31,showShadow:false,guide:false,letters:false})
  const {data}=g.getImageData(0,0,900,900)
  let l=900,r=0,t=900,b=0
  for(let y=0;y<900;y++)for(let x=0;x<900;x++)if(data[4*(y*900+x)+3]>128){l=Math.min(l,x);r=Math.max(r,x);t=Math.min(t,y);b=Math.max(b,y)}
  return Math.max(r-l,b-t)+1
}
let unit
const scrambleOf=initial=>c.parseMoves(phys.solve(initial)).reverse().map(c.invert).join(' ')
// size 为魔方外框的像素宽。x、y 为中心的归一化位置。sway 为晃动幅度，以魔方宽为单位。
window.trial=async({w,h,size,x=.5,y=.5,sway=.04,rough=true,blur=1.2,noise=16,words="R U R' U' F2 L D' B R2 U' L' F"})=>{
  unit??=extent()
  const seq=c.parseMoves(words),inv=[...seq].reverse().map(c.invert).reduce(c.turn,c.identity)
  const initial=c.toPhysical(c.aligned(inv),c.basis(cfg)),hold=6,rate=30
  const path=c.walk(initial,seq.map((move,i)=>({move,ms:i*200})),cfg,true)
  const canvas=new OffscreenCanvas(w,h),ctx=canvas.getContext('2d',{alpha:false}),cube=surface(900,900)
  const target=new BufferTarget,output=new Output({target,format:new Mp4OutputFormat({fastStart:'in-memory'})})
  const video=new VideoSampleSource({codec:'avc',bitrate:8e6,latencyMode:'quality',keyFrameInterval:1})
  output.addVideoTrack(video);await output.start()
  const grain=surface(256,256),dots=grain.createImageData(256,256)
  let seed=7
  for(let i=0;i<dots.data.length;i+=4){
    seed=(seed*1103515245+12345)&0x7fffffff
    dots.data[i]=dots.data[i+1]=dots.data[i+2]=seed>>16&255;dots.data[i+3]=noise
  }
  grain.putImageData(dots,0,0)
  const N=16+hold*seq.length+12,k=size/unit
  for(let i=0;i<N;i++){
    const pos=(i-16)/hold,step=Math.max(0,Math.min(Math.floor(pos),seq.length))
    const u=pos<0||pos>=seq.length?0:Math.max(0,Math.min(1,(pos-step-.1)*1.66))
    cube.clearRect(0,0,900,900)
    drawCube(cube,900,900,cfg,{yaw:33+3*Math.sin(i*.048),pitch:31+3*Math.sin(i*.084),showShadow:false,guide:false,letters:false,
      state:path.states[step],move:seq[step],amount:u*u*(3-2*u)})
    const cx=x*w+size*sway*Math.sin(i*.11),cy=y*h+size*sway*Math.sin(i*.083+1)
    ctx.filter='none'
    const wall=ctx.createLinearGradient(0,0,0,h);wall.addColorStop(0,'#8d8a83');wall.addColorStop(1,'#4d4843')
    ctx.fillStyle=wall;ctx.fillRect(0,0,w,h)
    if(rough)ctx.filter='blur('+blur+'px)'
    ctx.drawImage(cube.canvas,cx-450*k,cy-450*k,900*k,900*k)
    if(rough){
      ctx.fillStyle='#c49478'
      for(const side of [-1,1]){
        ctx.beginPath();ctx.ellipse(cx+side*.52*size,cy+.12*size+.04*size*Math.sin(i*.4+side),.15*size,.3*size,side*.25,0,2*Math.PI);ctx.fill()
      }
      ctx.filter='none'
      const ox=i*37%256,oy=i*91%256
      ctx.fillStyle=ctx.createPattern(grain.canvas,'repeat')
      ctx.save();ctx.translate(-ox,-oy);ctx.fillRect(0,0,w+256,h+256);ctx.restore()
    }
    const sample=new VideoSample(canvas,{timestamp:i/rate,duration:1/rate})
    await video.add(sample);sample.close()
  }
  await output.finalize()
  const file=new Blob([target.buffer],{type:'video/mp4'})
  window.movie={file,scramble:scrambleOf(initial),moves:seq.length,at:(16+hold*seq.length+4)/rate}
  let a
  try{a=await client.ask('video',{file,initial,opts:{model:'A',locator:'auto',roi:null},deep:true,mark:null})}
  catch(e){return {ok:false,reason:e.message}}
  return {ok:!!a.ok&&a.events.length===seq.length,reason:a.reason}
}
