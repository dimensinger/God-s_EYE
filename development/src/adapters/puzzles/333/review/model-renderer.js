// 为 26 个带圆角的小方块建网格。每层以真实的法向为轴刚性转动。
import {say} from '../../../../core/i18n.js'
import {zh} from '../../../../core/stored-text.js'
import {BLOCKS,FACES,NORMAL,add,cross,dot,scale,rotate,slotYaw} from './model-state.js'
import {motion} from './view-math.js'

const palette={U:[.996,.994,.973],R:[.94,.155,.205],F:[.025,.72,.41],
  D:[1,.84,.055],L:[1,.416,.035],B:[.06,.357,.95]}
function basis(bottom,yaw,pitch){
  const up=scale(NORMAL[FACES.indexOf(bottom)],-1)
  const front=Math.abs(up[2])?[0,1,0]:[0,0,1]
  const right=cross(up,front)
  const eye=rotate(rotate(front,right,-pitch),up,yaw)
  const x=rotate(right,up,yaw)
  return [x,cross(eye,x),eye]
}
const transform=(v,rows)=>rows.map(r=>dot(v,r))
const transpose=rows=>rows[0].flatMap((_,i)=>rows.map(row=>row[i]))
const vertex=`#version 300 es
in vec3 aPos;
in vec3 aCenter;
in vec3 aNormal;
in vec2 aUV;
in float aSticker;
uniform mat3 view;
uniform mat3 turn;
uniform vec3 axis;
uniform vec3 turning;
uniform vec2 scale;
uniform vec4 stickers[54];
flat out vec4 paint;
out vec2 uv;
out vec3 norm;
out float depth;
void main() {
  int layer=int(round(dot(aCenter,axis)))+1;
  mat3 t = turning[layer]>.5 ? turn : mat3(1.);
  vec3 p=view*t*(aPos+aCenter);
  norm=view*t*aNormal;
  uv=aUV;
  depth=p.z;
  paint=aSticker<0. ? vec4(0.,0.,0.,-1.) : stickers[int(aSticker)];
  gl_Position=vec4(p.xy*scale, -p.z*.24, 1.-p.z*.038);
}`
const fragment=`#version 300 es
precision highp float;
flat in vec4 paint;
in vec2 uv;
in vec3 norm;
in float depth;
out vec4 pixel;
float rect(vec2 p,float halfSide,float radius) {
  vec2 g=abs(p)-(halfSide-radius);
  return length(max(g,vec2(0)))+min(max(g.x,g.y),0.)-radius;
}
void main(){
  vec3 n=normalize(norm);
  vec3 light=normalize(vec3(-.42,.83,.74));
  float diffuse=max(dot(n,light),0.);
  float shine=pow(max(dot(n,normalize(light+vec3(0.,0.,1.))),0.),32.);
  float rim=pow(1.-clamp(n.z,0.,1.),3.);
  vec3 plastic=vec3(.034,.047,.072)+.059*diffuse+.135*shine+.055*rim;
  float d=rect(uv,.445,.093);
  float aa=clamp(fwidth(d)*.66,.002,.05);
  float sticker=paint.a<-.5?0.:1.-smoothstep(-aa,aa,d);
  vec3 c=paint.a<.5?vec3(.515,.555,.61):paint.rgb;
  float shade=.815+.16*diffuse+.026*n.y+.015*depth;
  if(paint.a>1.5)shade=1.02+.025*diffuse;
  c=clamp(c*shade+shine*.05,0.,1.);
  c+=vec3(.06)*(1.-smoothstep(.0,.027,-d));
  if(paint.a>1.5) {
    float border=smoothstep(-.081-aa,-.081+aa,d);
    c=mix(c,vec3(.16,.12,.04),border);
    c=mix(c,vec3(1.,.815,.16),smoothstep(-.061-aa,-.061+aa,d));
    c=mix(c,vec3(1.,.994,.81),smoothstep(-.019-aa,-.019+aa,d));
  }
  pixel=vec4(mix(plastic,c,sticker),1.);
}`

function geometry(){
  const data=[]
  const grid=[-.495,-.458,-.405,.405,.458,.495]
  for(const {center,cells} of BLOCKS)for(const normal of NORMAL){
    const axis=normal[1]?[1,0,0]:[0,1,0]
    const other=cross(normal,axis)
    const id=cells.find(c=>c.n===normal)?.index??-1
    const vertices=grid.map(x=>grid.map(y=>{
      const pt=add(add(scale(normal,.495),axis,x),other,y)
      const core=pt.map(s=>Math.max(-.405,Math.min(.405,s)))
      const off=add(pt,core,-1),n=scale(off,1/Math.hypot(...off))
      return [...add(core,n,.09),...center,...n,x,y,id]
    }))
    for(let i=1;i<grid.length;i++)for(let j=1;j<grid.length;j++){
      const a=vertices[i-1],b=vertices[i]
      data.push(...a[j-1],...b[j-1],...b[j],...a[j-1],...b[j],...a[j])
    }
  }
  return new Float32Array(data)
}
function createGL(gl){
  const program=gl.createProgram()
  function attach(type,code){
    const shader=gl.createShader(type)
    gl.shaderSource(shader,code);gl.compileShader(shader)
    if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader))
    gl.attachShader(program,shader);gl.deleteShader(shader)
  }
  attach(gl.VERTEX_SHADER,vertex);attach(gl.FRAGMENT_SHADER,fragment)
  gl.linkProgram(program)
  if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program))
  gl.useProgram(program)
  const data=geometry(),buf=gl.createBuffer()
  gl.bindBuffer(gl.ARRAY_BUFFER,buf)
  gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW)
  let offset=0
  for(const [name,size] of [['aPos',3],['aCenter',3],['aNormal',3],['aUV',2],['aSticker',1]]){
    const loc=gl.getAttribLocation(program,name)
    gl.enableVertexAttribArray(loc)
    gl.vertexAttribPointer(loc,size,gl.FLOAT,false,48,offset)
    offset+=4*size
  }
  gl.enable(gl.DEPTH_TEST);gl.enable(gl.CULL_FACE)
  const u=name=>gl.getUniformLocation(program,name)
  const view=u('view'),turn=u('turn'),axis=u('axis'),turning=u('turning'),scaleLoc=u('scale'),stickers=u('stickers[0]')
  const colors=new Float32Array(54*4)
  return {
    draw({state,levels,camera,normal,angle,active,scaleX,scaleY}){
      gl.viewport(0,0,gl.drawingBufferWidth,gl.drawingBufferHeight)
      gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT)
      gl.uniformMatrix3fv(view,false,transpose(camera))
      gl.uniformMatrix3fv(turn,false,[[1,0,0],[0,1,0],[0,0,1]].flatMap(v=>rotate(v,normal,angle)))
      gl.uniform3fv(axis,normal)
      gl.uniform3f(turning,+active(-1),+active(0),+active(1))
      gl.uniform2f(scaleLoc,scaleX,scaleY)
      BLOCKS.forEach(({cells},i)=>cells.forEach(({index})=>{
        colors.set(palette[state[index]],index*4);colors[index*4+3]=levels?.[i]??1
      }))
      gl.uniform4fv(stickers,colors)
      gl.drawArrays(gl.TRIANGLES,0,data.length/12)
    },
    close(){gl.deleteBuffer(buf);gl.deleteProgram(program);gl.getExtension('WEBGL_lose_context')?.loseContext()}
  }
}

// 浏览器禁用 WebGL 时沿用相同的三维刚体旋转，对各小方块透视投影后按深度绘制。
function create2D(canvas){
  const ctx=canvas.getContext('2d')
  return {close(){},draw({state,levels,camera,normal,angle,active,scaleX,scaleY}){
    const w=canvas.width,h=canvas.height
    ctx.clearRect(0,0,w,h)
    const project=p=>[(1+p[0]*scaleX/(1-.038*p[2]))*w*.5,(1-p[1]*scaleY/(1-.038*p[2]))*h*.5]
    const parts=BLOCKS.map(({center,cells},i)=>{
      const spin=active(dot(center,normal))?angle:0
      const view=q=>transform(rotate(q,normal,spin),camera)
      return {center:view(center),cells,view,level:levels?.[i]??1}
    })
    for(const part of parts.sort((a,b)=>a.center[2]-b.center[2])){
      const {center,cells,view,level}=part
      for(const axis of NORMAL){
        const n=view(axis)
        if(n[2]<=.038*(dot(center,n)+.49))continue
        const origin=add(center,n,.493)
        const u=axis[1]?[1,0,0]:[0,1,0]
        const x=view(u),y=view(cross(axis,u))
        const point=(a,b)=>project(add(add(origin,x,a),y,b))
        function tile(size,rad,fill){
          ctx.beginPath()
          for(let j=0;j<4;j++){
            const s=j===0||j===3?-1:1,t=j<2?-1:1
            const before=point(s*(size-(j%2?rad:0)),t*(size-(j%2?0:rad)))
            const after=point(s*(size-(j%2?0:rad)),t*(size-(j%2?rad:0)))
            if(!j)ctx.moveTo(...before)
            else ctx.lineTo(...before)
            ctx.quadraticCurveTo(...point(s*size,t*size),...after)
          }
          ctx.closePath();ctx.fillStyle=fill;ctx.fill()
        }
        tile(.5,.04,'#151a25')
        const cell=cells.find(c=>c.n===axis)
        if(!cell)continue
        const tint=level===0?[.515,.555,.61]:palette[state[cell.index]]
        const light=level===2?1:.82+.15*Math.max(0,dot(n,[-.33,.7,.6]))
        const color='rgb('+tint.map(v=>Math.round(255*v*light)).join(',')+')'
        if(level===2){tile(.45,.09,'#ffdc48');tile(.403,.07,'#442b04')}
        tile(level===2?.39:.44,.08,color)
      }
    }
  }}
}
function surface(){
  let canvas=document.createElement('canvas')
  let context
  try{
    const gl=canvas.getContext('webgl2',{antialias:true,alpha:true,premultipliedAlpha:true})
    if(gl)context=createGL(gl)
  }catch(e){console.warn('三维着色器不可用',e)}
  if(!context){
    canvas=document.createElement('canvas')
    context=create2D(canvas)
    canvas.dataset.renderer='canvas'
  }else canvas.dataset.renderer='webgl2'
  return {canvas,context}
}
function drawState(context,{state,levels,move,amount,reverseHalf},camera,scaleX,scaleY){
  const turn=motion(move||'U')
  const angle=move?turn.angle*amount*(reverseHalf&&move.endsWith('2')?-1:1):0
  context.draw({state,levels,camera,normal:turn.axis,angle,active:turn.active,scaleX,scaleY})
}
// 导出与实时复盘共用网格、法向、材质和着色器。独立画布不依赖窗口尺寸、播放速度和是否在前台。
export function exportRenderer(size,readback=false){
  const {canvas,context}=surface()
  canvas.width=canvas.height=size
  const image=document.createElement('canvas')
  image.width=image.height=size
  const ctx=image.getContext('2d',{alpha:false,willReadFrequently:readback})
  const camera=basis('D',Math.PI/4,.49)
  const bg=ctx.createRadialGradient(.5*size,.36*size,0,.5*size,.36*size,.79*size)
  bg.addColorStop(0,'#ffffff');bg.addColorStop(.65,'#f4f7fc');bg.addColorStop(1,'#e7eef9')
  let lost=false
  canvas.onwebglcontextlost=()=>{lost=true}
  const gradient=ctx.createRadialGradient(0,0,0,0,0,1)
  gradient.addColorStop(0,'#17294a46');gradient.addColorStop(.52,'#263f6b1e');gradient.addColorStop(1,'#365c9300')
  return {
    image,ctx,
    draw(pose){
      if(lost)throw Error(zh('export.lost'))
      drawState(context,pose,camera,.314,.314)
      ctx.fillStyle=bg;ctx.fillRect(0,0,size,size)
      ctx.save();ctx.translate(size*.5,size*.895);ctx.scale(size*.355,size*.06)
      ctx.fillStyle=gradient;ctx.fillRect(-1,-1,2,2);ctx.restore()
      ctx.drawImage(canvas,0,-Math.round(size*.027))
      return image
    },
    close(){context.close();canvas.width=image.width=0}
  }
}
export function renderer(container){
  const {canvas,context}=surface()
  canvas.tabIndex=0
  canvas.setAttribute('aria-label',say('model.canvas'))
  container.append(canvas)
  let drag,last,yaw,pitch,zoom,bottom,slot
  function draw(){
    if(!last||!canvas.clientWidth||!canvas.clientHeight)return
    const density=Math.min(2.5,window.devicePixelRatio||1)
    const w=Math.round(canvas.clientWidth*density),h=Math.round(canvas.clientHeight*density)
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
    drawState(context,last,basis(bottom,yaw,pitch),Math.min(1,h/w)*.348*zoom,Math.min(1,w/h)*.348*zoom)
  }
  function reset(face='D',first){
    bottom=face;slot=first;yaw=slotYaw(face,slot);pitch=.49;zoom=1;draw()
  }
  reset()
  canvas.onpointerdown=e=>{
    if(drag||e.button!==0)return
    canvas.setPointerCapture(e.pointerId)
    drag={x:e.clientX,y:e.clientY,yaw,pitch,id:e.pointerId}
  }
  canvas.onpointermove=e=>{
    if(!drag||e.pointerId!==drag.id)return
    yaw=drag.yaw-(e.clientX-drag.x)*.012
    pitch=drag.pitch+(e.clientY-drag.y)*.012
    draw()
  }
  canvas.onlostpointercapture=()=>{drag=null}
  canvas.ondblclick=()=>reset(bottom,slot)
  canvas.onkeydown=e=>{
    if(!['w','a','s','d','r'].includes(e.key.toLowerCase()))return
    e.preventDefault()
    const key=e.key.toLowerCase()
    if(key==='r')return reset(bottom,slot)
    yaw+=key==='a'?.2:key==='d'?-.2:0
    pitch+=key==='s'?.2:key==='w'?-.2:0
    draw()
  }
  canvas.onwheel=e=>{
    e.preventDefault()
    zoom=Math.max(.64,Math.min(1.75,zoom*Math.exp(-e.deltaY*.001)))
    draw()
  }
  const observer=new ResizeObserver(draw)
  observer.observe(canvas)
  return {reset,render(next){last=next;draw()},close(){observer.disconnect();context.close();canvas.remove()}}
}
