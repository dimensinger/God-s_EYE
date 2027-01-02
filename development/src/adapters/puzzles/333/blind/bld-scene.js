import {say} from '../../../../core/i18n.js'
import {BLOCKS,NORMAL,add,cross,dot,scale,rotate} from '../review/model-state.js'
import {basis,palette,identity,labelAt,faceOf,cellPiece} from './bld-cube.js'
import {motion} from '../review/view-math.js'

const rad=Math.PI/180
const outline=(ctx,pts,r)=>{
  const lerp=(p,q,k)=>[p[0]+(q[0]-p[0])*k,p[1]+(q[1]-p[1])*k]
  ctx.beginPath()
  for(let i=0;i<4;i++){
    const p=pts[i],a=lerp(p,pts[(i+3)%4],r),b=lerp(p,pts[(i+1)%4],r)
    if(i===0)ctx.moveTo(...a)
    else ctx.lineTo(...a)
    ctx.quadraticCurveTo(...p,...b)
  }
  ctx.closePath()
}
const inside=([x,y],points)=>{
  let on=false
  for(let i=0,j=3;i<4;j=i++){
    const [a,b]=points[i],[u,v]=points[j]
    if((b>y)!==(v>y)&&x<(u-a)*(y-b)/(v-b)+a)on=!on
  }
  return on
}
const projectFace=(p,u,v,size)=>[[-1,-1],[1,-1],[1,1],[-1,1]].map(([x,y])=>add(add(p,u,x*size),v,y*size))
const copy=([x,y,z])=>[x,y,z]
const baseBlocks=BLOCKS.map(({center,cells})=>({center,faces:NORMAL.map(n=>{
  const up=n[1]?[1,0,0]:[0,1,0]
  return {n,u:up,v:cross(up,n),i:cells.find(cell=>cell.n===n)?.index??-1}
})}))
// 以小块为单位做三维刚体旋转。转到半途时，活动层的内侧同样有黑色塑料面。
export function drawCube(ctx,width,height,cfg,{state=identity,move,amount=0,yaw=34,pitch=29,zoom=1,
  selected=-1,highlight=[],reverseHalf=false,letters=true,guide=true,light=1,showShadow=true,modelScale=1,perspective=.042,angleOffset=0}={}){
  const up=[0,1,0],front=[0,0,1],right=[1,0,0]
  const eye=rotate(rotate(front,right,-pitch*rad),up,yaw*rad)
  const horizontal=rotate(right,up,yaw*rad)
  const vertical=cross(eye,horizontal)
  const view=v=>[dot(v,horizontal),dot(v,vertical),dot(v,eye)]
  const size=Math.min(width,height)*.178*zoom*modelScale
  const x0=width/2,y0=height*(showShadow?.475:.5)
  const expand=p=>size/(1-perspective*p[2])
  const project=p=>[x0+p[0]*expand(p),y0-p[1]*expand(p)]
  const axes=basis(cfg).colors
  const spin=move&&amount>0?motion(move):null
  if(spin&&reverseHalf&&move.endsWith('2'))spin.angle=-spin.angle
  const polygons=[],buttons=[]
  ctx.save()
  if(showShadow){
    ctx.save()
    ctx.translate(x0,height*.894)
    ctx.scale(size*2.15,size*.29)
    const g=ctx.createRadialGradient(0,0,0,0,0,1)
    g.addColorStop(0,'#26395746');g.addColorStop(1,'#264b8600')
    ctx.fillStyle=g;ctx.fillRect(-1,-1,2,2);ctx.restore()
  }
  for(const part of baseBlocks){
    const active=spin&&spin.active(dot(part.center,spin.axis))
    const change=p=>view(active?rotate(p,spin.axis,spin.angle*amount):p)
    const center=change(part.center)
    for(const {n,u,v,i} of part.faces){
      if(i<0&&!spin)continue
      const normal=change(n),p=add(center,normal,.499)
      if(normal[2]<=perspective*dot(p,normal)+.001)continue
      const axis=change(u),other=change(v)
      const depth=center[2]+normal[2]*.18
      const poly=s=>projectFace(p,axis,other,s).map(project)
      polygons.push({p,normal,poly,i,depth})
    }
  }
  polygons.sort((a,b)=>a.depth-b.depth)
  for(const {p,poly,normal,i} of polygons){
    const center=project(p),unit=expand(p)
    const coords=poly(.501)
    outline(ctx,coords,.085)
    ctx.fillStyle='#15233a';ctx.fill()
    ctx.lineWidth=1;ctx.strokeStyle='#132138';ctx.stroke()
    if(i<0)continue
    const id=state[i],f=axes[Math.floor(id/9)]
    const face=faceOf(id),k=cellPiece[id],middle=id%9===4
    const isEdge=guide&&k===cellPiece[cfg.edgeBuffer]
    const isCorner=guide&&k===cellPiece[cfg.cornerBuffer]
    const picked=selected===id
    const active=highlight.includes(k)
    const boundary=poly(.454)
    buttons.push({i,id,quad:boundary})
    outline(ctx,boundary,.148)
    ctx.fillStyle=palette[f];ctx.fill()
    const t=Math.max(.46,Math.min(1,light*(.91+.072*normal[1]-.055*normal[0]+.02*normal[2])))
    ctx.fillStyle='rgba(3,17,32,'+(1-t)+')';ctx.fill()
    const grad=ctx.createLinearGradient(center[0]-.2*unit,center[1]-.4*unit,center[0]+.1*unit,center[1]+.4*unit)
    grad.addColorStop(0,'#ffffff26');grad.addColorStop(1,'#ffffff00')
    ctx.fillStyle=grad;ctx.fill()
    ctx.lineWidth=Math.max(.6,unit*.012);ctx.strokeStyle='#ffffff4d';ctx.stroke()
    if((isEdge||isCorner||active||picked)&&normal[2]>.07){
      outline(ctx,poly(.384),.18)
      ctx.strokeStyle='#102340';ctx.lineWidth=unit*.077;ctx.stroke()
      ctx.lineWidth=unit*.039;ctx.strokeStyle=active?'#adfff0':picked?'#a2d4ff':'#ffffff';ctx.stroke()
      if(isEdge||isCorner){
        const [x,y]=poly(.32)[1]
        ctx.fillStyle='#11233f';ctx.beginPath()
        if(isEdge)ctx.arc(x,y,.066*unit,0,Math.PI*2)
        else {for(const s of [0,1,2,3])ctx.lineTo(x+Math.sin(s*Math.PI/2)*unit*.09,y+Math.cos(s*Math.PI/2)*unit*.09);ctx.closePath()}
        ctx.fill()
      }
    }
    if(!letters||normal[2]<.16)continue
    const text=labelAt(cfg,id)
    const ink=['B','R'].includes(f)?'#ffffff':'#0c2342'
    const minX=Math.min(...boundary.map(x=>x[0])),maxX=Math.max(...boundary.map(x=>x[0]))
    const minY=Math.min(...boundary.map(x=>x[1])),maxY=Math.max(...boundary.map(x=>x[1]))
    const px=Math.min(unit*(middle?.245:.343),Math.min(maxX-minX,maxY-minY)*.54,unit*(.15+.35*normal[2]))
    ctx.save()
    ctx.translate(...center)
    if(middle){
      ctx.strokeStyle=ink;ctx.lineWidth=unit*.013
      ctx.globalAlpha=.78;ctx.beginPath();ctx.arc(0,0,px*.84,0,Math.PI*2);ctx.stroke()
    }
    ctx.textAlign='center';ctx.textBaseline='middle'
    ctx.fillStyle=ink
    ctx.font=(middle?'700 ':'800 ')+px+'px "Avenir Next", "Arial", "PingFang SC", sans-serif'
    ctx.fillText(text,0,px*.06,Math.min(unit*.61,(maxX-minX)*.79))
    ctx.restore()
  }
  ctx.restore()
  return buttons
}
const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v))
export function scene(parent,cfg,onPick){
  const canvas=document.createElement('canvas')
  canvas.className='bld-cube'
  canvas.tabIndex=0
  canvas.setAttribute('role','img')
  canvas.setAttribute('aria-label',say('blind.canvas'))
  parent.append(canvas)
  const ctx=canvas.getContext('2d')
  let yaw=34,pitch=29,zoom=1,config=cfg,params={},hits=[],drag=null,closed=false
  function draw(){
    const {clientWidth:w,clientHeight:h}=canvas
    if(closed||!w||!h)return
    const ratio=Math.min(3,window.devicePixelRatio||1)
    const W=Math.round(w*ratio),H=Math.round(h*ratio)
    if(canvas.width!==W||canvas.height!==H){canvas.width=W;canvas.height=H}
    ctx.setTransform(ratio,0,0,ratio,0,0)
    ctx.clearRect(0,0,w,h)
    hits=drawCube(ctx,w,h,config,{yaw,pitch,zoom,...params})
  }
  const observer=new ResizeObserver(draw)
  observer.observe(canvas)
  function reset(){yaw=34;pitch=29;zoom=1;draw()}
  const face=f=>{
    yaw=({U:0,F:0,D:0,R:90,L:-90,B:180})[f]
    pitch=f==='U'?90:f==='D'?-90:0
    zoom=1.42
    draw()
  }
  canvas.onpointerdown=e=>{
    if(!e.isPrimary||e.button!==0)return
    drag={x:e.clientX,y:e.clientY,yaw,pitch,id:e.pointerId,moved:false}
    canvas.setPointerCapture(e.pointerId)
  }
  canvas.onpointermove=e=>{
    if(!drag||e.pointerId!==drag.id)return
    const x=e.clientX-drag.x,y=e.clientY-drag.y
    if(!drag.moved&&Math.hypot(x,y)<4)return
    drag.moved=true
    if(zoom>1.17)zoom=1.04
    yaw=drag.yaw-x*.48;pitch=clamp(drag.pitch+y*.48,-90,90)
    draw()
  }
  canvas.onpointerup=e=>{
    if(!drag||e.pointerId!==drag.id)return
    const pick=!drag.moved
    drag=null
    if(pick&&onPick){
      const box=canvas.getBoundingClientRect()
      const hit=hits.findLast(p=>inside([e.clientX-box.left,e.clientY-box.top],p.quad))
      if(hit)onPick(hit.id)
    }
  }
  canvas.onpointercancel=()=>{drag=null}
  canvas.ondblclick=reset
  canvas.onkeydown=e=>{
    if(['ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Home'].includes(e.key)){
      e.preventDefault();e.stopPropagation()
      if(e.key==='Home')return reset()
      yaw+=e.key==='ArrowLeft'?-15:e.key==='ArrowRight'?15:0
      pitch=clamp(pitch+(e.key==='ArrowUp'?15:e.key==='ArrowDown'?-15:0),-90,90)
      zoom=1;draw()
    }
  }
  canvas.addEventListener('wheel',e=>{
    if(Math.abs(e.deltaY)<.05)return
    e.preventDefault();zoom=clamp(zoom*Math.exp(-e.deltaY*.001),.76,1.6);draw()
  },{passive:false})
  draw()
  return {reset,face,set(next,extra={}){config=next??cfg;params=extra;draw()},render(next){params=next;draw()},
    close(){closed=true;observer.disconnect();canvas.remove()}}
}
