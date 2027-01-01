// Geometry is anonymous. Use the most front-facing plane of the fitted cube
// and keep screen order. Never infer the global "up" direction from one face.
import {FACELETS} from '../../src/adapters/puzzles/333/review/model-state.js'
import {inspect} from './lighting.mjs'

const median=a=>a.sort((x,y)=>x-y)[a.length>>1]
const clamp=(x,lo,hi)=>Math.min(hi,Math.max(lo,x))
const gap=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1])
const times=(n,f)=>Array.from({length:n},(_,i)=>f(i))

function plane(c,front){
  const transform=v=>[0,1,2].map(j=>c[j]*v[0]+c[j+3]*v[1]+c[j+6]*v[2])
  const primary=!front
  front??=times(6,i=>FACELETS[9*i+4]).sort((a,b)=>transform(b.n)[2]-transform(a.n)[2])[0]
  const center=transform(front.n).map(x=>1.495*x)
  const projectAxis=delta=>transform(FACELETS[front.index+delta].pos.map((x,j)=>x-front.pos[j]))
  let u=projectAxis(1),v=projectAxis(3)
  // Rotate the two basis vectors together. A reflection would change chirality.
  for(let k=0;primary&&k<4;k++){
    if(u[0]+v[1]>=Math.abs(v[0]-u[1]))break
    ;[u,v]=[v,u.map(x=>-x)]
  }
  const point=(x,y)=>{
    const a=center[0]+u[0]*x+v[0]*y,b=center[1]+u[1]*x+v[1]*y
    const scale=c[11]/(1-c[12]*(center[2]+u[2]*x+v[2]*y))
    return [c[9]+a*scale,c[10]+b*scale]
  }
  return {point,normal:transform(front.n),index:front.index}
}

function patch(rgba,point,x,y,rim,light,compact=false){
  // Near the middle, ignore the little disk often occupied by a printed logo.
  const channels=[[],[],[]]
  const limit=compact?2:3,step=compact?(rim?.1575:.102):(rim?.105:.068)
  for(let j=-limit;j<=limit;j++)for(let i=-limit;i<=limit;i++){
    if(rim&&Math.max(Math.abs(i),Math.abs(j))<limit)continue
    const [u,v]=point(x+i*step,y+j*step)
    const off=4*(clamp(Math.round(v),0,191)*192+clamp(Math.round(u),0,191))
    for(let k=0;k<3;k++)channels[k].push(rgba[off+k])
  }
  return light?inspect(channels):{rgb:channels.map(median)}
}

// All reliably visible planes contribute, including those seen between two
// countdowns. In scan mode the principal plane is already sampled in readGrid.
export function lightPoints(c,rgba,roi,points,light,history,t,skip){
  const planes=[],items=[]
  for(const pt of points){
    const f=Math.floor(pt.i/9)
    if(f===skip||pt.d>.18)continue
    const {normal:n,point}=planes[f]??=plane(c,FACELETS[9*f+4])
    if(n[2]<.38)continue
    const i=pt.i%9,x=i%3-1,y=Math.floor(i/3)-1
    const obs=patch(rgba,point,x,y,i===4,light,true)
    const risk=light.rate(obs,n,pt.x,pt.y,c,pt.d<.10?pt.w:0)
    if(history)items.push({...obs,risk,n,point:pt,w:pt.w,p:pt.p,
      x:roi.x+((pt.x+.5)/192-.5)*roi.w,y:roi.y+((pt.y+.5)/192-.5)*roi.h,
      size:c[11]*Math.min(roi.w,roi.h)/192})
  }
  history?.apply(items,t)
}

// A network may still see the sticker colours during a fast motion. Check
// local image contrast across the four internal seams in the same frame.
function contrast(rgba,point){
  const response=[]
  for(const vertical of [true,false])for(const border of [-.5,.5]){
    for(const cell of [-1,0,1])for(const fraction of [-.25,0,.25]){
      let previous,peak=0
      for(let j=-7;j<=7;j++){
        const a=border+j*.027,b=cell+fraction
        const [x,y]=vertical?point(a,b):point(b,a)
        const offset=4*(clamp(Math.round(y),0,191)*192+clamp(Math.round(x),0,191))
        if(previous!=null)for(let k=0;k<3;k++)peak=Math.max(peak,Math.abs(rgba[offset+k]-rgba[previous+k]))
        previous=offset
      }
      response.push(peak)
    }
  }
  return median(response)
}

// Channel 6 is background / occluder. Use the area inside each sticker, not
// just the pixel under the focus dot. On the centre, sample around the logo.
function surfaceVote(surface,point,x,y,rim){
  const p=[0,0,0,0,0,0]
  let count=0
  for(let j=-2;j<=2;j++)for(let i=-2;i<=2;i++){
    if(rim&&Math.max(Math.abs(i),Math.abs(j))<2)continue
    const stride=rim?.164:.128
    const [a,b]=point(x+i*stride,y+j*stride)
    const k=clamp(Math.floor((a+.5)/4),0,47)+48*clamp(Math.floor((b+.5)/4),0,47)
    for(let c=0;c<6;c++)p[c]+=surface[k+c*2304]
    count++
  }
  const mass=p.reduce((a,b)=>a+b,0)
  return {p:p.map(v=>v/(mass||1)),cover:mass/(255*count)}
}

export function readGrid(c,row,rgba,roi,image,light,projection=plane(c)){
  const {point,normal,index}=projection
  const raw=times(16,i=>point(i%4-1.5,Math.floor(i/4)-1.5))
  if(!raw.flat().every(Number.isFinite))return null
  const grid=raw.map(([x,y])=>[roi.x+((x+.5)/192-.5)*roi.w,roi.y+((y+.5)/192-.5)*roi.h])
  const lengths=[gap(raw[0],raw[3]),gap(raw[3],raw[15]),gap(raw[12],raw[15]),gap(raw[0],raw[12])]
  const pitch=lengths.reduce((a,b)=>a+b,0)/12
  if(pitch<8||pitch>65)return null
  // pitch is measured in the 192 px network input, not the whole ROI.
  const size=pitch*roi.w*image.width/192
  const m=row.matrix,used=new Set()
  let seen=0,mass=0,error=0
  const cells=times(9,i=>{
    const x=i%3-1,y=Math.floor(i/3)-1,pos=point(x,y)
    let found=-1,distance=Infinity,weight=0
    for(let k=0;k<m.length;k+=22){
      if(m[k]<.21||used.has(k))continue
      const d=Math.hypot(pos[0]-m[k+1],pos[1]-m[k+2])/pitch
      if(d>.30)continue
      const sim=(normal[0]*m[k+13]+normal[1]*m[k+14]+normal[2]*m[k+15])/Math.max(.25,Math.hypot(...m.subarray(k+13,k+16)))
      const confidence=m[k]*(1-d)
      if(sim<.68||confidence<weight)continue
      found=k;distance=d;weight=confidence
    }
    if(found>=0){
      used.add(found);seen++;mass+=weight;error+=distance
    }
    const vote=surfaceVote(row.surface,point,x,y,i===4)
    const blend=(i===4?.68:.30)*vote.cover
    const p=found<0?vote.p:vote.p.map((v,k)=>(1-blend)*m[found+3+k]+blend*v)
    const sample=patch(rgba,point,x,y,i===4,light)
    const cell={rgb:sample.rgb,p,w:weight,cover:vote.cover}
    if(light){
      cell.glare=sample.glare
      cell.risk=light.rate(sample,normal,pos[0],pos[1],c,weight*vote.cover)
    }
    return cell
  })
  const edge=contrast(rgba,point)
  const clipped=grid.some(p=>p.some(x=>x<.003||x>.997))||raw.some(p=>p.some(x=>x<-2||x>193))
  let reason=''
  if(clipped)reason='请把这一面完整放进画面'
  else if(normal[2]<.79||Math.min(...lengths)<pitch*2.12)reason='请把其中一面朝向镜头'
  else if(size<18||pitch<17)reason='魔方再靠近镜头一点'
  else if(seen<7||mass<4.45||error/seen>.17||cells.some((q,i)=>
    q.cover<(i===4?.34:q.w>.4?.55:.72)))reason='请露出九格，别用手指挡住贴纸'
  else if(edge<14)reason='请稳住魔方，让镜头对焦'
  const quality=mass+.012*Math.min(115,edge)+normal[2]*2-error
  return {grid,cells,seen,quality,edge,reason,normal,plane:index==null?null:Math.floor(index/9)}
}

// Save a rectified photograph from the exact bitmap used for inference. Grid
// cells stay in screen order. Only this small crop leaves the camera worker.
export function photograph(image,grid){
  const n=288,src=384
  const xs=grid.map(p=>p[0]*image.width),ys=grid.map(p=>p[1]*image.height)
  const x0=Math.min(...xs),y0=Math.min(...ys)
  const w=Math.max(...xs)-x0,h=Math.max(...ys)-y0
  const ctx=new OffscreenCanvas(src,src).getContext('2d',{alpha:false,willReadFrequently:true})
  ctx.drawImage(image,x0,y0,w,h,0,0,src,src)
  const data=ctx.getImageData(0,0,src,src).data
  const result=new ImageData(n,n),out=result.data
  const px=xs.map(x=>(x-x0)*src/w-.5),py=ys.map(y=>(y-y0)*src/h-.5)
  const stride=n/3
  for(let y=0;y<n;y++){
    const ay=Math.floor(y/stride),v=(y+.5)/stride-ay
    for(let x=0;x<n;x++){
      const ax=Math.floor(x/stride),u=(x+.5)/stride-ax
      const k=ay*4+ax
      const a=(1-u)*(1-v),b=u*(1-v),c=(1-u)*v,d=u*v
      const xx=clamp(px[k]*a+px[k+1]*b+px[k+4]*c+px[k+5]*d,0,src-1.001)
      const yy=clamp(py[k]*a+py[k+1]*b+py[k+4]*c+py[k+5]*d,0,src-1.001)
      const i=Math.floor(xx),j=Math.floor(yy),dx=xx-i,dy=yy-j,l=(j*src+i)*4
      const dest=(y*n+x)*4
      for(let m=0;m<3;m++){
        out[dest+m]=((1-dx)*data[l+m]+dx*data[l+4+m])*(1-dy)+
          ((1-dx)*data[l+src*4+m]+dx*data[l+src*4+4+m])*dy
      }
      out[dest+3]=255
    }
  }
  return result
}
