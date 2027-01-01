// 与 real/geometry.h 相同的针孔投影。相机局部轴可在帧间任意重排，面号没有物理含义。
import {NORMAL,dot} from '../review/model-state.js'
const median=a=>a.sort((x,y)=>x-y)[a.length>>1]
function interior(rgba,project){
  const pixels=[]
  for(let i=-2;i<=2;i++)for(let j=-2;j<=2;j++){
    const [x,y]=project(i*.116,j*.116)
    const u=Math.round(x),v=Math.round(y)
    if(u<0||v<0||u>=192||v>=192)continue
    const at=4*(v*192+u),r=rgba[at],g=rgba[at+1],b=rgba[at+2]
    if(Math.max(r,g,b)<36||Math.min(r,g,b)>248)continue
    pixels.push([r,g,b])
  }
  if(pixels.length<16)return
  const rgb=[0,1,2].map(i=>median(pixels.map(p=>p[i])))
  // 格内大面积混色、手遮或强反光不作为参考。
  const spread=pixels.filter(p=>Math.hypot(p[0]-rgb[0],p[1]-rgb[1],p[2]-rgb[2])<52)
  if(spread.length<pixels.length*.68)return
  return rgb
}

export function turnSample(row,cam,rgba){
  if(!cam||!(cam[11]>9&&cam[11]<64))return null
  const m=row.matrix,axes=[cam.slice(0,3),cam.slice(3,6),cam.slice(6,9)]
  const rotation=[cam[0],cam[3],cam[6],-cam[1],-cam[4],-cam[7],cam[2],cam[5],cam[8]]
  const used=new Set(),patches=[]
  for(let f=0;f<6;f++){
    const a=NORMAL[f].findIndex(x=>x!==0),n=axes[a].map(v=>v*NORMAL[f][a])
    if(n[2]-1.495*cam[12]<.16)continue
    const u=axes[(a+1)%3],v=axes[(a+2)%3]
    for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++){
      const project=(di,dj)=>{
        const point=k=>n[k]*1.495+u[k]*(i+di)+v[k]*(j+dj)
        const scale=cam[11]/(1-cam[12]*point(2))
        return [cam[9]+scale*point(0),cam[10]+scale*point(1)]
      }
      const [x,y]=project(0,0)
      let offset=-1,loss=.27
      for(let k=0;k<m.length;k+=22){
        if(m[k]<.51||used.has(k)||(m[k+21]>.5)!==(i===0&&j===0))continue
        const dist=Math.hypot(x-m[k+1],y-m[k+2])/cam[11]
        if(dist>=loss)continue
        const normal=m.subarray(k+13,k+16)
        if(dot(n,normal)<.8*Math.max(.2,Math.hypot(...normal)))continue
        offset=k;loss=dist
      }
      if(offset<0)continue
      used.add(offset)
      // 验收不重新读取图像，只记录几何对应和原始格心序号。
      const color=rgba?interior(rgba,project):[0,0,0]
      if(color)patches.push([f,offset/22,...color,n[2]])
    }
  }
  return patches.length>=5?{rotation,patches}:null
}
