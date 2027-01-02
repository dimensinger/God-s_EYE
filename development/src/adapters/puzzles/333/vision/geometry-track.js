// 格心网络预测每个点到魔方投影中心的偏移和色块大小。使用同帧的多数票消除离群点。
import {zh} from '../../../../core/stored-text.js'
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v))
function median(a){
  a.sort((x,y)=>x-y)
  return (a[(a.length-1)>>1]+a[a.length>>1])*.5
}
function centerVote(box,m,padding,target){
  const values=[]
  for(let i=0;i<m.length;i+=22){
    if(m[i]<=.36)continue
    const x=m[i+1]+60*m[i+9],y=m[i+2]+60*m[i+10],scale=27*Math.exp(m[i+11])
    if(Number.isFinite(x+y+scale))values.push([x,y,scale])
  }
  if(values.length<4)return null
  const u=median(values.map(p=>p[0])),v=median(values.map(p=>p[1]))
  const reliable=values.filter(([x,y,s])=>(x-u)**2+(y-v)**2<196&&s>10&&s<50)
  if(reliable.length<4)return null
  const [cx,cy,scale]=[0,1,2].map(i=>median(reliable.map(p=>p[i])))
  if(Math.max(Math.abs(cx-95.5),Math.abs(cy-95.5))>74)return null
  const side=box[2]*padding
  return [box[0]+(cx-95.5)*side/192,box[1]+(cy-95.5)*side/192,scale*side/target]
}

function smooth(rows,index,sigma,k){
  const r=Math.round(4*sigma)
  let sum=0,mass=0
  for(let j=-r;j<=r;j++){
    const w=Math.exp(-.5*(j/sigma)**2)
    sum+=rows[clamp(index+j,0,rows.length-1)][k]*w;mass+=w
  }
  return sum/mass
}

export function geometryPath(boxes,rows,hz,padding=1,target=24){
  const n=boxes.length,centers=[]
  if(n!==rows.length)throw Error(zh('vision.gridLength'))
  let count=0,last=-1
  for(let i=0;i<n;i++){
    const a=centerVote(boxes[i],rows[i].matrix,padding,target)
    if(!a)continue
    centers[i]=a
    if(last<0){
      for(let j=0;j<i;j++)centers[j]=a
    }else{
      for(let j=last+1;j<i;j++)
        centers[j]=a.map((v,c)=>v+(centers[last][c]-v)*(i-j)/(i-last))
    }
    last=i;count++
  }
  if(count<Math.max(6,n*.16))return null
  for(let j=last+1;j<n;j++)centers[j]=centers[last]
  const r=Math.max(1,Math.round(hz*.115))
  const filtered=centers.map((_,i)=>[0,1,2].map(k=>{
    const nearby=[]
    for(let d=-r;d<=r;d++)nearby.push(centers[clamp(i+d,0,n-1)][k])
    return median(nearby)
  }))
  const scale=median(filtered.map(v=>v[2]))
  const path=filtered.map(([cx,cy,s],i)=>{
    const [x,y]=centers[i],side=clamp(s,.57*scale,1.65*scale)
    return Math.hypot(x-cx,y-cy)>.2*s?[cx,cy,side]:[x,y,side]
  })
  const sigma=Math.max(.6,hz*.023)
  return path.map((_,i)=>[smooth(path,i,sigma,0),smooth(path,i,sigma,1),smooth(path,i,hz*.085,2)/padding])
}
