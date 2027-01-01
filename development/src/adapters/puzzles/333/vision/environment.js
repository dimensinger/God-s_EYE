// 复原态环境标定。只收集当前相机识别到的色样，不接收打乱、预期动作或终态。
// URFDLB = 白红绿黄橙蓝。v1 读取格心 RGB，v2 采样阶段使用几何跟踪标出的贴纸内部色样。
const required=5, names='白红绿黄橙蓝'
const groups=()=>Array.from({length:6},()=>[])
const unit=rgb=>{const v=Math.max(1,...rgb);return rgb.map(x=>x/v)}
const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])
const median=points=>[0,1,2].map(k=>{
  const values=points.map(p=>p[k]).sort((a,b)=>a-b),mid=values.length>>1
  return (values[mid]+values[(values.length-1)>>1])/2
})
function inliers(points,limit){
  if(!points.length)return []
  const center=unit(median(points))
  return points.filter(p=>distance(unit(p),center)<=limit)
}
// 只排除明显错误的模板，例如把蓝色背景当成了黄色。允许偏色和曝光变化。
function plausible(c,rgb){
  if(!Array.isArray(rgb)||rgb.length!==3||!rgb.every(v=>Number.isFinite(v)&&v>=0&&v<=255))return false
  const [r,g,b]=rgb, v=Math.max(r,g,b)
  if(v<65)return false
  switch(c){
    case 0:return Math.min(r,g,b)>.56*v
    case 1:return r>1.45*g&&r>1.12*b
    case 2:return g>1.06*r&&g>b
    case 3:return Math.min(r,g)>.57*v&&b<.85*Math.min(r,g)
    case 4:return r>1.06*g&&g>.13*r&&g>b
    case 5:return b>1.12*r&&b>g
    default:return false
  }
}

// project_grid 只给出了投票，不含 RGB 或检测下标。复现 engine.cpp 的红橙修正，
// 用归一化后的六色分布把票与格心关联。相同分布只按票数取样，另做面内一致性检查。
function tileVotes(m,t){
  const points=[]
  for(let i=0,j=0;i<m.length;i+=22,j+=3){
    if(!(m[i]>.55&&m[i+1]>=2&&m[i+2]>=2&&m[i+1]<190&&m[i+2]<190))continue
    const rgb=[t[j],t[j+1],t[j+2]], [r,g,b]=rgb
    const p=Array.from(m.slice(i+3,i+9))
    if(p[1]+p[4]>.75&&r>75){
      const hue=(g-b)/r
      if(hue>.18&&g>.23*r){p[4]+=.92*p[1];p[1]*=.08}
      else if(hue<-.05&&g<.18*r){p[1]+=.92*p[4];p[4]*=.08}
    }
    points.push({p,rgb,used:false})
  }
  return points
}
function match(points,vote){
  let best,bestLoss=.0001
  for(const point of points){
    if(point.used)continue
    let loss=0
    for(let c=0;c<6;c++)loss+=Math.abs(point.p[c]-vote[c])
    if(loss<bestLoss){best=point;bestLoss=loss}
  }
  if(best)best.used=true
  return best?.rgb
}

export function sampleEnvironment(row,grid){
  if(!grid||grid.length!==324||!row?.matrix||!row.tiles||row.matrix.length<132)return []
  const points=tileVotes(row.matrix,row.tiles),frame=[]
  for(let f=0;f<6;f++){
    const byColor=groups()
    let seen=0,center=-1
    for(let k=0;k<9;k++){
      const base=(f*9+k)*6
      let mass=0,top=0
      for(let c=0;c<6;c++){
        mass+=grid[base+c]
        if(grid[base+c]>grid[base+top])top=c
      }
      if(mass<.18||grid[base+top]<.7*mass)continue
      seen++
      if(k===4)center=top
      const vote=Array.from(grid.slice(base,base+6),v=>v/mass)
      const rgb=match(points,vote)
      if(rgb&&plausible(top,rgb))byColor[top].push(rgb)
    }
    if(seen<5)continue
    const c=byColor.reduce((best,x,i)=>x.length>byColor[best].length?i:best,0)
    if(byColor[c].length<Math.max(5,seen-1)||(center!==-1&&center!==c))continue
    const clean=inliers(byColor[c],.20)
    if(clean.length<4||clean.length<.7*byColor[c].length)continue
    // 复原态同一视角下不能同时出现相同色面或相对面。
    if(frame.some(([other])=>c%3===other%3))return []
    frame.push([c,...median(clean)])
  }
  return frame
}

export function validProfile(profile){
  if(profile?.version===2)return validDistribution(profile)
  if(profile?.version!==1||!Array.isArray(profile.colors)||profile.colors.length!==6)return false
  const colors=profile.colors
  for(let c=0;c<6;c++)if(!plausible(c,colors[c]))return false
  const normalized=colors.map(unit)
  for(let c=0;c<6;c++)for(let k=0;k<c;k++)
    if(distance(normalized[c],normalized[k])<.14)return false
  const warmth=([,g,b])=>g-b
  const yellow=([r,g,b])=>Math.min(r,g)-b
  return warmth(normalized[4])-warmth(normalized[1])>.07&&
    yellow(normalized[3])-yellow(normalized[0])>.1
}

// 每帧每色只记一次，展示时间较长或面积较大的一面不能替代另一面。
export function buildProfile(samples){
  const groupsByColor=groups()
  for(const frame of samples){
    const used=new Set()
    for(const [c,...rgb] of frame){
      if(!used.has(c)&&plausible(c,rgb)){groupsByColor[c].push(rgb);used.add(c)}
    }
  }
  const clean=groupsByColor.map(g=>inliers(g,.22))
  const counts=clean.map(g=>g.length)
  const result={counts,required,profile:null,reason:''}
  const missing=[...names].filter((_,i)=>counts[i]<required).join('、')
  if(missing)return {...result,reason:'请将'+missing+'面依次朝向镜头，稍作停留'}
  const profile={version:1,colors:clean.map(median)}
  if(!validProfile(profile))return {...result,reason:'色样太接近或顺序异常，请减少反光并重新采集六面'}
  return {...result,profile,reason:'已采集六面色样，请跟随演示完成校验'}
}

// 仅在实测色样有明显优势、模型也保留该候选时重新分配两色间的概率。
// 不动高置信结论、未知区域、几何字段、彩色像素和稠密表面，也不覆盖后续片内高光修正。
export function applyEnvironment(row,profile){
  if(!validProfile(profile))return row
  if(profile.version===2)return fuseDistribution(row,profile)
  const colors=profile.colors.map(unit),{matrix:m,tiles:t}=row
  let corrected
  for(let i=0,j=0;i<m.length;i+=22,j+=3){
    if(m[i]<.4)continue
    const base=i+3
    let top=0
    for(let c=1;c<6;c++)if(m[base+c]>m[base+top])top=c
    const prob=m[base+top]
    if(prob>=.90)continue
    const rgb=[t[j],t[j+1],t[j+2]]
    if(Math.max(...rgb)<65||Math.min(...rgb)>235)continue
    const p=unit(rgb)
    let first=-1,best=Infinity,second=Infinity
    for(let c=0;c<6;c++){
      const d=distance(p,colors[c])
      if(d<best){second=best;best=d;first=c}
      else if(d<second)second=d
    }
    if(first<0||first===top||best>.22||second-best<.07||!plausible(first,rgb))continue
    if(m[base+first]<.06||m[base+first]+prob<.65)continue
    const trust=Math.min(1,(second-best-.07)/.18)*Math.min(1,(.22-best)/.15)
    const shift=prob*.54*trust*Math.min(1,(.90-prob)/.25)
    if(shift<=0)continue
    corrected??=m.slice()
    corrected[base+top]-=shift
    corrected[base+first]+=shift
  }
  return corrected?{...row,matrix:corrected}:row
}

// v2：颜色身份由初始握姿和整方跟踪提供。只检查物理上明显冲突的样本，绝不依照模型判色重分组。
const mid=values=>{
  values.sort((a,b)=>a-b)
  const i=values.length>>1
  return (values[i]+values[(values.length-1)>>1])/2
}
const bin=v=>v<.5?0:v<.8?1:2
const clip=x=>Math.min(1,Math.max(0,x))
function vector(a,n,max){
  if(!Array.isArray(a)||a.length!==n)return false
  for(const v of a)if(!Number.isFinite(v)||v<0||v>max)return false
  return true
}
function separated(colors){
  if(!Array.isArray(colors)||colors.length!==6)return false
  for(const rgb of colors)if(!vector(rgb,3,255)||Math.max(...rgb)<55)return false
  const u=colors.map(unit),[white,red,green,yellow,orange,blue]=u
  for(let c=0;c<6;c++)for(let k=0;k<c;k++)if(distance(u[c],u[k])<.095)return false
  // 白平衡偏移时优先使用相对通道差。对整组错位只要求重新开始，不自行交换颜色。
  return Math.min(...white)>.40&&green[1]>Math.max(green[0],green[2])&&
    blue[2]>Math.max(blue[0],blue[1])&&red[0]>Math.max(red[1],red[2])&&
    orange[0]>=orange[1]&&orange[1]>orange[2]&&
    Math.min(yellow[0],yellow[1])>yellow[2]&&yellow[1]-yellow[0]>orange[1]-orange[0]+.035&&
    orange[1]-orange[2]>red[1]-red[2]+.045&&
    Math.min(yellow[0],yellow[1])-yellow[2]>Math.min(white[0],white[1])-white[2]+.055
}
function validDistribution({colors,components}){
  if(!separated(colors)||!Array.isArray(components)||components.length!==6)return false
  for(let c=0;c<6;c++){
    const list=components[c]
    if(!Array.isArray(list)||list.length<1||list.length>6)return false
    for(const part of list){
      if(!part||!Number.isSafeInteger(part.n)||part.n<2||!Number.isFinite(part.view)||
        part.view<0||part.view>1||!vector(part.mean,4,1)||!vector(part.sigma,4,.4)||
        part.sigma.some(v=>v<.04)||distance(part.mean,unit(colors[c]))>.37)return false
    }
  }
  return true
}

// 一帧内多张贴纸合成一次观测。色度用于剔除背景、手和局部高光，亮度独立保留。
function summarize(samples){
  if(samples.length<2)return
  const anchor=unit(median(samples))
  const clean=samples.filter(rgb=>distance(unit(rgb),anchor)<=.23)
  if(clean.length<2||clean.length<.55*samples.length)return
  const rgb=median(clean)
  return {rgb,view:mid(clean.map(a=>a[3])),x:[...unit(rgb),Math.max(...rgb)/255]}
}
function component(group){
  const mean=[0,1,2,3].map(k=>mid(group.map(p=>p.x[k])))
  const sigma=mean.map((mu,k)=>{
    const mad=mid(group.map(p=>Math.abs(p.x[k]-mu)))
    // 样本少或色调统一时仍保留噪声底，亮度比色度更容易受阴影影响。
    return Math.min(k===3?.32:.15,Math.hypot(1.4826*mad,k===3?.14:.065))
  })
  return {n:group.length,view:mid(group.map(p=>p.view)),mean,sigma}
}
function clusters(samples){
  // 按斜视、中间、正视分组。若同一视角下有两簇明显分开的亮度，分别建模。
  const buckets=[[],[],[]]
  for(const p of samples)buckets[bin(p.view)].push(p)
  const stable=buckets.filter(g=>g.length>=2)
  const result=[]
  for(const g of stable){
    g.sort((a,b)=>a.x[3]-b.x[3])
    let gap=.12,split=0
    for(let i=2;i<=g.length-2;i++){
      const d=g[i].x[3]-g[i-1].x[3]
      if(d>gap){gap=d;split=i}
    }
    if(split)result.push(component(g.slice(0,split)),component(g.slice(split)))
    else result.push(component(g))
  }
  return {list:result,views:stable.length}
}
export function buildDistribution(frames){
  const data=groups()
  for(const frame of frames){
    const grouped=groups()
    for(const sample of frame){
      if(!Array.isArray(sample)||sample.length!==5)continue
      const [c,r,g,b,v]=sample
      if(!Number.isInteger(c)||c<0||c>=6||!vector([r,g,b],3,255)||!Number.isFinite(v)||v<0||v>1||
        Math.max(r,g,b)<55||Math.min(r,g,b)>247)continue
      grouped[c].push([r,g,b,v])
    }
    grouped.forEach((values,c)=>{
      const p=summarize(values)
      if(p)data[c].push(p)
    })
  }
  const clean=data.map(g=>{
    if(!g.length)return []
    const anchor=unit(median(g.map(p=>p.rgb)))
    return g.filter(p=>distance(p.x,anchor)<=.29)
  })
  const groupsByColor=clean.map(clusters)
  const counts=clean.map(g=>g.length),views=groupsByColor.map(g=>g.views)
  const state={counts,views,required,profile:null,reason:''}
  const missing=[...names].filter((_,i)=>counts[i]<required).join('、')
  if(missing)return {...state,reason:'还需采集'+missing+'面，请按示范慢慢翻转'}
  const profile={version:2,colors:clean.map(g=>median(g.map(p=>p.rgb))),components:groupsByColor.map(g=>g.list)}
  if(!validDistribution(profile))return {...state,reason:'六面色样过于接近或与初始握姿冲突，请检查白顶绿前并避开强反光后重采'}
  return {...state,profile,reason:'已采集六面色样，请跟随演示完成校验'}
}

// 对每个颜色计算按入射角软加权的混合高斯似然。归一化各色权重，停留时间不充当颜色先验。
function fuseDistribution(row,profile){
  const m=row?.matrix,t=row?.tiles
  if(!m?.length||m.length%22||t?.length!==m.length/22*3)return row
  const x=new Float64Array(4),scores=new Float64Array(6)
  let corrected
  for(let i=0,j=0;i<m.length;i+=22,j+=3){
    const det=m[i],base=i+3
    if(!(det>=.45)||m[i+1]<2||m[i+2]<2||m[i+1]>=190||m[i+2]>=190)continue
    const r=t[j],g=t[j+1],b=t[j+2],v=Math.max(r,g,b)
    if(v<60||Math.min(r,g,b)>239)continue
    x[0]=r/v;x[1]=g/v;x[2]=b/v;x[3]=v/255
    const norm=Math.hypot(m[i+13],m[i+14],m[i+15])
    const view=norm>.4?Math.abs(m[i+15])/norm:null
    let best=-1,total=0,mass=0,original=0,nearest=Infinity,observed=false
    for(let c=0;c<6;c++){
      mass+=m[base+c]
      if(m[base+c]>m[base+original])original=c
      let sum=0,weight=0,dist=Infinity,supported=false
      for(const part of profile.components[c]){
        const {view:a,mean,sigma:s,n}=part
        const w=Math.sqrt(n)*(view===null?1:.045+Math.exp(-.5*((view-a)/.21)**2))
        let d=0
        for(let k=0;k<4;k++)d+=((x[k]-mean[k])/s[k])**2
        dist=Math.min(dist,d)
        if(view!==null&&Math.abs(view-a)<.38&&d<4)supported=true
        sum+=w*Math.exp(-d*.5)/(s[0]*s[1]*s[2]*s[3])
        weight+=w
      }
      scores[c]=sum/weight
      total+=scores[c]
      if(best<0||scores[c]>scores[best]){best=c;nearest=dist;observed=supported}
    }
    // 观测必须落在实测分布内。暗部、过曝、极斜面、两色相近时仍保留网络结果。
    if(best===original||!(total>0&&mass>.98&&mass<1.02)||nearest>=9)continue
    const prob=scores[best]/total
    const strength=clip((prob-.74)/.24)*clip((9-nearest)/6)*clip((det-.45)/.3)*
      (view===null?.7:clip((view-.09)/.26))
    if(strength<=0)continue
    const high=m[base+original]>=.90
    if(high&&(!observed||strength<.86||prob<.985))continue
    const alpha=(high?.67:.79)*strength
    corrected??=m.slice()
    for(let c=0;c<6;c++)corrected[base+c]=m[base+c]*(1-alpha)+mass*alpha*scores[c]/total
  }
  return corrected?{...row,matrix:corrected}:row
}
