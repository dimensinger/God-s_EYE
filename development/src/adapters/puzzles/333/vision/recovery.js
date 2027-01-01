// 同一段原片只在常规复查全部失败后使用。输入只含按真实时间戳排列的格心、取景框和表面概率。
// 不存整图，不跨视频继承样本，不把色序或某个动作直接写回格心。
const D=22,MAX=48
const clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x))
function middle(values){
  if(!values.length)return NaN
  values.sort((a,b)=>a-b)
  return (values[(values.length-1)>>1]+values[values.length>>1])*.5
}

// 只需在第三遍重新取景时保存第二遍的稀疏点。表面图使用所选底图真实的那一张。
export function sparseView(clip){
  return {times:clip.times,rois:clip.rois,rows:clip.rows.map(({matrix,tiles})=>({matrix,tiles}))}
}
function measure(row){
  const m=row.matrix,x=[],y=[],sc=[]
  for(let i=0;i<m.length;i+=D)if(m[i]>.36){
    x.push(m[i+1]+60*m[i+9]);y.push(m[i+2]+60*m[i+10]);sc.push(m[i+11])
  }
  const cx=middle(x),cy=middle(y),scale=middle(sc)
  let score=0
  for(let i=0;i<m.length;i+=D)if(m[i]>.36){
    const dx=m[i+1]+60*m[i+9]-cx,dy=m[i+2]+60*m[i+10]-cy
    score+=m[i]/(1+(dx*dx+dy*dy)/225+(m[i+11]-scale)**2*4)
  }
  return {cx,cy,scale,score}
}
function project(roi,target,m,i){
  const x=roi.x+((m[i+1]+.5)/192-.5)*roi.w
  const y=roi.y+((m[i+2]+.5)/192-.5)*roi.h
  return [(x-target.x)/target.w*192+95.5,(y-target.y)/target.h*192+95.5,roi.w/target.w]
}
function combine(anchor,others,count){
  const {row,roi,shape}=anchor
  if(shape.score<3||!others.length)return row
  const m=new Float32Array(D*MAX),tiles=new Uint8Array(MAX*3)
  m.set(row.matrix);tiles.set(row.tiles)
  let length=row.matrix.length
  const origin=length
  const side=clamp(27*Math.exp(shape.scale),10,50)
  for(const r of others){
    if(r.shape.score<2)continue
    const a=r.row.matrix
    for(let i=0;i<a.length;i+=D){
      if(a[i]<.38)continue
      const [x,y,s]=project(r.roi,roi,a,i)
      if(x<0||x>=192||y<0||y>=192||s<.4||s>2.5)continue
      const dx=x+60*s*a[i+9]-shape.cx,dy=y+60*s*a[i+10]-shape.cy
      if(dx*dx+dy*dy>Math.max(11,.67*side)**2 ||
        Math.abs(a[i+11]+Math.log(s)-shape.scale)>.43)continue
      let best=-1,dist=Infinity
      for(let j=0;j<length;j+=D){
        const d=(x-m[j+1])**2+(y-m[j+2])**2
        if(d<dist){best=j;dist=d}
      }
      const key=best
      if(key>=0&&dist<(.28*side)**2){
        // 不因两个取景重合而重复计票，且不对相邻朝向、中心身份互相矛盾的点平均。
        if(m[key+13]*a[i+13]+m[key+14]*a[i+14]+m[key+15]*a[i+15]<.7||
          Math.abs(m[key+21]-a[i+21])>.65)continue
        const w=a[i]/(a[i]+m[key]*(key<origin?1.45:1))
        for(let c=3;c<9;c++)m[key+c]+=w*(a[i+c]-m[key+c])
        count.matches++
      }else if(length<D*MAX&&a[i]>=.64&&dist>(.47*side)**2){
        // 位置、预测中心偏移和格距一并转换到当前取景坐标，保留原像素和法向。
        m.set(a.subarray(i,i+D),length)
        m[length]=a[i]*.86
        m[length+1]=x;m[length+2]=y
        m[length+9]*=s;m[length+10]*=s;m[length+11]+=Math.log(s)
        const j=i/D*3
        tiles.set(r.row.tiles.subarray(j,j+3),length/D*3)
        length+=D;count.added++
      }
    }
  }
  return {matrix:m.slice(0,length),tiles:tiles.slice(0,length/D*3),surface:row.surface}
}
export function mergeViews(views){
  if(views.length<2)return null
  const {times}=views[0],n=times.length
  if(n<4||views.some(v=>v.rows.length!==n||v.rois.length!==n||v.times.length!==n||
    v.times.some((s,i)=>!Number.isFinite(s)||Math.abs(s-times[i])>.00001)||
    v.rois.some(r=>!r||!(r.w>0&&r.h>0)||!Number.isFinite(r.x+r.y+r.w+r.h))))return null
  const score=views.map(v=>v.rows.map(measure))
  const stats={added:0,matches:0,selected:views.map(()=>0)},rows=[],rois=[]
  for(let i=0;i<n;i++){
    const parts=views.map((v,k)=>{
      const shape=score[k][i]
      const value=shape.score+.2*(score[k][Math.max(0,i-1)].score+score[k][Math.min(n-1,i+1)].score)
      return {row:v.rows[i],roi:v.rois[i],shape,value,k}
    })
    const eligible=parts.filter(p=>p.row.surface).sort((a,b)=>b.value-a.value)
    if(!eligible.length)return null
    const chosen=eligible[0]
    stats.selected[chosen.k]++
    rows.push(combine(chosen,parts.filter(p=>p!==chosen),stats))
    rois.push(chosen.roi)
  }
  return {rows,rois,times,stats}
}

// 红橙的色相使用同一台相机的光照分布。每帧每类最多提供一个中位样本。
// 不把两个无明显差异的色团硬分开，也不假设每张画面中红橙各有一半。
function warm(m,t,i){
  const j=i/D*3,r=t[j],g=t[j+1],b=t[j+2],total=m[i+4]+m[i+7]
  if(m[i]<.35||total<.68||r<60||g>.82*r||b>.63*r)return
  const h=(g-b)/(r-Math.min(g,b))
  if(h<-.48||h>.79)return
  return {h,l:Math.log(r+.35*g),total}
}
function cluster(rows){
  if(rows.length<8)return
  const h=middle(rows.map(a=>a.h)),l=middle(rows.map(a=>a.l))
  return {h,l,sh:middle(rows.map(a=>Math.abs(a.h-h))),sl:middle(rows.map(a=>Math.abs(a.l-l)))}
}
function limits(red,orange){
  if(!red||!orange)return
  const dh=orange.h-red.h,dl=orange.l-red.l
  const hue=dh>=Math.max(.13,3.5*Math.max(red.sh,orange.sh))
  const light=dl>=Math.max(.21,3.6*Math.max(red.sl,orange.sl))&&dh>-.055
  if(!hue&&!light)return
  return {red,orange,hue,light,dh,dl}
}
export function relativeWarm(rows){
  const bank=[[],[]]
  for(const {matrix:m,tiles:t} of rows){
    const frame=[[],[]]
    for(let i=0;i<m.length;i+=D){
      if(m[i]<.66||Math.max(m[i+4],m[i+7])<.88)continue
      const v=warm(m,t,i)
      if(v)frame[+(m[i+7]>m[i+4])].push(v)
    }
    for(let c=0;c<2;c++)if(frame[c].length)bank[c].push({h:middle(frame[c].map(v=>v.h)),l:middle(frame[c].map(v=>v.l))})
  }
  const all=limits(...bank.map(cluster)),stats={samples:bank.map(b=>b.length),bins:0,adjusted:0,flips:0}
  if(!all)return {rows,stats}
  const levels=[100,145,190,235,290].map(v=>{
    const l=Math.log(v),local=limits(...bank.map(a=>cluster(a.filter(p=>Math.abs(p.l-l)<.23))))
    if(local?.hue)stats.bins++
    return {l,p:local?.hue?local:all}
  })
  const next=rows.map(row=>{
    const {matrix:m,tiles:t}=row
    let out
    for(let i=0;i<m.length;i+=D){
      const v=warm(m,t,i)
      if(!v)continue
      const p=levels.reduce((a,b)=>Math.abs(a.l-v.l)<=Math.abs(b.l-v.l)?a:b).p
      const h=v.h-(p.red.h+p.orange.h)*.5,l=v.l-(p.red.l+p.orange.l)*.5
      if(p.hue?Math.abs(h)>.5*p.dh+.23:Math.abs(h)>.18||Math.abs(l)>.5*p.dl+.19)continue
      const score=p.hue?clamp(h/p.dh,-1,1):clamp(l/p.dl,-1,1)
      if(Math.abs(score)<.19)continue
      const was=m[i+7]/v.total
      const weight=clamp((Math.abs(score)-.19)*2.2,0,.78)
      const orange=was+weight*(1/(1+Math.exp(-9*score))-was)
      if(Math.abs(orange-was)<.02)continue
      out??=m.slice()
      out[i+7]=v.total*orange;out[i+4]=v.total-out[i+7]
      stats.adjusted++
      stats.flips+=Number((was>.5)!==(orange>.5))
    }
    return out?{...row,matrix:out}:row
  })
  return {rows:stats.adjusted?next:rows,stats}
}
