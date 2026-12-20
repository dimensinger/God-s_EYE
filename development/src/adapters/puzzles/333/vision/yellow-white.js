// 三阶格心的片内黄白校准。输入为 unpack_grid 的匿名输出。离线使用，不需要初态或时间线。
// 只在有两类色样，且持续出现有明显黄色色差的高亮“白色”时启用。
// 低置信点和两通道以外的概率不改。遇到证据不足或明显暖光保留输入。
function quantile(hist,n,q) {
  if(!n)return null
  let kth=Math.max(1,Math.ceil(n*q))
  for(let i=0;i<hist.length;i++)if((kth-=hist[i])<=0)return i-255
}
function profile(rows){
  const whites=new Uint32Array(511), yellows=new Uint32Array(511), hue=new Uint32Array(511)
  let nw=0,ny=0,nf=0,whiteFrames=0,yellowFrames=0,clips=0
  for(const {matrix:m,tiles:t} of rows){
    let w=false,y=false,hit=false,n=0
    for(let i=0,j=0;i<m.length;i+=22,j+=3){
      if(m[i]<.4)continue
      n++
      const r=t[j],g=t[j+1],b=t[j+2],v=Math.min(r,g),gap=v-b
      if(m[i+3]>.76&&v>=170&&b>140&&Math.abs(g-r)<50){
        w=true;whites[gap+255]++;nw++
      }
      if(m[i+6]>.76&&v>=110){
        y=true;yellows[gap+255]++;hue[g-r+255]++;ny++
      }
      if(m[i+3]>.70&&v>=220&&g>=238&&g-r>=-12&&gap>=45)hit=true
    }
    if(n<4)continue
    nf++
    if(w)whiteFrames++
    if(y)yellowFrames++
    if(hit)clips++
  }
  const white=quantile(whites,nw,.25),yellow=quantile(yellows,ny,.5),greenRed=quantile(hue,ny,.5)
  const reason=whiteFrames<12||yellowFrames<12||ny<24||nw<24?'few':
    white>14||greenRed<1?'warm':yellow<60||yellow>170?'chroma':
    clips<Math.max(10,.02*nf)?'isolated':'active'
  return {active:reason==='active',reason,white,yellow,greenRed,whiteFrames,yellowFrames,clips,nf,
    threshold:Math.max(24,20+(white??0))}
}

// 高光完全剪白时，只允许从同一格的短轨迹借色。禁止从相邻格颜色、面是否同色、初态或终态推断。
// 坐标单位为 192 裁图像素。双向最近、相邻点运动一致，且需在数帧内找到至少两个高亮黄样本。
function nearest(m,x,y){
  // 距离均为平方值，最近点须与次近点有足够间隔。
  let best=100,runner=Infinity,q=-1
  for(let k=0;k<m.length;k+=22){
    if(m[k]<.4)continue
    const d=(m[k+1]-x)**2+(m[k+2]-y)**2
    if(d<best){runner=best;best=d;q=k}
    else if(d<runner)runner=d
  }
  return best*2<runner?q:-1
}
function link(a,i,b){
  const x=a[i+1],y=a[i+2]
  const j=nearest(b,x,y)
  if(j<0||nearest(a,b[j+1],b[j+2])!==i||b[j+3]+b[j+6]<.72)return -1
  const dx=b[j+1]-x,dy=b[j+2]-y
  if(dx*dx+dy*dy>64)return -1
  // 用该点的位移预测邻居位置，降低转层或换面时串格的风险。
  let good=0,total=0
  for(let k=0;k<a.length;k+=22){
    if(k===i||a[k]<.4||(a[k+1]-x)**2+(a[k+2]-y)**2>60*60)continue
    total++
    const u=a[k+1]+dx,v=a[k+2]+dy
    const l=nearest(b,u,v)
    if(l!==-1&&l!==j&&(b[l+1]-u)**2+(b[l+2]-v)**2<=20)good++
  }
  return good>=3&&good>=.6*total?j:-1
}
function evidence(rows,f,k,step,limit){
  let votes=0,max=0
  for(let n=1;n<=limit;n++){
    const t=f+step
    if(!rows[t])break
    const next=rows[t]
    k=link(rows[f].matrix,k,next.matrix)
    if(k<0)break
    f=t
    const p=k/22*3,r=next.tiles[p],g=next.tiles[p+1],b=next.tiles[p+2]
    const v=Math.min(r,g),gap=v-b
    if(v<193||g-r< -13||g-r>56||gap< -9)break
    if(gap>31){votes++;max=Math.max(max,gap)}
    if(votes>=2&&max>=48)return true
  }
  return false
}

// 所有追踪只读原始观测，避免一次改色成为后续帧的证据。
// 每点 22 个数，白色和黄色概率分别在偏移 3 和 6。
export function calibrateYellowWhite(rows){
  const scene=profile(rows)
  const info={reason:scene.reason,frames:0,direct:0,tracked:0}
  if(!scene.active)return {rows,info}
  const calibrated=rows.map((row,f)=>{
    const {matrix:m,tiles:t}=row
    let out
    for(let i=0,j=0;i<m.length;i+=22,j+=3){
      if(m[i]<.4)continue
      const white=m[i+3],yellow=m[i+6]
      const r=t[j],g=t[j+1],b=t[j+2],v=Math.min(r,g),gap=v-b
      // 暖光下偏红而色差小的白格，保留原始概率。
      if(r>g&&g-b<48)continue
      if(gap>scene.threshold){
        if(white+yellow<=.68||white<=yellow||v<=150||g-r< -14||g-r>=72)continue
        info.direct++
      }else{
        if(white<.68||v<236||g-r< -8||g-r>16||gap< -6)continue
        if(!evidence(rows,f,i,-1,14)&&!evidence(rows,f,i,1,14))continue
        info.tracked++
      }
      out??=m.slice()
      out[i+3]=gap>scene.threshold?white-.98*white:.02*white
      out[i+6]=yellow+.98*white
    }
    if(!out)return row
    info.frames++
    return {...row,matrix:out}
  })
  return {rows:info.frames?calibrated:rows,info}
}
