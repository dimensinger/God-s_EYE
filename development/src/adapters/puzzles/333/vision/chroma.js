// 只有两次重新定位后仍失败的原片才会走到这里。RGB 取自各格心附近的 3×3 中值。
// Web 版网络的六色按 URFDLB 排列，R=红、L=橙。禁止在这里使用训练日志或计时时刻。
export function warmStats(rows){
  let warm=0,dim=0,orange=0
  for(const {matrix:m,tiles:t} of rows){
    for(let i=0,j=0;i<m.length;i+=22,j+=3){
      if(m[i]<.4)continue
      let key=0
      for(let c=1;c<6;c++)if(m[i+3+c]>m[i+3+key])key=c
      const r=t[j],g=t[j+1],b=t[j+2]
      if((key!==1&&key!==4)||r<=g||r<=b)continue
      warm++
      if(r<146)dim++
      if(key===4)orange++
    }
  }
  return {warm,dim:dim/(warm||1),orange:orange/(warm||1),
    retry:warm>=30&&(dim>.21*warm||orange<.13*warm)}
}

// 只在红色通道明显占优时大幅校正。保持两类概率和以及其他观测不变。
export function rebalance(rows){
  return rows.map(row=>{
    const m=row.matrix.slice(),p=row.tiles
    for(let i=0,j=0;i<m.length;i+=22,j+=3){
      const r=p[j],g=p[j+1],b=p[j+2]
      const weight=.988/(1+Math.exp(-.068*(r-Math.max(g,b)-30)))
      const total=m[i+4]+m[i+7]
      const target=total/(1+Math.exp((145-r-.7*g+.65*b)/13))
      m[i+7]+=weight*(target-m[i+7])
      m[i+4]=total-m[i+7]
    }
    return {...row,matrix:m}
  })
}
