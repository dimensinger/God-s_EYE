// 只用单帧格网和画面时间。既不读取打乱和解算路径，也不假设任何不可见格的颜色。
function inspectFacelets(grid,ms){
  const faces=[],dominant=new Set(),changed=[]
  let seen=0,bad=0,weak=0,uniform=-1,large=0
  for(let face=0;face<6;face++){
    const count=[0,0,0,0,0,0]
    let center=-1,n=0
    for(let i=0;i<9;i++){
      const base=(face*9+i)*6
      let sum=0,top=0
      for(let c=0;c<6;c++){
        sum+=grid[base+c]
        if(grid[base+c]>grid[base+top])top=c
      }
      const score=grid[base+top]
      if(score<.35||score<.70*sum)continue
      if(i===4)center=top
      count[top]++;n++
    }
    if(n<2)continue
    const color=center>=0?center:count.indexOf(Math.max(...count))
    const mixed=n-count[color]
    const confused=color===1?count[4]:color===4?count[1]:0
    weak+=confused;bad+=mixed-confused
    if(n>=3&&dominant.has(color))weak++
    if(n>=3)dominant.add(color)
    if(center>=0&&mixed-confused>=2&&count[color]>=3)changed.push(color)
    if(n>=8&&center>=0&&!mixed)uniform=color
    seen+=n;large=Math.max(large,n);faces.push(n)
  }
  const multi=faces.length>=2&&seen>=9&&large>=4
  const clean=!bad&&!weak&&(multi||uniform>=0)
  return {ms,seen,bad,weak,multi,uniform,changed,clean}
}

// 限制首个支持帧的时刻。后续帧只能确认稳定程度或指出矛盾，不能把晚完成的动作变成成功。
export function checkStop(times,rows,project,mark){
  if(!mark||!Number.isFinite(mark.at))return null
  const limit=mark.slack
  const pictures=[]
  for(let i=times.length-1;i>=0;i--){
    const ms=(times[i]-mark.at)*1000
    if(ms< -280)break
    if(ms>limit+210)continue
    const grid=project(rows[i])
    if(grid)pictures.push(inspectFacelets(grid,ms))
  }
  pictures.reverse()
  const near=pictures.filter(x=>x.ms>=-90&&x.ms<=limit)
  const conflict=pictures.filter(x=>x.ms>=-75&&x.seen>=6&&x.bad>=2)
  const stats={version:1,frames:near.length,conflicts:conflict.length,slack:limit}
  const matches=pictures.filter(x=>x.clean&&x.ms>=-90&&x.ms<=limit+110)
  let partial=null
  for(const a of matches){
    if(a.ms>limit)break
    for(const b of matches){
      if(b.ms< -20||b.ms-a.ms<18||b.ms-a.ms>125)continue
      // 不跨越后续又出现混色的画面拼凑两张“通过”帧。
      if(pictures.some(x=>x.ms>a.ms&&x.ms<=limit+85&&x.seen>=6&&x.bad+x.weak>0))continue
      const hit={...stats,status:'match',ms:Math.round(a.ms),seen:Math.max(a.seen,b.seen)}
      if(a.multi&&b.multi)return hit
      // 仅一面清晰时，要求同一中心色从混色转为整面一致，并由整段手序独立复原。
      if(a.uniform>=0&&a.uniform===b.uniform&&pictures.some(x=>x.ms<a.ms&&x.changed.includes(a.uniform)))
        partial={...hit,partial:true}
    }
  }
  if(partial)return partial
  // 连续多帧存在明确混色。红橙易混，不凭这一种色差判 DNF。
  if(conflict.length>=3&&conflict[0].ms<=limit&&conflict.at(-1).ms>=limit-15&&
      conflict.at(-1).ms-conflict[0].ms>=60&&
      !matches.some(x=>x.ms>=conflict[0].ms)&&!near.some(x=>x.clean))
    return {...stats,status:'unsolved'}
  return {...stats,status:'pending'}
}

