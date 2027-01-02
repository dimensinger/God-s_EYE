const face={U:'白',R:'红',F:'绿',D:'黄',L:'橙',B:'蓝'};

export function checkText(q,live=false){
  if(!q)return live?'正在核验打乱…':'未核验';
  const count=q.conflicts?.length||0;
  const guide=live&&face[q.show]?' · 可展示'+face[q.show]+'色中心的一面':'';
  if(q.status==='correct')return '打乱正确 · 已核对 '+q.seen+' 格，局面唯一';
  if(q.status==='match')return '部分吻合 · 已核对 '+q.matched+' 格'+guide;
  if(q.status==='wrong')return '打乱错误 · '+count+' 格与目标不符'+(live?'，请核对打乱':'');
  if(q.status==='tracking'){
    if(q.step==null)return '跟踪打乱中 · 请让相邻两面的中心入镜';
    if(q.step===q.total)return '已到目标步骤 · 按空格进入观察核验';
    return '打乱进度 '+q.step+' / '+q.total+' · 下一步 '+q.next;
  }
  if(q.status==='misscramble')return '检测到打乱错误';
  if(!live)return '证据不足，未判错';
  if(q.moving)return '局面有变化，正在重新核验';
  return q.reason||'正在核验 · 请让两个相邻面的中心入镜';
}

export function inspectionLabel(row){
  if(row.wrong)return row.inspection_check?.status==='wrong'?'打乱错误 · 观察期核验':'打乱错误 · 手动标记';
  if(row.inspection_check?.status==='wrong')return '已撤销打乱错误标记';
  if(row.mode==='smart')return '智能魔方同步';
  return checkText(row.inspection_check);
}
