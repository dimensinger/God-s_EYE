import {say,sayStored} from '../../../../core/i18n.js'
export function checkText(q,live=false){
  if(!q)return live?say('check.checking'):say('check.none');
  const count=q.conflicts?.length||0;
  if(q.status==='correct')return say('check.correct',{n:q.seen});
  if(q.status==='match')return live&&q.show?say('check.matchShow',{n:q.matched,color:say('colorIn.'+q.show)}):say('check.match',{n:q.matched});
  if(q.status==='wrong')return say(live?'check.wrongLive':'check.wrong',{n:count});
  if(q.status==='tracking'){
    if(q.step==null)return say('check.tracking');
    if(q.step===q.total)return say('check.reached');
    return say('check.progress',{step:q.step,total:q.total,next:q.next});
  }
  if(q.status==='misscramble')return say('check.misscramble');
  if(!live)return say('check.unsure');
  if(q.moving)return say('check.moving');
  return sayStored(q.reason)||say('check.waiting');
}

export function inspectionLabel(row){
  if(row.wrong)return row.inspection_check?.status==='wrong'?'打乱错误 · 观察期核验':'打乱错误 · 手动标记';
  if(row.inspection_check?.status==='wrong')return '已撤销打乱错误标记';
  if(row.mode==='smart')return '智能魔方同步';
  return checkText(row.inspection_check);
}
