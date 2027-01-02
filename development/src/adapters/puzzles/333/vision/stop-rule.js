// 终态裁定和能否还原手序是两个独立结果。人工确认不能消除打乱错误或起表前动作。
import {zh} from '../../../../core/stored-text.js'
export function stopVerdict(input,manual=false){
  const gate=input??{status:'assumed'}
  if(manual)return {...gate,automatic:gate.automatic??gate.status,status:'manual'}
  if(gate.status==='pending')return {...gate,status:'assumed'}
  return gate
}
export function manualPatch(r){
  if(r.manualStop){
    const state=r.stopBefore
    if(!state)throw Error(zh('stop.noBackup'))
    return {...state,manualStop:false,stopBefore:null}
  }
  if(r.wrong)throw Error(zh('stop.checkScramble'))
  const {analysis,result,dnf,tps,prestart,stopCheck,options}=r
  const stopBefore={analysis,result,dnf,tps,prestart,stopCheck,options}
  return {manualStop:true,stopBefore,stopCheck:stopVerdict(stopCheck,true),
    dnf:!!prestart?.count,analysis:result?.ok?'ready':'failed',
    result:result?.ok?result:{ok:false,reason:zh('stop.marked')}}
}
