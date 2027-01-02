// 每台相机各记各的。manual 是用户手动选过的规格，优先用。picked 是自动上次选中的画面，只用来显示。
// 不存相机名字，只存由名字算出的短码，用来认出是不是同一台。
const key='godseye.modular.specs.v1',session={}
const code=label=>{let h=2166136261;for(const c of label)h=Math.imul(h^c.codePointAt(0),16777619);return (h>>>0).toString(36)}
const load=()=>{try{const v=JSON.parse(localStorage.getItem(key));return v&&typeof v==='object'?v:{}}catch{return {}}}
export const choiceOf=label=>(label?load()[code(label)]:session)||{}
export function remember(label,patch){
  if(!label){Object.assign(session,patch);return}
  const all=load(),id=code(label);all[id]={...all[id],...patch}
  try{localStorage.setItem(key,JSON.stringify(all))}catch{}
}
