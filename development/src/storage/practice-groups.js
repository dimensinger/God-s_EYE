import {classic,compatible,installed,puzzleId,samePractice} from '../core/projects.js'
// 旧记录只有 mode，仍按原默认组 ID 归属，不回写历史库。
export const practiceModes=Object.freeze({standard:'普通魔方',blind:'盲拧',smart:'智能魔方'})
export const defaultGroups=()=>[
  {id:'standard',name:'日常练习',mode:'standard',puzzleId:'333'},
  {id:'blind',name:'盲拧练习',mode:'blind',puzzleId:'333'},
  {id:'smart',name:'智能练习',mode:'smart',puzzleId:'333'}
]
export const groupKey=row=>row.groupId??row.mode??'standard'
const uuid=/^[\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12}$/i
const normal=s=>s.normalize('NFKC').toLowerCase()
export function cleanName(text){
  const name=typeof text==='string'?text.trim().normalize('NFC'):''
  if(!name)throw Error('请输入分组名称')
  if(Array.from(name).length>40||/[\u0000-\u001f\u007f]/.test(name))throw Error('分组名称请用 1–40 个字符')
  return name
}
export function checkedGroups(list,{preserveMissing=false}={}){
  if(!Array.isArray(list))throw Error('分组信息无效')
  const ids=new Set(),names=new Set()
  const groups=list.map(g=>{
    if(!g||typeof g.id!=='string'||typeof g.mode!=='string'||!Object.hasOwn(practiceModes,g.mode)||
       (!uuid.test(g.id)&&g.id!==g.mode)||ids.has(g.id))throw Error('分组编号或模式无效')
    const name=cleanName(g.name),key=normal(name)
    if(names.has(key))throw Error('已有同名分组，请换一个名称')
    ids.add(g.id);names.add(key)
    // 已保存的本地组在卸载模块后保留原值。新建或从不可信的备份读入时必须能真正解析该项目。
    if(!preserveMissing||installed(g))compatible(g)
    else if(typeof g.puzzleId!=='string'||!/^[a-z0-9][a-z0-9_-]{0,47}$/.test(g.puzzleId)||g.mode!=='standard')
      throw Error('分组项目无效')
    if(g.id===g.mode&&!classic(g))throw Error('旧版默认分组只能使用三阶')
    return {id:g.id,mode:g.mode,name,puzzleId:puzzleId(g)}
  })
  if(Object.keys(practiceModes).some(k=>!groups.some(g=>g.mode===k&&classic(g))))throw Error('备份缺少训练模式对应的分组')
  return groups
}
// 预览与提交均从完整数据计算，绝不受成绩页的过滤条件或分页影响。
export function removalPlan(groups,rows,mediaKeys,group){
  const target=groups.find(g=>g.id===group.id)
  if(!target||target.name!==group.name||!samePractice(target,group))throw Error('分组已变化，请重新选择')
  const ids=rows.filter(r=>groupKey(r)===target.id).map(r=>r.record_id).sort()
  const media=new Set(mediaKeys)
  const videos=ids.filter(id=>media.has(id))
  let next=groups.find(g=>g.id!==target.id&&samePractice(g,target))
  if(!next&&!classic(target))next=groups.find(g=>g.mode===target.mode&&classic(g))
  if(!next){
    const base=defaultGroups().find(g=>g.mode===target.mode).name
    let name=base,i=2
    while(groups.some(g=>normal(g.name)===normal(name)))name=base+' ('+(i++)+')'
    next={id:null,name,mode:target.mode,puzzleId:puzzleId(target)}
  }
  return {group:{...target},ids,videos,next:{...next}}
}

export function applyRemoval(groups,rows,mediaKeys,preview){
  const plan=removalPlan(groups,rows,mediaKeys,preview.group)
  const same=(a,b)=>a.length===b.length&&a.every((id,i)=>id===b[i])
  if(plan.next.id!==preview.next.id||plan.next.name!==preview.next.name||
     !same(plan.ids,preview.ids)||!same(plan.videos,preview.videos))
    throw Error('分组、成绩或录像已变化。未删除，请重新核对。')
  const remaining=groups.filter(g=>g.id!==plan.group.id)
  const next=plan.next
  // 新 ID 防止原分组仍未结束的保存任务写回新组。
  if(!next.id){
    next.id=crypto.randomUUID()
    remaining.push(next)
  }
  return {groups:checkedGroups(remaining,{preserveMissing:true}),next,ids:plan.ids}
}
export function editGroups(list,item,create){
  const old=list.find(g=>g.id===item.id)
  if(create&&old)throw Error('分组编号已存在')
  if(!create&&!old)throw Error('没有找到要修改的分组')
  if(old&&!samePractice(old,item))throw Error('分组创建后不能更改项目或训练模式')
  compatible(item)
  return checkedGroups(create?[...list,item]:list.map(g=>g.id===item.id?{...g,name:item.name}:g),{preserveMissing:true})
}
export function mergeGroups(list,additional){
  if(!additional?.length)return list
  const merged=list.slice()
  const names=new Set(list.map(g=>normal(g.name)))
  const ids=new Map(list.map(g=>[g.id,g]))
  for(const item of checkedGroups(additional)){
    const found=ids.get(item.id)
    if(found){
      if(!samePractice(found,item))throw Error('备份分组与本地分组的项目或模式不符')
      continue
    }
    let name=item.name,k=2
    while(names.has(normal(name))){
      const suffix=' ('+(k++)+')'
      name=Array.from(item.name).slice(0,40-suffix.length).join('')+suffix
    }
    merged.push({...item,name});names.add(normal(name))
  }
  return checkedGroups(merged,{preserveMissing:true})
}
export function checkMembership(row,groups){
  const id=groupKey(row)
  const group=groups instanceof Map?groups.get(id):groups.find(g=>g.id===id)
  if(!group||!samePractice(group,row))throw Error('成绩与练习分组的项目或模式不符')
  return id
}
// 物理存储的 num 继续供旧版和录像清理排序使用。展示、复盘和图表使用组内编号。
export const visibleRow=row=>row?.groupNum?{...row,num:row.groupNum}:row
export function nextNumbers(rows){
  const next=new Map()
  for(const r of rows){
    const id=groupKey(r)
    next.set(id,Math.max(next.get(id)||1,(r.groupNum||r.num||0)+1))
  }
  return next
}
