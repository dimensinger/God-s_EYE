// 所有位置按 URFDLB 存储。位置和贴纸都用 0..53，数字相等才算该贴纸回到原位。
import {FACELETS,BLOCKS,FACES,NORMAL,add,scale,cross,dot,rotate,turnAngle} from '../review/model-state.js'
export {FACELETS,BLOCKS,FACES,NORMAL}
export const names={U:'白',R:'红',F:'绿',D:'黄',L:'橙',B:'蓝'}
export const palette={U:'#fcfcf6',R:'#ed374b',F:'#12bc80',D:'#ffda33',L:'#ff802a',B:'#2566e8'}
export const faces=Array.from(FACES)
export const identity=Uint8Array.from({length:54},(_,i)=>i)
export const home='UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB'
export const pieces=BLOCKS.filter(p=>p.cells.length>1).map(p=>p.cells.map(s=>s.index))
export const cellPiece=Array.from(identity,i=>pieces.findIndex(p=>p.includes(i)))
export const codeCells=Object.fromEntries(['edge','corner'].map(kind=>[kind,Array.from('ULFRBD').flatMap(f=>
 (kind==='edge'?[1,5,7,3]:[0,2,8,6]).map(i=>9*FACES.indexOf(f)+i))]))
export const SPEFFZ='ABCDEFGHIJKLMNOPQRSTUVWX'
// 照用户提供的展开图逐行录入。B 在 U 上方，相对正视背面需转 180°。中间位表示中心，不参与编码。
const chiChuNet={
  U:'DEG'+'C.G'+'AAJ',L:'EDC'+'X.T'+'QLM',F:'BBL'+'S.Q'+'NJY',
  R:'KHI'+'R.Z'+'ZPS',D:'WIX'+'K.O'+'OMR',B:[...'PNT'+'W.Y'+'FFH'].reverse().join('')
}
const chiChu=kind=>codeCells[kind].map(i=>chiChuNet[FACES[Math.floor(i/9)]][i%9]).join('')
export const letterPlans={
  speffz:{title:'Speffz',edge:SPEFFZ,corner:SPEFFZ},
  chichu:{title:'彳亍',edge:chiChu('edge'),corner:chiChu('corner')}
}
export const planOf=cfg=>Object.keys(letterPlans).find(k=>['edge','corner'].every(
  kind=>cfg[kind].length===24&&cfg[kind].every((v,i)=>v===letterPlans[k][kind][i])))||'custom'
export const planName=cfg=>letterPlans[planOf(cfg)]?.title||'自定义'
export const kindOf=i=>i%9===4?'center':(i%9)%2===1?'edge':'corner'
export const faceOf=i=>FACES[Math.floor(i/9)]
export function sticker(i){
  const a=faceOf(i)
  if(i%9===4)return a
  return a+Array.from('UDFBRL').filter(f=>f!==a&&pieces[cellPiece[i]].some(v=>faceOf(v)===f)).join('')
}
export function stickerIndex(code){
  if(typeof code!=='string')return -1
  return identity.findIndex(i=>{const label=sticker(i)
    return label[0]===code[0]&&label.length===code.length&&[...label].every(f=>code.includes(f))})
}
export const defaultScheme=()=>({top:'D',front:'F',edgeBuffer:stickerIndex('UF'),cornerBuffer:stickerIndex('UFR'),
  edge:[...SPEFFZ],corner:[...SPEFFZ]})
export const labelAt=(cfg,i)=>i%9===4?faceOf(i):cfg[kindOf(i)][codeCells[kindOf(i)].indexOf(i)]
export function validScheme(c){
  if(!c||!faces.includes(c.top)||!faces.includes(c.front)||FACES.indexOf(c.top)%3===FACES.indexOf(c.front)%3)throw Error('顶色和前色要选相邻的两面')
  const out={top:c.top,front:c.front}
  for(const [key,cn] of [['edge','棱'],['corner','角']]){
    const k=key+'Buffer',v=c[key]
    if(!codeCells[key].includes(c[k]))throw Error('请选择'+cn+'缓冲贴纸')
    if(!Array.isArray(v)||v.length!==24||!v.every(l=>typeof l==='string'&&/^[\p{L}\p{N}]{1,3}$/u.test(l)))
      throw Error(cn+'编码每格需要 1–3 个字母、汉字或数字')
    const letters=v.map(l=>l.normalize('NFC'))
    const duplicate=letters.find((l,i)=>letters.indexOf(l)!==i)
    if(duplicate)throw Error(cn+'编码中「'+duplicate+'」重复，请分开设置')
    out[key]=letters;out[k]=c[k]
  }
  return out
}
const normal=f=>NORMAL[FACES.indexOf(f)]
const faceByVector=v=>FACES[NORMAL.findIndex(w=>dot(v,w)>.999)]
const at=(pos,n)=>FACELETS.findIndex(c=>dot(n,c.n)>.999&&c.pos.every((x,k)=>Math.abs(x-pos[k])<.0001))
export function inverse(p){
  const r=new Uint8Array(54)
  for(let i=0;i<54;i++)r[p[i]]=i
  return r
}
const frames=new Map()
export function basis({top,front}){
  const k=top+front
  if(frames.has(k))return frames.get(k)
  const y=normal(top),z=normal(front)
  if(!y||!z||dot(y,z)!==0)throw Error('顶色和前色必须相邻')
  const x=cross(y,z)
  const mul=p=>add(add(scale(x,p[0]),y,p[1]),z,p[2])
  const map=Uint8Array.from(FACELETS,c=>at(mul(c.pos),mul(c.n)))
  const colors=faces.map((_,i)=>faceByVector(mul(NORMAL[i])))
  const result={map,inv:inverse(map),colors}
  frames.set(k,result)
  return result
}
export const notation=/^[URFDLBMES](2|')?$/
export const moves=['.',...Array.from('URFDLBMES',x=>[x,x+'2',x+"'"]).flat()]
export const invert=m=>m.endsWith('2')?m:m.endsWith("'")?m[0]:m+"'"
export function parseMoves(s){
  const a=s.trim().replace(/[’′]/g,"'").split(/\s+/)
  if(!a.length||a.length>1500||!a.every(m=>notation.test(m)))throw Error('请用空格分开 U R F D L B M E S 手序，支持逆转和半转')
  return a
}
const slices={M:'L',E:'D',S:'F'}
export function layer(m){
  const slice=m[0] in slices
  return {axis:normal(slices[m[0]]||m[0]),which:slice?0:1,angle:turnAngle(m)}
}
// 目标位置 -> 原位置。M 随 L，E 随 D，S 随 F，转动时包括中心贴纸。
const perms=Object.fromEntries(moves.slice(1).map(m=>{
  const {axis,which,angle}=layer(m)
  return [m,Uint8Array.from(FACELETS,c=>dot(c.pos,axis)===which?
    at(rotate(c.pos,axis,-angle),rotate(c.n,axis,-angle)):c.index)]
}))
export function turn(raw,m){
  const p=perms[m]
  if(!p)throw Error('不支持的动作 '+m)
  return Uint8Array.from(p,i=>raw[i])
}
export const centerFrame=raw=>basis({top:faceOf(raw[4]),front:faceOf(raw[22])})
export function aligned(raw){
  const {inv}=centerFrame(raw)
  return Uint8Array.from(inv,i=>raw[i])
}
export function reframe(move,colors){
  if(!notation.test(move))throw Error('无效动作')
  const a=move[0],f=colors[FACES.indexOf(slices[a]||a)]
  if(!(a in slices))return f+move.slice(1)
  const tag='EMS'[FACES.indexOf(f)%3]
  return tag+(slices[tag]===f?move:invert(move)).slice(1)
}
export function initialIds(state){
  if(typeof state!=='string'||!/^[URFDLB]{54}$/.test(state))throw Error('盲拧初态无效')
  const raw=identity.slice()
  for(const p of pieces){
    const homePiece=pieces.find(q=>p.length===q.length&&q.every(v=>p.some(j=>state[j]===faceOf(v))))
    if(!homePiece)throw Error('打乱存在非法块')
    for(const j of p)raw[j]=homePiece.find(v=>faceOf(v)===state[j])
  }
  if(new Set(raw).size!==54||!faces.every((f,i)=>state[i*9+4]===f))throw Error('打乱存在重复块或中心错误')
  return raw
}
export function relabel(raw,layout){
  return Uint8Array.from(layout.map,i=>layout.inv[raw[i]])
}
export function toPhysical(state,layout){
  return Array.from(layout.inv,i=>layout.colors[Math.floor(state[i]/9)]).join('')
}
export function isHome(state){return state.every((x,i)=>x===i)}
// 搜索的动作使用随中心移动的标准色轴。复盘的轴锁在开始时的自选坐标系。
// 每次中层转动均更新中心方向，下一步才可正确地把物理颜色轴换回固定观察轴。
export function walk(initial,events,cfg,fixedInput=false){
  const base=basis(cfg)
  let raw=relabel(initialIds(initial),base)
  const states=[raw],frames=[raw],steps=[]
  for(const event of events){
    const pose=centerFrame(raw)
    const colors=pose.colors.map(f=>base.colors[FACES.indexOf(f)])
    const reverse=faces.map(f=>FACES[colors.indexOf(f)])
    const display=fixedInput?event.move:reframe(event.move,reverse)
    const move=fixedInput?reframe(display,colors):event.move
    raw=turn(raw,display)
    states.push(raw);frames.push(aligned(raw))
    const step={...event,move,display}
    if(event.quarter&&move[1]==='2'){
      step.displayQuarter=fixedInput?event.quarter:reframe(event.quarter,reverse)
      step.quarter=fixedInput?reframe(event.quarter,colors):event.quarter
    }
    steps.push(step)
  }
  return {states,frames,steps,final:toPhysical(frames.at(-1),base)}
}
export function applyNormalized(state,m){
  const raw=turn(identity,m),idx=aligned(raw)
  return Array.from(idx,i=>state[i]).join('')
}
export function codeTitle(c){
  return names[c.top]+'顶'+names[c.front]+'前'
}
