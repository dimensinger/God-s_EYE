// 使用右手系 R、U、F。行优先矩阵将物理色轴转到选手坐标或画面右、上、朝镜头。
import {zh} from '../../../../core/stored-text.js'
import {FACES,NORMAL,FACELETS,rotate,dot} from './model-state.js'
import {basis,faceOf,reframe,identity} from '../blind/bld-cube.js'
export const I=[1,0,0,0,1,0,0,0,1]
export const transpose=a=>[a[0],a[3],a[6],a[1],a[4],a[7],a[2],a[5],a[8]]
export const apply=(a,v)=>[0,3,6].map(j=>a[j]*v[0]+a[j+1]*v[1]+a[j+2]*v[2])
export function mul(a,b){
  const c=Array(9)
  for(let i=0;i<9;i+=3)for(let k=0;k<3;k++)
    c[i+k]=a[i]*b[k]+a[i+1]*b[k+3]+a[i+2]*b[k+6]
  return c
}
export function corr(a,b){
  let x=0
  for(let i=0;i<9;i++)x+=a[i]*b[i]
  return x
}
export const angle=(a,b=I)=>Math.acos(Math.min(1,Math.max(-1,(corr(a,b)-1)*.5)))
export const normal=f=>NORMAL[FACES.indexOf(f)]
export const opposite=f=>FACES[(FACES.indexOf(f)+3)%6]
const toFace=v=>FACES[NORMAL.findIndex(n=>dot(n,v)>.99)]
const clean=x=>Math.round(x)||0
const quarter={'':1,"'":-1,'2':2}
export const relativeRE=/^(?:[URFDLB]w?|[MESxyz])(?:2|')?$/
export function motion(word){
  if(!relativeRE.test(word))throw Error(zh('view.badMove'))
  const ch=word[0],face=({x:'R',y:'U',z:'F',M:'L',E:'D',S:'F'})[ch]||ch
  const kind='xyz'.includes(ch)?'rotation':word[1]==='w'?'wide':'MES'.includes(ch)?'slice':'face'
  return {axis:normal(face),angle:-Math.PI/2*quarter[word.slice(kind==='wide'?2:1)],kind,
    active:d=>kind==='rotation'||(kind==='wide'?d>=0:d===(kind==='slice'?0:1))}
}
const movesCache=new Map()
export function permutation(word){
  if(movesCache.has(word))return movesCache.get(word)
  const {axis,angle,active}=motion(word)
  const key=(n,p)=>n.concat(p).map(clean).join(',')
  const where=new Map(FACELETS.map(({n,pos,index})=>[key(n,pos),index]))
  const perm=Uint8Array.from(FACELETS,({n,pos,index})=>active(dot(pos,axis))?
    where.get(key(rotate(n,axis,-angle),rotate(pos,axis,-angle))):index)
  if(new Set(perm).size!==54)throw Error(zh('view.badTurn'))
  movesCache.set(word,perm)
  return perm
}
export const transform=(state,map)=>Uint8Array.from(map,i=>state[i])
export const relativeTurn=(state,word)=>transform(state,permutation(word))
export const frameOf=(top,front)=>{
  const b=basis({top,front})
  const rows=[b.colors[1],top,front].flatMap(normal)
  return {top,front,rows,indices:b.map,reverse:b.inv,
    toLocal:Array.from(FACES,f=>FACES[b.colors.indexOf(f)]),colors:b.colors}
}
export const FRAMES=Array.from(FACES,top=>Array.from(FACES,front=>
  dot(normal(top),normal(front))===0?frameOf(top,front):null).filter(Boolean)).flat()
export const fromCenters=state=>FRAMES.find(a=>a.top===faceOf(state[4])&&a.front===faceOf(state[22]))
export function closest(a){
  let best=-Infinity,q
  for(const f of FRAMES){
    const c=corr(a,f.rows)
    if(c>best){best=c;q=f}
  }
  return q
}
export const HOME=closest(I)
export const onFace=(m,g)=>reframe(m,g.toLocal)
const rotationWords=Array.from("xyz",a=>[a,a+"'",a+"2"]).flat()
export const group=rotationWords.map(word=>({word,g:fromCenters(relativeTurn(identity,word))}))
const byIndex=new Map(FRAMES.map((f,i)=>[f,i]))
const composed=FRAMES.map(f=>FRAMES.map(q=>closest(mul(f.rows,q.rows))))
export const compose=(a,b)=>composed[byIndex.get(a)][byIndex.get(b)]
export const undo=g=>closest(transpose(g.rows))
export function advance(g,word){
  if('URFDLB'.includes(word[0])&&!word.includes('w'))return g
  return compose(fromCenters(relativeTurn(identity,word)),g)
}
export function delta(left,right){return compose(right,undo(left))}
export function spinWords(rot,via=null){
  if(rot===HOME)return []
  const single=group.find(a=>a.g===rot)
  if(single)return [single.word]
  const choices=[]
  for(const a of group)for(const b of group)if(compose(b.g,a.g)===rot){
    const cost=Number(a.word.endsWith('2'))+Number(b.word.endsWith('2'))-(via?corr(via,a.g.rows):0)
    choices.push({word:[a.word,b.word],cost})
  }
  return choices.sort((a,b)=>a.cost-b.cost)[0].word
}
// 相机前后以魔方坐标命名。选手侧观察 F，另一侧观察 B。
// 左侧、右侧、近选手（拍 F）、选手对面（拍 B）。名称在语言文件的 position.*。
export const positions=Object.freeze({left:true,right:true,front:true,back:true})
export const position=s=>Object.hasOwn(positions,s)?s:'left'
export function viewBasis(side,pitch=23,yawOffset=0){
  const yaw=({front:0,right:90,back:180,left:-90}[position(side)]+yawOffset)*Math.PI/180
  const e=pitch*Math.PI/180,c=Math.cos(yaw),s=Math.sin(yaw),a=Math.sin(e),b=Math.cos(e)
  return [c,0,-s,-a*s,b,-a*c,b*s,a,b*c]
}
// 只有 M/E/S 会让白顶绿前手序的中心轴在固定拿法下改变，先补偿这部分变化。
export function fixedSequence(events){
  let frame=HOME
  return events.map(e=>{
    const move=onFace(e.move,frame)
    const before=frame
    frame=advance(frame,move)
    return {before,after:frame,move}
  })
}
