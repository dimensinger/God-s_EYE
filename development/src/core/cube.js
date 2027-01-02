import {zh} from './stored-text.js'
import {cube} from '../station/art.js'

// URFDLB 依次为上、右、前、下、左、后。法向和格心都用整数，偶数阶不依赖中心块。
const faces='URFDLB'
const normals=[[0,1,0],[1,0,0],[0,0,1],[0,-1,0],[-1,0,0],[0,0,-1]]
const upFaces='BUUFUU'
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
const cross=([a,b,c],[x,y,z])=>[b*z-c*y,c*x-a*z,a*y-b*x]
function clockwise(v,axis){
  const d=dot(v,axis)
  return cross(v,axis).map((k,i)=>k+axis[i]*d)
}
function geometry(n){
  const cells=[],lookup=new Map()
  const key=(p,normal)=>p.join(',')+'/'+normal.join(',')
  for(const [face,normal] of normals.entries()){
    const up=normals[faces.indexOf(upFaces[face])],right=cross(up,normal)
    for(let r=0;r<n;r++)for(let c=0;c<n;c++){
      const p=normal.map((v,i)=>v*(n-1)+right[i]*(2*c-n+1)+up[i]*(n-1-2*r))
      lookup.set(key(p,normal),cells.length)
      cells.push({p,normal})
    }
  }
  const tables=new Map()
  return function permutation({face,width,count,token}){
    if(tables.has(token))return tables.get(token)
    const axis=normals[faces.indexOf(face)],map=new Uint16Array(cells.length)
    for(let from=0;from<cells.length;from++){
      let {p,normal}=cells[from]
      if(dot(p,axis)>=n-1-2*(width-1)){
        for(let j=0;j<count;j++){
          p=clockwise(p,axis)
          normal=clockwise(normal,axis)
        }
      }
      const to=lookup.get(key(p,normal))
      if(to===undefined)throw Error(zh('cube.grid'))
      map[to]=from
    }
    tables.set(token,map)
    return map
  }
}

export function createCube({order:n,length}){
  if(!Number.isInteger(n)||n<2||n>17||!Number.isInteger(length)||length<1||length>300)
    throw Error(zh('cube.order'))
  const size=n*n
  const home=Array.from(faces,f=>f.repeat(size)).join('')
  let permutation
  function turn(text){
    if(typeof text!=='string')throw Error(zh('cube.moveType'))
    const match=/^(?:([1-9]\d?)?([URFDLB])(w)?|([urfdlb]))(2|')?$/.exec(text)
    if(!match)throw Error(zh('cube.unknownMove',{move:text.slice(0,20)}))
    const [,num,outer,w,alias,sign='']=match
    const face=outer||alias.toUpperCase()
    const width=num?Number(num):w||alias?2:1
    if(num&&(!w||width<2)||width>=n)
      throw Error(zh('cube.layers',{n,move:text}))
    const token=(width>2?width:'')+face+(width>1?'w':'')+sign
    return {face,width,count:sign==='2'?2:sign?3:1,token}
  }
  function apply(state,text){
    if(typeof state!=='string'||state.length!==home.length)throw Error(zh('cube.stateSize'))
    permutation??=geometry(n)
    const map=permutation(turn(text))
    let next=''
    for(const from of map)next+=state[from]
    return next
  }
  function isSolved(state){
    if(typeof state!=='string'||state.length!==home.length)return false
    const seen=new Set()
    for(let i=0;i<state.length;i+=size){
      const color=state[i]
      if(!faces.includes(color)||seen.has(color)||state.slice(i,i+size)!==color.repeat(size))return false
      seen.add(color)
    }
    return true
  }
  function parse(source){
    if(typeof source!=='string'||!source.trim()||source.length>4096)throw Error(zh('cube.enterScramble'))
    const list=source.trim().replace(/[’′]/g,"'").split(/\s+/)
    if(list.length>512)throw Error(zh('cube.tooLong'))
    const moves=list.map(m=>turn(m).token)
    const initial=moves.reduce(apply,home)
    if(isSolved(initial))throw Error(zh('cube.alreadySolved'))
    return {scramble:moves.join(' '),initial}
  }
  // 训练打乱，非比赛随机状态。去除连续同轴，宽转随机选到半阶。
  function generate(random=Math.random){
    const pick=values=>values[Math.floor(random()*values.length)]
    for(let attempt=0;attempt<12;attempt++){
      const list=[]
      let prev=-1
      for(let i=0;i<length;i++){
        const axis=pick([0,1,2].filter(a=>a!==prev))
        const width=1+Math.floor(random()*Math.floor(n/2))
        const face=faces[axis+(n===2||random()<.5?0:3)]
        list.push((width>2?width:'')+face+(width>1?'w':'')+pick(['',"'",'2']))
        prev=axis
      }
      const initial=list.reduce(apply,home)
      if(!isSolved(initial))return {scramble:list.join(' '),initial}
    }
    throw Error(zh('cube.cannotGenerate'))
  }
  return Object.freeze({order:n,home,generate,parse,apply,isSolved,render:(state,flat=false)=>cube(state,flat,n)})
}
