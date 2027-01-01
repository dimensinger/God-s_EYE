import {angle,apply,FRAMES,mul,transpose,I} from '../review/view-math.js'
import {NORMAL,dot} from '../review/model-state.js'

// 右、上、朝向镜头。锚点位于标准三分之四视角，引导图中的右面在画面右侧。
const yaw=.54,pitch=.43,cy=Math.cos(yaw),sy=Math.sin(yaw),cx=Math.cos(pitch),sx=Math.sin(pitch)
export const startingView=mul([1,0,0,0,cx,-sx,0,sx,cx],[cy,0,-sy,0,1,0,sy,0,cy])
const deg=180/Math.PI
const transforms=FRAMES.map(({rows})=>({rows,labels:NORMAL.map(n=>{
  const physical=apply(transpose(rows),n)
  return NORMAL.findIndex(q=>dot(q,physical)>.99)
})}))
const y=[0,0,-1,0,1,0,1,0,0],x=[1,0,0,0,0,1,0,-1,0]
export const turns=[I]
for(let i=0;i<8;i++)turns.push(mul(i<4?y:x,turns[i]))
const median=a=>a.sort((x,y)=>x-y)[a.length>>1]
const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])
const unit=p=>p.map(v=>v/Math.max(1,...p))
const describe=patches=>{
  const faces=[]
  for(let i=0;i<6;i++){
    const points=patches.filter(p=>p[0]===i)
    if(points.length<3)continue
    const rgb=[2,3,4].map(k=>median(points.map(p=>p[k])))
    const color=unit(rgb)
    const clean=points.filter(p=>dist(unit(p.slice(2,5)),color)<.24)
    if(clean.length>=3&&clean.length>=.65*points.length)faces.push({i,clean,color})
  }
  return faces
}

// 比较相邻帧的无名色块外观，辅助跨过正对镜头时的短暂缺面。
// 不读取分类概率，目标动作也不参与候选选择。
export function matchOrientation(sample,previous,known=[]){
  if(!sample)return null
  const faces=describe(sample.patches)
  if(!faces.length)return null
  let best=null
  for(const {rows,labels} of transforms){
    const rotation=mul(sample.rotation,rows)
    const delta=angle(rotation,previous)*deg
    let score=delta/65,shared=0,conflicts=0
    for(const {i,color} of faces){
      const prior=known[labels[i]]
      if(!prior){
        if(known.length)score+=known.some(c=>c&&dist(color,c)<.12)?1.9:.48
        continue
      }
      const d=dist(color,prior)
      if(d<.18)shared++
      if(d>.35)conflicts++
      score+=Math.min(3,Math.max(0,d-.10)*6)
    }
    if(!best||score<best.score)best={score,delta,rotation,labels,shared,conflicts,faces}
  }
  return best
}

function arc(home,step,rotation){
  const a=mul(transpose(home),mul(rotation,transpose(turns[step-1])))
  const horizontal=step<=4
  const along=horizontal?Math.atan2(a[6]-a[2],a[0]+a[8]):Math.atan2(a[5]-a[7],a[4]+a[8])
  const off=Math.acos(Math.min(1,Math.max(-1,a[horizontal?4:0])))
  return {progress:along*deg,off:off*deg,error:angle(a,horizontal?y:x)*deg}
}
export class TurnTracker{
  constructor(){
    this.history=[]
    this.known=[]
    this.step=0;this.hold=0;this.lastTime=-1
  }
  reject(reason,reset=false){
    this.hold=0
    if(reset)this.blocked=reason
    return {step:this.step,reason,reset}
  }
  update(sample,t){
    if(this.blocked)return this.reject(this.blocked,true)
    if(this.step===9)return {step:9,done:true}
    if(this.home&&t-this.lastTime>1.65)return this.reject('连续画面中断，无法确认面朝向。请回到白顶绿前重新开始。',true)
    const match=matchOrientation(sample,this.previous||startingView,this.known)
    if(!match)return this.reject('请保持魔方完整入镜，稍微倾斜，让相机看到两个以上的面。')
    const {delta,rotation,shared,conflicts,faces,labels}=match
    if(!this.home){
      const top=faces.find(f=>labels[f.i]===0),front=faces.find(f=>labels[f.i]===2)
      if(!top||!front||delta>32||front.clean.length<4)
        return this.reject('先让白色面朝上、绿色面朝镜头，像示范一样露出顶面。')
      // 只拒绝明显矛盾的起始摆放，不用色相为任一面分配编号。
      const [r,g,b]=front.color
      if(Math.min(...top.color)<.4||g<Math.max(r,b))
        return this.reject('起始握姿与画面不符，请检查白顶、绿前、红面在画面右侧。')
      if(this.hold&&delta>9)return this.reject('请保持起始姿势，等系统锁定。')
      if(!this.hold)this.holdAt=t
      if(++this.hold>=4&&t-this.holdAt>=.26){
        this.home=rotation;this.step=1;this.hold=0
      }
    }else{
      if(conflicts||!shared||delta>100||delta>38&&shared<2)
        return this.reject('暂时无法对齐，请减慢速度，保持整颗魔方在画面内。')
      const a=arc(this.home,this.step,rotation)
      if(a.off>32||a.progress< -21||a.progress>122)
        return this.reject('翻转方向或转轴不符，请保持上一步的握姿，跟随示范再试。')
      if(a.progress>=12&&a.progress<=77&&a.off<24)this.mid=true
      if(a.error<17&&this.mid&&delta<12&&faces.length>=2){
        if(!this.hold)this.holdAt=t
        if(++this.hold>=3&&t-this.holdAt>=.23){
          this.step++;this.mid=false;this.hold=0
        }
      }else this.hold=0
    }
    this.previous=rotation;this.lastTime=t
    const frame=[]
    for(const {i,clean,color} of faces){
      const c=labels[i]
      if(!this.known[c])this.known[c]=color
      for(const [,idx,r,g,b,v] of clean)frame.push([c,r,g,b,Math.max(0,Math.min(1,v))])
    }
    // 不让长时间停留覆盖早先翻出的色面。只保留色样，超过上限时均匀抽稀。
    if(this.history.length>=720)this.history=this.history.filter((_,i)=>i%2===0)
    this.history.push(frame)
    const done=this.step===9
    const reason=done?'八次翻转均已确认。':!this.step?'请在起始姿势停稳。':this.hold?'保持当前姿势，正在确认…':
      '跟着模型慢慢翻转整颗魔方，转到位后停一下，等下一步亮起。'
    return {step:this.step,reason,done,accepted:true}
  }
}
