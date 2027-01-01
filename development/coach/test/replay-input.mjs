// Causal input shared by offline camera replays. No move data enters this file.
import {LiveColours} from '../vision/lighting.mjs'
import {readShot,faceReference} from '../vision/face-burst.mjs'
import {warmPair,Palette,frames as views,describe} from '../vision/evidence.mjs'

const fold=c=>c==='R'||c==='L'?'*':c
function prepareRows(records){
 return records.map(({t,roi,r,items,raw})=>{
   if(!items)return {frame:{t,roi,r}}
   const points=raw.map(q=>({...q})),index=[]
   for(const c of points)index[c.i]=c
   const samples=items.map(c=>({...c,p:index[c.i].p,point:index[c.i]}))
   return {frame:{t,roi,r,points},samples}
 })
}
function applyHistory(rows){
 const history=new LiveColours()
 for(const {frame,samples} of rows){
   if(!samples)history.clear()
   else history.apply(samples,frame.t)
 }
}
// Legacy clips have no separate six-photo capture. Accept only a currently
// visible, static prefix consistent with the initial facelets. Collapse R/O
// *before* alignment. A moved row cannot be mapped back to an original ID.
// A reference created at time t can be used only from the next observation.
class Opening{
 constructor(initial){
   this.initial=initial
   this.groups=Array.from({length:54},()=>[])
   this.streak=0;this.valid=0;this.checked=0;this.last=-Infinity
   this.palette=new Palette()
 }
 make(t){
   this.last=t
   const seen=this.groups.reduce((s,g)=>s+!!g.length,0)
   this.seen=seen
   if(seen===54){
     const shots=[]
     for(let i=0;i<54;i+=9){
       const slots=this.groups.slice(i,i+9).map(c=>c.slice().sort((a,b)=>b.w-a.w))
       const n=Math.min(8,...slots.map(c=>c.length))
       const rows=Array.from({length:n},(_,k)=>({cells:slots.map(c=>c[k])}))
       const shot=readShot(rows,rows[0],shots)
       for(let k=0;k<9;k++)shot.cells[k].samples=slots[k].filter(c=>!c.borrowed)
       shots.push({...shot,confirmed:true,slot:this.initial[i+4],colors:this.initial.slice(i,i+9)})
     }
     this.ref=faceReference(shots)
     this.complete??=t
   }else{
     const ref=this.palette.refs
     ref.warm=warmPair(this.groups)
     if(ref.warm||ref.every(Boolean))this.ref=ref
   }
 }
 accept(f,items){
   if(this.done)return
   const t=f.t
   if(t>12||this.complete!=null&&t-this.complete>1.3){
     if(this.valid&&this.last<t)this.make(t)
     this.done=t;return
   }
   if(!f.r||!f.points||f.points.length<8)return
   const clear=f.points.filter(c=>c.w>=.35&&c.d<=.18&&Math.max(...c.p)>.65)
   if(clear.length<8)return
   const evidence=clear.map(c=>[c.i,fold(describe(c.p).best)])
   let winner,score=-1,next=-1
   for(const {ids} of views){
     let hits=0
     for(const [i,label] of evidence)hits+=fold(this.initial[ids[i]])===label
     if(hits>score){winner=ids;next=score;score=hits}
     else if(hits>next)next=hits
   }
   this.checked++
   if(score<evidence.length*.82){
     if(++this.streak>=3){
       if(this.valid)this.make(t)
       this.done=t
     }
     return
   }
   if(score<.90*evidence.length||score-next<2)return
   this.streak=0;this.valid++
   const map=new Map(items.map(c=>[c.i,c]))
   for(const pt of f.points){
     if(!pt.rgb||pt.w<.30||pt.d>.18||pt.borrowed)continue
     const id=winner[pt.i],g=this.groups[id]
     if(g.length&&t-g.at(-1).t<.055)continue
     if(id%9===4)this.palette.include(pt,Math.floor(id/9))
     const c=map.get(pt.i)
     g.push({...pt,t,n:c?.n,glare:c?.glare})
     if(g.length>40)g.shift()
   }
   if(t-this.last>.45)this.make(t)
 }
 summary(){
   return {checked:this.checked,visible:this.seen||0,accepted:this.valid,completed:this.complete??null,stop:this.done??null,warm:!!this.ref?.warm,relative:!!this.ref?.relative,bank:this.ref?.lighting?.map(g=>g.length)}
 }
}
export function input(records,initial){
 const rows=prepareRows(records)
 applyHistory(rows)
 const open=new Opening(initial)
 for(const row of rows){
   row.ref=open.ref
   open.accept(row.frame,row.samples)
 }
 return {rows,opening:open.summary()}
}
