// Work on a short window for the *current* countdown only. All positions are
// normalised coordinates in the original video, with no digital mirroring.
import {FACES,names} from '../cube.mjs'
import {calibrated,describe,warmPair,warmHue} from './evidence.mjs'
import {rotateFace} from './face-order.mjs'
import {preferred} from './lighting.mjs'
import {exposure,relativePalette,relativeScore,relativeVote} from './relative.mjs'
import {reviewedLights} from './multi-light.mjs'

const median=a=>a.sort((a,b)=>a-b)[a.length>>1]
const colour=cell=>describe(cell.p).best
const codeOf=cells=>cells.map(colour).join('')
const gap=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1])
const feature=rgb=>{
  const l=Math.max(...rgb)
  return [...rgb.map(x=>x/Math.max(32,l)),l/480]
}
function similar(a,b){
  const fa=feature(a),fb=feature(b)
  return Math.hypot(...fa.slice(0,3).map((x,i)=>x-fb[i]))<.19
}

// A centre logo can have an entirely different colour to its sticker. Where
// the outside ring is decisive, let that evidence temper the centre model.
export function centreVote(p,rgb){
  if(Math.max(...rgb)<65)return p
  const v=feature(rgb)
  const anchors=[[1,1,.97],[1,.1,.13],[.1,1,.34],[1,.93,.09],[1,.48,.08],[.1,.43,1]]
  const d=anchors.map(a=>Math.hypot(...a.map((t,i)=>t-v[i])))
  const [a,b]=d.slice().sort((x,y)=>x-y)
  if(a>.38||b-a<.16)return p
  const w=Math.min(.68,(b-a)*1.9)
  return p.map((q,i)=>q*(1-w)+Number(i===d.indexOf(a))*w)
}

export function duplicate(shot,older){
  const a=shot.cells,b=older.cells
  const ca=codeOf(a),cb=codeOf(b)
  const sameCentre=similar(a[4].rgb,b[4].rgb)
  if(ca[4]!==cb[4]&&!sameCentre)return false
  for(let i=0;i<4;i++){
    const rotated=rotateFace('012345678',i)
    let same=0,near=0
    for(let j=0;j<9;j++){
      if(ca[j]===cb[rotated[j]])same++
      if(similar(a[j].rgb,b[rotated[j]].rgb))near++
    }
    if(near>=8||same>=8&&(sameCentre||near>=6)||same>=7&&near>=6&&sameCentre)return true
  }
  return false
}

// Both the live badge and the shutter use the same short, stable observation.
function combine(rows,i){
  const items=preferred(rows.map(f=>f.cells[i]))
  const p=Array(6).fill(0)
  for(const c of items)for(let k=0;k<6;k++)p[k]+=c.p[k]*Math.max(.15,c.w)*(c.keep??1)
  const sum=p.reduce((a,b)=>a+b,0)
  const clean=items.filter(c=>c.keep==null||c.keep>=.55)
  const rgb=[0,1,2].map(k=>median(clean.map(c=>c.rgb[k])))
  const evidence=p.map(v=>v/(sum||1))
  // Keep independent colour samples for calibration without retaining frames.
  const samples=clean.map(({p,w,rgb})=>({p,w,rgb}))
  return {rgb,p:i===4?centreVote(evidence,rgb):evidence,samples}
}

function centreOf(cell){
  const {best,conf}=describe(cell.p)
  return conf>.4?best:null
}

function warmReference(shots,more=[]){
  const cells=shots.flatMap(s=>s.cells).concat(more)
  return warmPair(cells.filter(c=>c.samples?.length>1).map(c=>c.samples))
}
function readCentre(cells,previous){
  const c=cells[4]
  if(c.p[1]+c.p[4]<=.6)return centreOf(c)
  const refs=Array(6).fill(null)
  refs.warm=warmReference(previous,cells)
  const p=calibrated(c.p,c.rgb,refs)
  return centreOf({p})??(p[1]+p[4]>=.72?(p[1]>=p[4]?'R':'L'):null)
}

// Shared by capture and the offline colour-only evaluation on aligned grids.
export function readShot(rows,best,previous=[]){
  const cells=best.cells.map((cell,i)=>({...combine(rows,i),w:cell.w}))
  const slot=readCentre(cells,previous.filter(Boolean))
  const colors=cells.map((c,i)=>i===4?slot||'-':colour(c)).join('')
  return {cells,slot,photo:best.photo,colors,confirmed:false}
}

// A colour collision does not establish that two photographs show the same
// face. Match the whole pattern first, accounting for quarter turns and any
// prior manual correction of the centre.
export function inspectFace(face,centre,previous,expected){
  if(!centre)return {error:'没看清中心色，请露出中心并保持不动'}
  const same=previous.find(s=>s&&duplicate(face,s))
  if(same){
    const label=same.colors?.[4]
    return {repeat:true,conflict:same,error:label?names[label]+'色中心已拍过，请换一面':'这一面重复了，请换一面'}
  }
  const conflict=previous.find(s=>s?.colors?.[4]===centre)
  if(conflict)return {conflict}
  if(expected&&centre!==expected)return {error:'请展示'+names[expected]+'色中心的那一面'}
  return {}
}

export function setCentre(shot,f){
  if(shot.colors[4]!==f)shot.confirmed=false
  shot.slot=f
  delete shot.provisional
  ;(shot.edits??={})[4]=f
  shot.colors=shot.colors.slice(0,4)+f+shot.colors.slice(5)
}

// Reserve the free warm slot without promoting a provisional choice to a
// human edit. The previous photo stays intact. A real repeat still goes
// through the existing comparison dialog, as do non-warm conflicts.
export function reserveWarm(shot,verdict,previous){
  const prior=verdict.conflict
  if(!shot||!prior||verdict.repeat||verdict.error)return false
  const partner={R:'L',L:'R'}[shot.slot]
  if(!partner||prior.colors[4]!==shot.slot||previous.some(s=>s?.colors[4]===partner))return false
  if(prior.edits?.[4]==null)prior.provisional=true
  shot.provisional=true
  shot.slot=partner
  shot.colors=shot.colors.slice(0,4)+partner+shot.colors.slice(5)
  return true
}

function reconcileCentres(shots,ref){
  const pair=shots.filter(s=>s.colors[4]==='R'||s.colors[4]==='L')
  if(pair.length!==2||pair.some(s=>s.checked||s.confirmed))return
  const fixed=pair.find(s=>s.edits?.[4]!=null)
  if(fixed&&pair[0].colors[4]!==pair[1].colors[4]){
    for(const s of pair)delete s.provisional
    return
  }
  if(fixed)return
  const score=pair.map(s=>relativeScore(s.cells[4],ref,ref?exposure(s.cells,ref.levels):0))
  const certain=score.every(v=>v!=null)&&Math.min(...score)<-.12&&Math.max(...score)>.12
  if(!certain&&!pair.some(s=>s.provisional))return
  for(const [i,s] of pair.entries()){
    const f=certain?(score[i]>0?'L':'R'):'-'
    if(certain){s.slot=f;delete s.provisional}
    // A question mark is resolved at the ordinary review step. Do not
    // force two nearly identical centres into a guessed assignment.
    s.colors=s.colors.slice(0,4)+f+s.colors.slice(5)
  }
}

// Both identities must remain distinct and unoccupied. Only an explicit
// choice can move an earlier shot; retaking a face never changes another.
export function resolvePair(prior,current,free,side,f,replacing=false){
  if(!free.includes(f)||!['prior','current'].includes(side))return false
  if(replacing&&side==='prior')return false
  const kept=prior.colors[4]
  if(!FACES.includes(kept)||f===kept)return false
  if(side==='prior')setCentre(prior,f)
  setCentre(current,side==='current'?f:kept)
  return true
}

function steady(a,b){
  const span=gap(a.grid[0],a.grid[15])
  if([0,3,12,15].some(i=>gap(a.grid[i],b.grid[i])>.093*span))return false
  const aligned=a.cells.filter((c,i)=>colour(c)===colour(b.cells[i])||similar(c.rgb,b.cells[i].rgb))
  return aligned.length>=7
}
export class FaceBurst{
  recent=[]
  lightingRows=[]
  note='请把魔方的一面朝向镜头'
  constructor(slowCamera=false){
    // Still compare two distinct, geometrically steady observations. The
    // timestamp refers to exposure, never to the time inference completed.
    this.gapMs=slowCamera?1050:460
    this.waitMs=slowCamera?1350:320
  }
  add(face,now){
    const last=this.recent.at(-1)
    if(last&&now<=last.time)return
    if(!face||face.reason){
      this.note=face?.reason||'没有看清魔方，请靠近镜头'
      this.recent=[]
      this.lightingRows=[]
      return
    }
    if(last&&(now-last.time>this.gapMs||!steady(last,face))){
      this.recent=[];this.lightingRows=[]
    }
    // Keep light samples across the countdown, without keeping extra photos.
    // A new scan, a gap or a different face discards the previous sequence.
    if(!this.lightingRows.length||now-this.lightingRows.at(-1).time>=110){
      const cells=face.cells.map(({rgb,p,w,glare})=>({rgb,p,w,glare}))
      this.lightingRows.push({time:now,normal:face.normal,cells})
      this.lightingRows=this.lightingRows.filter(o=>now-o.time<=5000).slice(-40)
    }
    this.recent.push({...face,time:now})
    this.recent=this.recent.filter(v=>now-v.time<=Math.max(820,this.gapMs)).slice(-8)
    this.note='请稳住这一面'
  }
  get ready(){
    return this.recent.length>=2&&this.recent.at(-1).time-this.recent[0].time>=75
  }
  needsLastFrame(deadline,pending,now){
    if(now<deadline||now-deadline>=this.waitMs||pending==null||pending>deadline||deadline-pending>=440)return false
    return !this.ready||deadline-this.recent.at(-1).time>310||!this.recent.some(f=>f.photo)
  }
  get steadyRows(){
    const last=this.recent.at(-1)
    return this.recent.filter(f=>steady(last,f))
  }
  get centre(){
    return this.preview([])
  }
  preview(previous){
    if(!this.ready)return null
    const rows=this.steadyRows
    return readCentre(rows[0].cells.map((_,i)=>combine(rows,i)),previous)
  }
  finish(now,previous,expected){
    const last=this.recent.at(-1)
    if(!this.ready||now-last.time>440)return {error:last&&now-last.time>440?'画面更新太慢，请保持魔方不动':this.note}
    const rows=this.steadyRows
    const best=rows.filter(f=>f.photo).sort((a,b)=>b.quality-a.quality)[0]
    if(!best||rows.length<2||last.time-rows[0].time<75)return {error:'请保持不动，等镜头对焦'}
    const shot=readShot(rows,best,previous)
    shot.lightingRows=this.lightingRows.filter(row=>row.cells.filter((v,i)=>
      colour(v)===colour(best.cells[i])||similar(v.rgb,best.cells[i].rgb)).length>=7)
    if(best.captureId!=null)shot.captureId=best.captureId
    const verdict=inspectFace(shot,shot.slot,previous,expected)
    if(verdict.conflict)return {...verdict,candidate:shot}
    if(verdict.error)return verdict
    return {shot}
  }
}

// Derive the live colour reference only from recorded samples. A correction
// changes the user's nine colours, never the pixels and never another photo.
export function faceReference(shots,relative=true){
  const refs=Array(6).fill(null)
  const centersWarm={}
  const centers=shots.map(s=>s.colors[4])
  for(const shot of shots){
    const c=shot.colors[4],index=FACES.indexOf(c)
    if(centers.indexOf(c)!==centers.lastIndexOf(c)||index<0)continue
    const rgb=shot.cells[4].rgb
    if(Math.max(...rgb)>=42)refs[index]=feature(rgb)
    if(shot.slot&&('RL'.includes(c)))centersWarm[c]=warmHue(rgb)
  }
  refs.warm=warmReference(shots)
  // A matched red/orange pair of centres also gives us a local reference
  // when too few other warm stickers survived glare or low exposure.
  if(!refs.warm&&centersWarm.R!=null&&centersWarm.L!=null&&centersWarm.L-centersWarm.R>=.16)
    refs.warm=[centersWarm.R,centersWarm.L]
  // On entering live practice, learn from the colours the user has actually
  // approved, including non-centres, instead of another vote of the network.
  const observed={R:[],L:[]}
  for(const shot of shots)for(let i=0;i<9;i++){
    const f=shot.colors[i]
    if(!observed[f]||!(shot.confirmed||shot.edits?.[i]===f))continue
    const x=warmHue(shot.cells[i].rgb)
    if(x!=null)observed[f].push(x)
  }
  if(observed.R.length&&observed.L.length){
    const a=median(observed.R),b=median(observed.L)
    if(b-a>=.12)refs.warm=[a,b]
  }
  if(relative&&shots.length===6&&shots.every(s=>s.confirmed)){
    refs.relative=relativePalette(shots)
    refs.lighting=reviewedLights(shots,refs.relative)
  }
  return refs
}

export function classifyBatch(shots,relative=true){
  const palette=faceReference(shots,false)
  const ref=relative?relativePalette(shots):null
  if(relative&&shots.length===6)reconcileCentres(shots,ref)
  for(const shot of shots){
    if(shot.checked||shot.confirmed)continue
    const shift=ref?exposure(shot.cells,ref.levels):0
    shot.colors=shot.cells.map((q,i)=>{
      if(shot.edits?.[i]!=null)return shot.edits[i]
      if(i===4&&shot.slot)return shot.colors[4]
      const p=i===4?q.p:relativeVote(calibrated(q.p,q.rgb,palette),q,ref,shift)
      const {best,conf}=describe(p)
      return conf>.4?best:'-'
    }).join('')
    shot.checked=true
  }
}

// Keep manual corrections even if the user compares all three readings.
export function chooseReading(shot,mode){
  const source=mode==='coach'?shot.coach:shot.legacy[mode].map(v=>v.colour).join('')
  // The reader may abstain on the centre or mistake its logo for a sticker.
  const colors=Array.from(source,(v,i)=>shot.edits?.[i]??(i===4?shot.slot??v:v)).join('')
  if(colors!==shot.colors)shot.confirmed=false
  shot.mode=mode
  shot.colors=colors
}
