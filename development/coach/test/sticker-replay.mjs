// Run from development with the local observation cache. Keep camera data,
// reviewed colours and the fixed baseline out of the distributed web app.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {LiveColours} from '../vision/lighting.mjs'
import {LiveTint} from '../vision/live-tint.mjs'
import {describe,rectify} from '../vision/evidence.mjs'

const [group='ten',folder='assets/coach/relative/sticker-tracks']=process.argv.slice(2)
assert(['ten','extra','smart'].includes(group))
const read=file=>JSON.parse(readFileSync(resolve(folder,file+'.json'),'utf8'))
const check=process.argv.includes('--verify')
const ten=group==='ten'?read('ten-scheduled'):null
const videos=ten?ten.out.per:read(group+'-manifest')
const tally=()=>({cells:0,baseline:0,correct:0,saved:0,wrong:0,rejected:0,swapsBefore:0,swapsAfter:0})
const tracking=tally(),combined=tally(),vsHistory=tally()
const swapped=(a,b)=>(a==='R'&&b==='L')||(a==='L'&&b==='R')
const label=v=>v.w>=.19&&Math.max(...v.p)>.425?describe(v.p).best:'-'
function score(total,reference,prior,next){
  total.cells++
  total.baseline+=+(prior===reference)
  total.correct+=+(next===reference)
  total.saved+=+(prior!==reference&&next===reference)
  if(prior===reference&&next!==reference)total[next==='-'?'rejected':'wrong']++
  total.swapsBefore+=+swapped(reference,prior)
  total.swapsAfter+=+swapped(reference,next)
}

function expected(id){
  const map=new Map()
  if(ten){
    for(const {id:key,t,i,truth,x,y,z} of ten.all){
      if(key!==id)continue
      if(!map.has(t))map.set(t,[])
      map.get(t).push([i,null,truth,x,y,z])
    }
  }else{
    for(const {t,live} of read(group+'-results/'+id).clips)if(live.length)map.set(t,live)
  }
  return map
}

// Recreate live input links, including points without a reliable sample.
// Geometry, network probabilities and colour calibration are fixed.
function infer(row,tracker,tint,ref){
  if(!row.items){tracker.clear();return []}
  const points=row.raw.map(p=>({...p}))
  const index=new Map(points.map(p=>[p.i,p]))
  const items=row.items.map(v=>{
    const point=index.get(v.i)
    return {...v,p:point.p,point}
  })
  const frame={...row.result,points}
  tracker.apply(items,frame.t)
  const first=rectify(frame,ref)
  const last=tint.apply(frame,ref,first.slice())
  return first.map((p,k)=>[p.i,label(p),label(last[k])])
}

let frames=0,scoredFrames=0,scoredClips=0
for(const {id} of videos){
  assert(/^[a-zA-Z0-9_.-]+$/.test(id))
  const {array,relative,warm,until}=read((ten?'ten-refs/':'refs/')+id)
  const ref=array?Object.assign(array,{relative,warm}):undefined
  // The frozen replay stores both variants from the previous release.
  // Where only light separates the colours, the result must match y
  // (tracking plus calibration). Else keep the previous history vote z.
  const lightOnly=ref?.relative?.light===true && ref.relative.hue===false
  const tracker=new LiveColours(),tint=new LiveTint()
  const refRows=expected(id)
  if(refRows.size)scoredClips++
  let last=-Infinity
  for(const row of read(group+'-video/'+id).frames){
    const t=row.result.t
    assert(t>last)
    last=t
    frames++
    if(until!=null&&t<=until)continue
    const observed=infer(row,tracker,tint,ref)
    const answer=refRows.get(t)
    if(!answer)continue
    assert.equal(observed.length,answer.length)
    for(const [k,[i,local,both]] of observed.entries()){
      const [j,,truth,baseline,y,z]=answer[k]
      assert.equal(i,j)
      if(check){
        assert.equal(local,y,`${id} at ${t}, slot ${i} (tracking)`)
        assert.equal(both,lightOnly?y:z,`${id} at ${t}, slot ${i} (combined)`)
      }
      score(tracking,truth,baseline,local)
      score(combined,truth,baseline,both)
      score(vsHistory,truth,z,both)
    }
    scoredFrames++
    refRows.delete(t)
  }
  assert.equal(refRows.size,0,id)
}
for(const t of [tracking,combined,vsHistory])assert.equal(t.correct-t.baseline,t.saved-t.wrong-t.rejected)
console.log({group,videos:videos.length,frames,scoredClips,scoredFrames,tracking,combined,vsHistory})
