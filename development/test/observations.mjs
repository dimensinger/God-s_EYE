import * as c from '../src/adapters/puzzles/333/blind/bld-cube.js'
import {searchBlind} from '../src/adapters/puzzles/333/blind/bld-search.js'
import {Arena} from '../src/adapters/puzzles/333/vision/engine.js'
import {readFileSync} from 'node:fs'
export async function wasm(){
 const binary=readFileSync(process.env.GE_WASM||new URL('../assets/private/engine.wasm',import.meta.url))
 const {instance:{exports:w}}=await WebAssembly.instantiate(binary,{wasi_snapshot_preview1:{fd_close:()=>8,fd_seek:()=>8,fd_write:()=>8,proc_exit:()=>{throw Error('WASI')}}})
 w._initialize?.()
 return w
}
export function fixture(words,cfg=c.defaultScheme(),cut=null,hold=5,rng=9,missing=0,visible='URF',wrong=0){
 const seq=c.parseMoves(words)
 const inv=[...seq].reverse().map(c.invert).reduce(c.turn,c.identity)
 const initial=c.toPhysical(c.aligned(inv),c.basis(cfg))
 const expected=seq.slice(0,cut??seq.length)
 const x=c.walk(initial,expected.map((move,i)=>({move,ms:i*hold/30*1000})),cfg,true)
 const colors=c.basis(cfg).colors
 const rand=()=>((rng=(Math.imul(1664525,rng)+1013904223)>>>0)/4294967296)
 const signal=[]
 for(const [j,state] of x.states.entries()){
  const reps=!j?17:j===expected.length?11:hold
  for(let f=0;f<reps;f++){
   const v=new Float32Array(324)
   for(let i=0;i<54;i++){
     if(!visible.includes(c.faceOf(i))||rand()<missing)continue
     const value=c.FACES.indexOf(colors[Math.floor(state[i]/9)])
     const col=rand()<wrong?(value+Math.ceil(rand()*5))%6:value
     v[6*i+col]=.9
   }
   signal.push(v)
  }
 }
 return {cfg,initial,signal,expected,x}
}
export function search(w,{initial,signal},complete,hz=30){
 const n=signal.length
 const a=new Arena(w)
 try{
  const start=a.alloc(54),local=a.alloc(n*324*4),cam=a.alloc(n*14*4),events=a.alloc((2*n+3)*4),stat=a.alloc(32),checks=a.alloc(2*n*4)
  a.u8(start,54).set([...initial].map(x=>c.FACES.indexOf(x)))
  for(let i=0;i<n;i++){
    a.f32(local+4*324*i,324).set(signal[i])
    a.f32(cam+4*14*i,14).set([1,0,0,0,-1,0,0,0,1,24,0,0,0,10])
  }
  return searchBlind({w,a,start,local,cam,n,hz,events,stat,checks,fit:()=>{},deep:true,progress:()=>{},complete})
 }finally{a.free()}
}
