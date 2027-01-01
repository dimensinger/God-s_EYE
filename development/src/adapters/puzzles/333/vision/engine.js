// 内核始终离线。只开放 WASI 运行时需要的最小错误处理，不映射文件或套接字。
import {checkStop} from './stop.js'
import {searchBlind} from '../blind/bld-search.js'
import {estimatePose} from './view-evidence.js'
const perFrame = 48 * 22
const plane = 7 * 48 * 48
const moves = ['.', ...Array.from('URFDLB', face => [face, face + '2', face + "'"]).flat()]
const profiles = {
  sharp: { rotate:3.2, ms:7, width:384, cost:1.14, half:.31, variants:7, cent:1.36, variant:.48,
    phase:1.82, drift:1.1, tempo:.06, bridge:24, hand:1.2, exit:5.8, sep:.052,
    motion:.21, still:.09, look:.67, jump:3 },
  steady: { cost: 5.45, half: 1.25, look: 1.65, variants: 6, variant: .55, cent: 2.25, trim: 1, jump: 0 },
  long: { width: 64, cost: 4.85, half: 1, look: 1.65, motion: .66, still: .62, trim: 1, jump: 0 },
  normal: { cost: 3.1, half: .75, look: 1.35 },
  fast: { rotate: 2.5, width: 144, cost: 2.35, half: .5, sep: .057, look: .8, variants: 3, variant: .54,
    cent: 1.7, exit: 7.3, motion: .43, still: .23 },
  continuous: { width: 72, variants: 4, exit: 5 },
  rapid: { rotate: 2.4, width: 144, cost: 1.42, half: .42, sep: .05, look: .64, variants: 3,
    variant: .52, cent: 1.6, exit: 6, motion: .3, still: .16 },
  full: { rotate: 4.3, width: 112, cost: 4.05, half: .9, sep: .056, look: 1.45, variants: 4,
    variant: .76, cent: 2, exit: 6, stride: 1, motion: .6, still: .22 },
  near: { rotate: 3.75, ms: 25, width: 176, cost: 2.32, half: .72, look: 1.12, sep: .057,
    variant: .48, cent: 1.55, exit: 6, motion: .42, still: .23, phase: 1.5, drift: .5,
    hand: .7, tempo: .13, bridge: 10 },
  sprint: { rotate: 1.45, ms: 13, width: 296, cost: 1.1, half: .29, sep: .057, look: .76,
    variants: 8, variant: .39, cent: 1.04, jump: 3, exit: 6.1, motion: .42, still: .23,
    phase: 1.3, drift: .17, hand: .62, tempo: .1, bridge: 18 }
}
const pack = ({width=96,cost=3.7,half=1.1,sep=.077,look=1,variant=.56,cent=1.58,variants=5,
  jump=4,exit=6.5,phase=0,drift=0,hand=0,tempo=0,bridge=0,trim=2,stride=0,motion=0,still=0}) =>
  [width,0,cost,half,sep,look,.05,1,variant,cent,variants,jump,exit,.83,
    phase,drift,hand,tempo,-1,0,bridge,0,7,trim,stride,motion,still]

function plan([speed, mass, missing], hz) {
  if (speed > .68 && missing < .15) return ['steady','long','normal','continuous','full']
  if (hz < 45 && (speed < .3 || mass < 10)) return ['fast','rapid','normal','continuous','long']
  return ['normal','fast','continuous','full','steady']
}

export class Arena {
  constructor(wasm) { this.wasm = wasm; this.blocks = [] }
  get buffer() { return this.wasm.memory.buffer }
  alloc(bytes) {
    const p = this.wasm.malloc(bytes)
    if (!p) throw Error('内存不足，请缩短片段后重试')
    this.blocks.push(p)
    return p
  }
  u8(p,n) { return new Uint8Array(this.buffer,p,n) }
  f32(p,n) { return new Float32Array(this.buffer,p,n) }
  i32(p,n) { return new Int32Array(this.buffer,p,n) }
  free() {
    for (const p of this.blocks) this.wasm.free(p)
    this.blocks.length = 0
  }
}

export class Engine {
  async start(assets) {
    const mod = await WebAssembly.compile(await assets.bytes('engine.wasm'))
    const io = {
      proc_exit(code) { throw Error('解算内核提前退出 · ' + code) },
      fd_close: () => 8, fd_seek: () => 8, fd_write: () => 8
    }
    for (const item of WebAssembly.Module.imports(mod)) {
      if (item.module !== 'wasi_snapshot_preview1' || !(item.name in io))
        throw Error('未授权的解算模块接口 · ' + item.name)
    }
    this.w = (await WebAssembly.instantiate(mod,{wasi_snapshot_preview1:io})).exports
    this.w._initialize?.()
    const a = this.a = new Arena(this.w)
    const temp = new Arena(this.w)
    const bank = await assets.bytes('bank.dat')
    const addr = temp.alloc(bank.length)
    temp.u8(addr,bank.length).set(bank)
    if (this.w.load_bank(addr,bank.length) !== 10080) throw Error('末层公式表格式有误')
    temp.free()
    this.p = a.alloc(29*2304*4)
    this.rgba = a.alloc(192*192*4)
    this.matrix = a.alloc(perFrame*4)
    this.tiles = a.alloc(48*3)
    this.surface = a.alloc(plane)
    this.current = a.alloc(720*720*3)
    this.previous = a.alloc(720*720*3)
    this.box = a.alloc(9*6*4)
    this.movement = a.alloc(9*2*4)
    this.samples = a.alloc(54*6*4)
  }
  locations(bgr, old, w, h, focus) {
    const a = this.a, m = this.w
    if (w > 720 || h > 720 || w % 4 || h % 4 || w*h*3 !== bgr.length) throw Error('定位图尺寸有误')
    a.u8(this.current,bgr.length).set(bgr)
    const prev = old?.length===bgr.length ? this.previous : 0
    if (prev) a.u8(prev,bgr.length).set(old)
    const n = focus ? m.scout(this.current,prev,w,h,9,this.box,0) :
      m.locate(this.current,prev,w,h,7,this.box)
    if (n < 0 || n > 9) throw Error('定位失败')
    if (!focus && prev && n) m.box_dynamics(this.current,prev,w,h,n,this.box,this.movement)
    const out = []
    for (let i=0;i<n;++i) {
      const step = focus?6:4
      const q=Array.from(a.f32(this.box+i*step*4,step))
      if (!(q[2]>0) || !q.every(Number.isFinite)) continue
      if (focus) { q[3]*=2.6; q[4]*=.4 }
      else {
        const [movement,coverage]=prev?a.f32(this.movement+i*8,2):[0,0]
        q[3]*=(.48+Math.min(1.55,Math.max(0,movement*2.45)))*(.78+Math.min(.42,Math.max(0,coverage)))
        q.push(movement,coverage)
      }
      out.push(q)
    }
    return out
  }
  unpack(pred, frame) {
    const a = this.a
    a.f32(this.p,29*2304).set(pred)
    a.u8(this.rgba,192*192*4).set(frame)
    const count=this.w.unpack_grid(this.p,this.rgba,this.matrix,this.tiles,this.surface)
    if (count<0) throw Error('格心数据异常')
    return {
      matrix:a.f32(this.matrix,perFrame).slice(0,count*22),
      tiles:a.u8(this.tiles,count*3).slice(),
      surface:a.u8(this.surface,plane).slice()
    }
  }
  // 仅取无色刚体拟合。屏蔽颜色通道，禁用片内判色和稠密颜色融合。
  calibrationCamera(row) {
    if(row.matrix.length<6*22)return null
    const a=this.a,w=this.w
    if(!this.calibCam)this.calibCam=a.alloc(14*4)
    const m=a.f32(this.matrix,perFrame)
    m.fill(0);m.set(row.matrix)
    for(let k=0;k<row.matrix.length;k+=22)m.fill(1/6,k+3,k+9)
    a.u8(this.tiles,144).fill(0)
    if(w.fit_clip(this.matrix,this.tiles,0,1,12,0,0,0,this.calibCam,this.samples))return null
    const cam=a.f32(this.calibCam,14)
    return cam[13]>=4.5?Array.from(cam):null
  }
  grid(row) {
    if(row.matrix.length<6*22)return null
    const a=this.a, data=a.f32(this.matrix,perFrame)
    data.fill(0);data.set(row.matrix)
    a.u8(this.tiles,row.tiles.length).set(row.tiles)
    if(this.w.project_grid(this.matrix,this.tiles,this.samples)<6)return null
    return a.f32(this.samples,54*6).slice()
  }
  // 输入结构是单段匿名观测、采样率和初态。计时、文件名和历史成绩不能进入搜索。
  solve(rows, hz, initial, progress, deep, colorRetry=false, blind=null, poseOnly=false) {
    const n=rows.length
    if (n<4 || n>7200 || !Number.isFinite(hz)||hz<5||hz>125) throw Error('画面过短、过长或帧率异常')
    if (!/^[URFDLB]{54}$/.test(initial)) throw Error('初态格式有误')
    const valid = rows.filter(r=>r.matrix.length>=66).length
    if (valid<4) return { ok:false, reason:'没有持续识别到魔方',attempts:[] }
    const a=new Arena(this.w), w=this.w
    try {
      const start=a.alloc(54), mat=a.alloc(n*perFrame*4),tiles=a.alloc(n*144),surf=a.alloc(n*plane)
      const cam=a.alloc(n*14*4), local=a.alloc(n*324*4), world=a.alloc(n*324*4)
      const events=a.alloc((n*2+3)*4), param=a.alloc(27*4), stat=a.alloc(8*4), checks=a.alloc(n*3*4)
      a.u8(start,54).set(Array.from(initial,face=>'URFDLB'.indexOf(face)))
      const matrix=a.f32(mat,n*perFrame),patches=a.u8(tiles,n*144),surface=a.u8(surf,n*plane)
      matrix.fill(0);patches.fill(0)
      for (let i=0;i<n;i++){
        const row=rows[i]
        matrix.set(row.matrix,i*perFrame)
        patches.set(row.tiles,i*144)
        surface.set(row.surface,i*plane)
      }
      let fitted, penalty, mirror, raw
      const fit=ms=>{
        if (ms!==fitted) {
          const alpha=colorRetry ? .68 : .56,dense=colorRetry ? .42 : .4
          if(deep&&!blind&&!colorRetry&&!poseOnly&&w.prepare_clip&&w.smooth_clip){
            if(!raw){
              raw=a.alloc(n*14*4)
              if(w.prepare_clip(mat,tiles,n,hz,alpha,raw))throw Error('无法估计相机姿态')
            }
            if(w.smooth_clip(mat,surf,raw,n,hz,dense,ms,cam,local))throw Error('无法估计相机姿态')
          }else if(w.fit_clip(mat,tiles,surf,n,hz,alpha,dense,ms,cam,local))throw Error('无法估计相机姿态')
          fitted=ms;penalty=null
        }
      }
      const prepare=(ms,rotate)=>{
        fit(ms)
        if(rotate!==penalty) {
          mirror=w.orient_clip(start,cam,local,n,hz,rotate,world,stat)
          if(mirror<0) throw Error('无法确定魔方朝向')
          penalty=rotate
        }
      }
      // 只在路径已选定时读取该次拟合的格网和相机。附加结果不可改变搜索或失败判定。
      const sample=(events,mirror)=>{
        const t=performance.now()
        try {
          const poses=estimatePose(initial,events,a.f32(cam,n*14),a.f32(local,n*324),n,hz,mirror)
          return {poses,poseMs:performance.now()-t}
        }catch{return {poseIssue:true}}
      }
      progress('几何拟合')
      // 旧录像可单独重提姿态。这个分支不调用手序搜索，也不接收历史手序。
      if(poseOnly){
        prepare(18,4)
        return {cam:a.f32(cam,n*14).slice(),local:a.f32(local,n*324).slice(),mirror:!!mirror}
      }
      if(blind){
        const {mark,times,gate}=blind
        // 仅单帧格网缺失时复核。取景平滑和格心投票不使用打乱或搜索终点。
        if(gate.status==='assumed'&&gate.conflicts===0&&gate.frames<3){
          fit(24)
          const votes=a.f32(local,n*324)
          const ids=times.slice(0,n).map((_,i)=>i)
          const second=checkStop(times.slice(0,n),ids,i=>votes.subarray(324*i,324*(i+1)),mark)
          if(second.status==='match'&&!second.partial&&second.seen>=12&&second.frames>=3)
            Object.assign(gate,second,{smoothed:true})
        }
        return searchBlind({w,a,start,cam,local,n,hz,events,stat,checks,fit,deep,progress,sample,complete:gate.status!=='unsolved'})
      }
      if(colorRetry)prepare(profiles.sharp.ms,profiles.sharp.rotate)
      else prepare(24,5)
      const summary=Array.from(a.f32(stat,5)), attempts=[]
      if(w.frame_match(start,local,n,checks))throw Error('初态核对失败')
      const support=a.f32(checks,n*3).slice()
      const list=colorRetry?['sharp']:plan(summary,hz).slice(0,deep?5:3)
      if(deep&&!colorRetry)list.push(hz>44?'near':'sprint',hz>44?'sprint':'near')
      for (const name of list){
        const profile=profiles[name]
        progress('搜索手序', attempts.length+1, list.length)
        const time=performance.now()
        prepare(profile.ms??24,profile.rotate??5)
        a.f32(param,27).set(pack(profile));a.f32(stat,8).fill(0)
        const kind=w.search_clip(start,world,n,hz,param,events,stat)
        if (kind<0) throw Error('搜索参数有误')
        const q=a.i32(events,2*n+3)
        attempts.push({name,ms:performance.now()-time,count:q[0],kind})
        if (kind>0){
          const computed=[], s=a.f32(stat,8)
          for(let j=0;j<q[0];j++){
            computed.push({ frame:q[2*j+1],move:moves[q[2*j+2]],inferred:kind===4&&j>=s[4]+s[5] })
          }
          return {ok:true,events:computed,method:['','前向','双向相遇','短缺口','末层匹配'][kind],
            mirror:!!mirror,attempts,support,summary,...sample(computed,!!mirror)}
        }
      }
      return {ok:false,reason:'未找到能复原的完整手序',attempts,support,summary}
    } finally { a.free() }
  }
}
