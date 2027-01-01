import {EncodedPacketSink,VideoSample} from 'mediabunny'

// Only compressed packets and an output frame cross this boundary. FFmpeg has
// no filesystem, environment strings, network or system clock in the worker.
const bad=()=>8,unsupported=()=>52
const io={fd_close:bad,fd_fdstat_get:bad,fd_fdstat_set_flags:bad,fd_prestat_get:bad,
  fd_prestat_dir_name:bad,fd_read:bad,fd_seek:bad,fd_write:bad,path_open:bad,
  clock_time_get:unsupported,environ_get:unsupported,environ_sizes_get:unsupported,
  proc_exit:()=>{throw Error('内置解码器已退出')}}
const modules=new WeakMap()
async function instance(assets,key){
  let cache=modules.get(assets)
  if(!cache)modules.set(assets,cache=new Map())
  let mod=cache.get(key)
  if(!mod){
    mod=await WebAssembly.compile(await assets.bytes(key+'.wasm'))
    for(const item of WebAssembly.Module.imports(mod)){
      if(item.module!=='wasi_snapshot_preview1'||item.kind!=='function'||!Object.hasOwn(io,item.name))
        throw Error('本地解码组件请求了未知接口')
    }
    cache.set(key,mod)
  }
  // The FFmpeg logger may query the environment on a malformed packet. Supply
  // a valid, empty WASI environment instead of terminating the decoder.
  const empty=(...pointers)=>{
    const view=new DataView(dec.memory.buffer)
    for(const p of pointers)view.setUint32(p,0,true)
    return 0
  }
  const dec=(await WebAssembly.instantiate(mod,{wasi_snapshot_preview1:{...io,
    environ_sizes_get:empty,environ_get:empty}})).exports
  dec._initialize()
  return dec
}
export function codecKey(track){
  return track?.codec==='hevc'?'hevc':track?.internalCodecId==='V_FFV1'?'ffv1':null
}
export async function selectDecoder(track,assets){
  if(!track)throw Error('未找到视频轨道')
  if(await track.canDecode().catch(()=>false))return 'native'
  const key=codecKey(track)
  if(key&&assets.entries[key+'.wasm']&&typeof VideoFrame==='function')return key
  throw Error('浏览器不支持此视频编码，请使用 H.264 MP4 或 WebM')
}
function dimensions(track){
  const width=track.codedWidth,height=track.codedHeight
  if(!Number.isInteger(width)||!Number.isInteger(height)||width<=0||height<=0||
    width>8192||height>8192||((width|height)&1)||width*height>4096*2160)
    throw Error('兼容解码需要偶数宽高，画面最大为 4096 × 2160 像素')
  return {width,height}
}
export function hevcParameters(track,config){
  const {width,height}=dimensions(track)
  const b=config?.description
  if(!b||b.byteLength<23||b.byteLength>1048576)
    throw Error('缺少 HEVC 视频参数，请选用包含完整参数的 MP4 或 MOV')
  const head=ArrayBuffer.isView(b)?new Uint8Array(b.buffer,b.byteOffset,b.byteLength):new Uint8Array(b)
  if(head[0]!==1)throw Error('内置解码器仅支持带 hvcC 参数的视频')
  return {width,height,head}
}

// The pinned demuxer returns no WebCodecs config for V_FFV1. Take the
// Matroska configuration record from this track only, not a scan of the file.
export function ffv1Parameters(track,config){
  const size=dimensions(track)
  const raw=config?.description??track._backing?.internalTrack?.codecPrivate
  if(track.internalCodecId!=='V_FFV1'||!raw?.byteLength||raw.byteLength>1048576||
    !(ArrayBuffer.isView(raw)||raw instanceof ArrayBuffer))
    throw Error('兼容解码需要 MKV 中带有独立参数的 FFV1 视频')
  const head=ArrayBuffer.isView(raw)?new Uint8Array(raw.buffer,raw.byteOffset,raw.byteLength):new Uint8Array(raw)
  return {...size,head}
}

// Packet numbers are only opaque tokens for FFmpeg. Display times come back
// from the input track, including nonuniform frame durations and B frames.
export async function* compatFrames(track,assets,expected){
  const key=codecKey(track)
  if(!key)throw Error('没有该格式的兼容解码器')
  const label=key.toUpperCase()
  const config=await track.getDecoderConfig()
  const {width,height,head}=key==='hevc'?hevcParameters(track,config):ffv1Parameters(track,config)
  const colors=config?.colorSpace||await track.getColorSpace()
  const colorSpace={matrix:colors?.matrix||'bt709',primaries:colors?.primaries||'bt709',
    transfer:colors?.transfer||'bt709',fullRange:!!colors?.fullRange}
  const w=await instance(assets,key)
  function put(ptr,data){
    if(!ptr||ptr+data.byteLength>w.memory.buffer.byteLength)throw Error('内置解码缓冲区不足')
    new Uint8Array(w.memory.buffer,ptr,data.byteLength).set(data)
  }
  put(w.setup(width,height,head.byteLength),head)
  if(w.begin()<0)throw Error(label+' 解码器无法读取该视频的编码参数')
  const bytes=width*height*3/2,ptr=w.output()
  const pending=new Map()
  let count=0,seen=0,last=-Infinity
  function* drain(){
    while(true){
      const id=w.pull()
      if(id===-2)return
      if(id<0)throw Error(label+' 解码失败，兼容模式支持 8 位和 10 位 4:2:0 录像')
      const meta=pending.get(id)
      if(!meta||meta.timestamp<last)throw Error(label+' 帧时间顺序异常')
      pending.delete(id)
      last=meta.timestamp;seen++
      const frame=new VideoFrame(new Uint8Array(w.memory.buffer,ptr,bytes),{
        format:'I420',codedWidth:width,codedHeight:height,colorSpace,timestamp:Math.round(last*1e6)})
      let sample
      try{
        sample=new VideoSample(frame,{rotation:track.rotation,timestamp:last,duration:meta.duration})
      }catch(e){frame.close();throw e}
      yield sample
    }
  }
  for await(const packet of new EncodedPacketSink(track).packets()){
    if(!Number.isFinite(packet.timestamp)||!packet.data?.length||packet.data.length>64*1024*1024)
      throw Error(label+' 数据包损坏或过大')
    if(pending.size>=128)throw Error(label+' 重排队列过长')
    pending.set(count,{timestamp:packet.timestamp,duration:packet.duration})
    put(w.packet(packet.data.length,count++),packet.data)
    if(w.push(0)<0)throw Error('无法读取 '+label+' 画面，请检查文件完整性或编码版本')
    yield* drain()
  }
  if(w.push(1)<0)throw Error('无法读取 '+label+' 尾帧')
  yield* drain()
  if(pending.size||count!==seen||expected!=null&&seen!==expected)
    throw Error('未完整读取 '+label+' 视频，请检查原片')
}
