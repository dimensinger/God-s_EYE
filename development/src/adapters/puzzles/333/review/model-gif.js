// GIF89a。整把共用从模型画面采样的调色板，避免不同帧的六面色和灰阶闪烁。
import {zh} from '../../../../core/stored-text.js'
const bucket=(r,g,b)=>((r>>2)<<12)|((g>>2)<<6)|(b>>2)
const rgb=k=>[((k>>12)&63)*4+2,((k>>6)&63)*4+2,(k&63)*4+2]

export function sampleColors(hist,pixels){
  for(let i=0;i<pixels.length;i+=28){
    const r=pixels[i],g=pixels[i+1],b=pixels[i+2],key=bucket(r,g,b)
    let point=hist.get(key)
    if(!point){point=[0,0,0,0];hist.set(key,point)}
    point[0]+=r;point[1]+=g;point[2]+=b;point[3]++
  }
}
function palette(hist){
  const points=Array.from(hist.values(),p=>[p[0]/p[3],p[1]/p[3],p[2]/p[3],Math.sqrt(p[3])])
  function box(items){
    const sum=[0,0,0],square=[0,0,0]
    let weight=0
    for(const p of items){
      weight+=p[3]
      for(let j=0;j<3;j++){sum[j]+=p[j]*p[3];square[j]+=p[j]*p[j]*p[3]}
    }
    const mean=sum.map(v=>v/weight)
    const error=square.map((v,j)=>v-mean[j]*sum[j])
    const priority=items.length<=1?0:Math.max(...error)
    return {items,weight,mean,priority,axis:error.indexOf(priority)}
  }
  const boxes=[box(points)]
  while(boxes.length<256){
    let index=0
    for(let j=1;j<boxes.length;j++)if(boxes[j].priority>boxes[index].priority)index=j
    const {items,axis,weight,priority}=boxes[index]
    if(priority<=0)break
    items.sort((a,b)=>a[axis]-b[axis])
    let split=1,mass=items[0][3]
    while(split<items.length-1&&mass<weight/2)mass+=items[split++][3]
    boxes[index]=box(items.slice(0,split));boxes.push(box(items.slice(split)))
  }
  const table=new Uint8Array(768),cache=new Int16Array(1<<18).fill(-1)
  boxes.forEach(({mean},i)=>table.set(mean.map(Math.round),3*i))
  function closest(key){
    const [r,g,b]=rgb(key)
    let dist=Infinity,winner=0
    for(let j=0;j<boxes.length;j++){
      const i=j*3
      const d=2*(r-table[i])**2+3*(g-table[i+1])**2+2*(b-table[i+2])**2
      if(d<dist){dist=d;winner=j}
    }
    return cache[key]=winner
  }
  return {table,cache,closest}
}
const pair=n=>[n&255,n>>8]
// 每帧压缩为独立的可变位宽 LZW 数据流。复用查找表并只重置实际写过的键。
function compressor(size){
  const dict=new Uint16Array(4096*256),used=new Uint32Array(4096)
  const bytes=new Uint8Array(size*size*2+4096)
  return function encode(data,x0,y0,x1,y1){
    let bits=0,word=0,n=0,width=9,next=258,prefix=-1
    function code(c){
      word|=c<<bits;bits+=width
      while(bits>=8){bytes[n++]=word&255;word>>>=8;bits-=8}
    }
    function reset(){
      for(let j=258;j<next;j++)dict[used[j]]=0
      width=9;next=258
    }
    code(256)
    for(let y=y0;y<=y1;y++)for(let i=y*size+x0,end=y*size+x1;i<=end;i++){
      const value=data[i]
      if(prefix<0){prefix=value;continue}
      const key=(prefix<<8)|value,found=dict[key]
      if(found){prefix=found;continue}
      code(prefix)
      if(next===(1<<width)&&width<12)width++
      if(next<4096){dict[key]=next;used[next++]=key}
      else{code(256);reset()}
      prefix=value
    }
    code(prefix)
    if(next===(1<<width)&&width<12)width++
    code(257)
    if(bits)bytes[n++]=word&255
    reset()
    const out=new Uint8Array(n+Math.ceil(n/255)+1)
    for(let j=0,k=0;j<n;){
      const len=Math.min(n-j,255)
      out[k++]=len
      out.set(bytes.subarray(j,j+len),k);j+=len;k+=len
    }
    return out
  }
}
export function gifStream(size,hist){
  if(!hist.size)throw Error(zh('export.noColors'))
  const {table,cache,closest}=palette(hist)
  const chunks=['GIF89a',new Uint8Array([...pair(size),...pair(size),247,0,0]),table,
    new Uint8Array([33,255,11]),'NETSCAPE2.0',new Uint8Array([3,1,0,0,0])]
  const data=new Uint8Array(size*size),encode=compressor(size)
  let last,delay=0
  function extend(cs){
    if(!last||delay+cs>65535)return false
    delay+=cs;last[4]=delay&255;last[5]=delay>>8
    return true
  }
  function frame(pixels,cs){
    let l=size,r=-1,top=size,bottom=-1
    for(let y=0,j=0;y<size;y++){
      let min=size,max=-1
      for(let x=0;x<size;x++,j++){
        const i=j*4,key=bucket(pixels[i],pixels[i+1],pixels[i+2])
        const value=cache[key]>=0?cache[key]:closest(key)
        if(data[j]===value)continue
        data[j]=value
        if(x<min)min=x
        max=x
      }
      if(max<0)continue
      if(min<l)l=min
      if(max>r)r=max
      if(y<top)top=y
      bottom=y
    }
    if(!last){l=top=0;r=bottom=size-1}
    if(r<0){if(extend(cs))return;l=top=r=bottom=0}
    delay=cs
    last=new Uint8Array([33,249,4,4,...pair(cs),0,0,44,...pair(l),...pair(top),
      ...pair(r-l+1),...pair(bottom-top+1),0,8])
    chunks.push(last,encode(data,l,top,r,bottom))
  }
  return {frame,extend,finish:()=>new Blob([...chunks,new Uint8Array([59])],{type:'image/gif'})}
}
