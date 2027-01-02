import {zh} from '../../../core/stored-text.js'
import {Compute} from '../../../core/compute.js'

const area=192*192

// 只有三阶模型知道颜色通道、归一化、热图尺寸和后处理。计算设备只看标准张量。
export class Network {
  constructor(assets,context){
    this.assets=assets
    this.compute=new Compute(assets,context)
    this.inputs=new Map()
  }
  async start(preference,name='A'){
    await this.compute.start(preference,()=>this.open(name))
  }
  async open(name){
    if(this.compute.sessions.has(name))return
    if(!/^[ABC]$/.test(name))throw Error(zh('vision.noModel'))
    await this.compute.open(name,()=>this.assets.bytes(name+'.onnx'))
    await this.run(name,[])
  }
  async run(name,frames){
    const count=frames.length||1
    if(!this.inputs.has(count))this.inputs.set(count,{
      type:'float32',data:new Float32Array(count*3*area),dims:[count,3,192,192]
    })
    const rgb=this.inputs.get(count),a=rgb.data
    for(let i=0;i<frames.length;++i){
      const rgba=frames[i]
      if(rgba.length!==4*area)throw Error(zh('vision.imageSize'))
      const offset=3*area*i
      for(let j=0,p=offset;j<rgba.length;j+=4,++p){
        a[p]=rgba[j]/127.5-1
        a[p+area]=rgba[j+1]/127.5-1
        a[p+2*area]=rgba[j+2]/127.5-1
      }
    }
    const {pred}=await this.compute.sessions.get(name).run({rgb})
    const data=pred?.data
    if(!(data instanceof Float32Array)||data.length!==count*29*48*48||!Number.isFinite(data[0]))
      throw Error(zh('vision.badOutput'))
    return data
  }
  batch(live){return this.compute.batch(live)}
  describe(){return this.compute.describe()}
}
