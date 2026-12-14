// 临时生成无参数 ONNX Identity 运算图。只验证运行库、会话和张量通路，不携带权重。
const bytes=(...chunks)=>Buffer.concat(chunks.map(c=>typeof c==='number'?Buffer.from([c]):Buffer.from(c)))
const field=(id,value)=>{
  const data=Buffer.from(value)
  if(data.length>127)throw Error('测试片段太长')
  return bytes(id*8+2,data.length,data)
}
const dimension=n=>field(1,bytes(8,n))
const shape=field(2,bytes(dimension(1),dimension(3)))
const tensor=field(1,bytes(8,1,shape))
const value=name=>bytes(field(1,name),field(2,tensor))
const node=bytes(field(1,'x'),field(2,'y'),field(4,'Identity'))
const graph=bytes(field(1,node),field(2,'probe'),field(11,value('x')),field(12,value('y')))
export const identity=bytes(8,8,field(7,graph),field(8,bytes(16,13)))

export const wrapped=String.raw`
import marker from './marker.js'
export default {
  async decode(context){
    const pool=await context.compute(async device=>{
      const session=await device.open('test',()=>context.bytes('identity.onnx'))
      const input={type:'float32',dims:[1,3],data:Float32Array.of(17,5,9)}
      const {y}=await session.run({x:input})
      if(String(y.data)!=='17,5,9')throw Error('张量回传错误')
    })
    if(pool.describe().provider!=='single-cpu')throw Error('手动选择的计算模块未被调用')
    return marker.decode(context)
  }
}
`
