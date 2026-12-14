// 验证扩展链路的可执行样例。只认有固定左右色条和中间信号的测试片，不能识别实拍魔方。
// 不读取初态推断答案。颜色到动作的约定见 test/examples-ui.mjs。
export default {
  async decode({visit}){
    const canvas=new OffscreenCanvas(12,4),ctx=canvas.getContext('2d',{willReadFrequently:true})
    const events=[]
    let last='',marked=0
    await visit(({sec,draw})=>{
      draw(ctx,0,0,12,4)
      const [r,g,b]=ctx.getImageData(1,2,1,1).data
      const [x,y,z]=ctx.getImageData(10,2,1,1).data
      if(r<200||g>60||b<200||x>60||y<200||z<200)return
      marked++
      const [red,green,blue]=ctx.getImageData(6,2,1,1).data
      const move=red>180&&green<75&&blue<75?"F'":
        green>180&&red<75&&blue<75?"U'":blue>180&&green<75&&red<75?"R'":''
      if(move&&last!==move)events.push({move,sec})
      last=move
    })
    if(marked<3||!events.length)throw Error('未检测到测试片色条')
    return {events}
  }
}
