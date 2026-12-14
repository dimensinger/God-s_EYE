// 示例用 canvas 模拟非 UVC 的本地视频源。实际驱动可在 open 里请求设备，并在 close 释放句柄。
export default {
  source:'computer',
  ports:[{id:'bars',label:'本地测试彩条'}],
  async open({request}){
    const canvas=document.createElement('canvas')
    canvas.width=640;canvas.height=360
    const ctx=canvas.getContext('2d',{alpha:false})
    const colors=['#fff','#ffec25','#14ed80','#ff2444','#ff8200','#2788ff']
    const fps=Math.min(30,request.fps)
    let i=0
    const draw=()=>{
      for(const [j,color] of colors.entries()){
        ctx.fillStyle=color;ctx.fillRect(j*107,0,107,360)
      }
      ctx.fillStyle='#142443';ctx.fillRect((i++*7)%640,0,8,360)
    }
    draw()
    const task=setInterval(draw,1000/fps)
    try{
      const stream=canvas.captureStream(fps)
      return {stream,close:()=>clearInterval(task)}
    }catch(e){clearInterval(task);throw e}
  }
}
