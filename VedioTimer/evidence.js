/** 独立于目标的重复观测；矛盾观测立即撤销确认，不永久锁死旧颜色。 */
export class Evidence {
  constructor() { this.reset(); }
  reset() { this.cells = Array.from({length:54},()=>({color:7,count:0,time:0})); }
  add(samples, now) {
    const seen = new Set();
    for (const {index,color,confidence} of samples) {
      if (!Number.isInteger(index) || index<0 || index>=54 || seen.has(index) || !Number.isInteger(color) || color<0 || color>5 || !Number.isFinite(confidence) || confidence<.35) continue;
      seen.add(index);
      const cell=this.cells[index];
      if (now-cell.time>120000 || cell.color!==color) { cell.color=color;cell.count=0; }
      cell.count++;cell.time=now;
    }
  }
  snapshot(target, now) {
    const colors=this.cells.map(c=>now-c.time<=120000 && c.count>=3 ? c.color : 7);
    const mismatch=colors.map((c,i)=>c!==7 && c!==target[i] ? i : -1).filter(i=>i>=0);
    const covered=colors.filter(c=>c!==7).length;
    return {colors,mismatch,covered,confirmed:target.length===54 && covered===54 && mismatch.length===0};
  }
}
