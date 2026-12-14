import {SmartState,inverse,SOLVED} from './smart-state.js';

// 智能模式独立采集。普通模式既不装载蓝牙库，也不向解算进程提供设备动作。
export class Gan {
  constructor(onChange) {
    this.state=new SmartState();
    this.onChange=onChange;
    this.running=false;
    this.events=[];
    this.cancelObservation();
  }
  setTarget(target){
    this.target=target;
    this.state.setTarget(target.scramble,target.initial);
    this.onChange();
  }
  async connect(){
    if(!navigator.bluetooth)throw Error('请使用 Mac Chrome，在 localhost 或 127.0.0.1 连接 GAN');
    const {connectGanCube}=await import('../../../../vendor/gan-bluetooth.js');
    await this.disconnect();
    this.state.reset();
    if(this.target)this.setTarget(this.target);
    const link=await connectGanCube(async (device,fallback)=>{
      if(!fallback)return null;
      const address=prompt('请从 CubeStation 设备资料复制 '+device.name+' 的蓝牙 MAC 地址');
      if(!/^([\da-f]{2}:){5}[\da-f]{2}$/i.test(address||''))throw Error('蓝牙 MAC 地址无效');
      return address;
    });
    this.conn=link;
    this.sub=link.events$.subscribe(e=>this.receive(e),()=>this.receive({type:'DISCONNECT'}));
    await this.sync();
    this.onChange();
  }
  async disconnect(){
    const old=this.conn;
    this.conn=null;
    this.sub?.unsubscribe();
    this.state.disconnect();
    if(old)await old.disconnect();
  }
  async sync(reset=false) {
    if(!this.conn || this.running)return;
    if(reset){
      if(!confirm('仅在手里的魔方已经复原时使用。确认将当前设备状态校准为六面同色？'))return;
      await this.conn.sendCubeCommand({type:'REQUEST_RESET'});
    }
    this.state.synced=false;
    this.resync=true;
    this.onChange();
    await this.conn.sendCubeCommand({type:'REQUEST_FACELETS'});
  }
  receive(e) {
    try {
      if(e.type==='MOVE'){
        if(!this.state.move(e))return;
        if(this.observing)this.inspection.push({move:e.move,at:performance.now()});
        else if(this.running)this.events.push({...e,arrival:performance.now()});
      } else if(e.type==='FACELETS'){
        this.state.snapshot(e,this.resync && !this.running);this.resync=false;
      } else if(e.type==='DISCONNECT'){
        this.state.disconnect();this.conn=null;
      } else return;
    } catch {
      this.state.issues.add('protocol_error');
      this.state.disconnect();
    }
    this.onChange();
  }
  status(){
    const s=this.state;
    if(!this.conn)return '请连接 GAN 智能魔方';
    if(this.inspection.length)return 'DNF · 起表前检测到转层';
    if(!s.synced)return '设备未同步，请重新读取状态';
    if(this.running)return s.facelets===SOLVED?'已复原，请按空格停表':'正在记录设备手序';
    if(s.canStart)return '打乱正确，可以进入观察';
    if(s.deviations.length)return '请回退 '+inverse(s.deviations);
    if(s.progress<0)return '请按上方打乱复原至目标局面';
    return '打乱进度 '+s.progress+' / '+(s.checkpoints.length-1)+' 个四分之一转';
  }
  observe(t){
    this.observing=true;this.observation=t;this.inspection=[];
  }
  cancelObservation(){
    this.observing=false;this.inspection=[];
  }
  start(t){
    this.observing=false;
    this.state.stage='running';
    this.state.issues.clear();
    this.running=true;this.t0=t;this.events=[];
    this.onChange();
  }
  stop(t){
    this.running=false;
    const issues=this.state.issues;
    if(this.state.facelets!==SOLVED)issues.add('unsolved');
    if(!this.state.synced)issues.add('desynced');
    let last=0;
    const moves=this.events.map(e=>{
      const local=Number.isFinite(e.localTimestamp)?e.localTimestamp:e.arrival;
      const elapsed=local>=this.t0 && local<=t ? local-this.t0 : e.arrival-this.t0;
      last=Math.max(last,Math.min(t-this.t0,elapsed));
      return {move:e.move,ms:last};
    });
    this.state.stage='stopped';
    this.events=[];
    const inspection=this.inspection.filter(e=>e.at<this.t0).map(e=>({move:e.move,ms:e.at-this.t0}));
    this.cancelObservation();
    return {moves,issues:[...issues],...(inspection.length?{inspection}:{})};
  }
}
