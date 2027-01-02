import {say} from '../../../../core/i18n.js'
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
    if(!navigator.bluetooth)throw Error(say('smart.browser'));
    const {connectGanCube}=await import('../../../../vendor/gan-bluetooth.js');
    await this.disconnect();
    this.state.reset();
    if(this.target)this.setTarget(this.target);
    const link=await connectGanCube(async (device,fallback)=>{
      if(!fallback)return null;
      const address=prompt(say('smart.mac',{name:device.name}));
      if(!/^([\da-f]{2}:){5}[\da-f]{2}$/i.test(address||''))throw Error(say('smart.badMac'));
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
      if(!confirm(say('smart.confirmReset')))return;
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
    if(!this.conn)return say('smart.pleaseConnect');
    if(this.inspection.length)return say('smart.falseStart');
    if(!s.synced)return say('smart.unsynced');
    if(this.running)return s.facelets===SOLVED?say('smart.solved'):say('smart.recording');
    if(s.canStart)return say('smart.ready');
    if(s.deviations.length)return say('smart.undo',{moves:inverse(s.deviations)});
    if(s.progress<0)return say('smart.follow');
    return say('smart.progress',{step:s.progress,total:(s.checkpoints.length-1)});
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
