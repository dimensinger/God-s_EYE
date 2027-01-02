import {say,sayStored,saySlot} from '../../../../core/i18n.js'
import {zh} from '../../../../core/stored-text.js'
import {replayPath,blindModel,blindPanel} from '../blind/bld-replay.js'
import {groupTitle} from '../blind/bld-groups.js'
import {el,cube,icon} from '../../../../station/art.js';
import {clock,badge,statusText} from '../../../../station/timing.js';
import {checkText,inspectionLabel} from '../vision/check.js';
import physics from '../../../../vendor/min2phase.js';
import {modelPage} from './model-page.js';
import {replayTimes} from './model-state.js';
import {caseLinks} from './compare.js'
import {timeScale} from './time-scale.js'
import {codeTitle,colorIn,colorName,stepName} from '../../../../local/labels.js'

const button=(text,cls,run)=>{
  const b=el('button',cls,text);b.type='button';b.onclick=run;return b;
};
function tool(name,title,run){
  const b=button(null,'icon',run);b.append(icon(name));
  b.title=title;b.setAttribute('aria-label',title);return b;
}
function option(label,choices,value,run){
  const select=el('select');
  select.setAttribute('aria-label',label);
  for(const [v,s] of choices)select.add(new Option(s,v));
  select.value=String(value);select.onchange=()=>run(select.value);
  return select;
}
function showTime(ms){return ms==null?'—':(ms/1000).toFixed(2);}
function number(n){return Number.isFinite(n)?n.toFixed(2):'—';}
function phaseLabel(ch){return stepName(ch.name)+(ch.slot?' · '+saySlot(ch.slot):'');}

export function player(box,side,row,media,warn,segment,resume,relative=null){
  const result=row.result,blind=result?.blind&&result.events?.length?replayPath(row,relative):null
  const events=relative?.events||blind?.events||result?.events||[]
  const phases=relative&&result.phases?{...result.phases,chapters:relative.chapters,relative:true}:result?.phases;
  const lead=relative?.setup.length||0
  const timeline=replayTimes(events.slice(lead),media,row.sync?.start,(phases?.duration_ms??row.duration_ms)/1000);
  const {times:recorded,base:start,synced}=timeline;
  const origin=recorded.length&&recorded[0]<start?Math.max(0,recorded[0]-.25):start;
  // 起手调整停在同一原片位置。动画只运行在模型中，不推迟真实动作或改变分段时间。
  const times=Array(lead).fill(origin).concat(recorded)
  let setupFraction=0
  let total=timeline.total,now=0,speed=resume?.speed||1,running=false,cursor=-1,raf,last,closed=false;
  let originalDuration=row.videoSeconds||total,broken=false,model,independent=false;
  const useVideo=()=>!!media&&!broken&&!independent;
  const timing=()=>!media||synced||independent||broken;
  const states=relative?.nets||blind?.nets||[row.initial];
  if(!relative&&!blind)for(const event of events)states.push(physics.applyMove(states.at(-1),event.move));
  if(!relative&&!blind&&result?.final&&result.final!==states.at(-1))throw Error(zh('replay.stateMismatch'));
  const screen=el('div','screen'+(media?'':' net-stage'));
  const video=media?el('video'):null;
  const net=el('div','net');
  const progress=el('input','seek');
  progress.type='range';progress.min=0;progress.step='any';progress.value=0;
  progress.max=total;progress.setAttribute('aria-label',say('player.position'));
  const counter=el('span','counter');
  const head=el('div','review-row');
  const strip=el('div','strip');
  const actions=el('div','moves');
  actions.tabIndex=0;actions.setAttribute('aria-label',say('player.moves'));
  const board=el('div','moves-board');
  const active=el('span','active-step');
  head.append(el('h3','',say('ledger.recon')),active);
  strip.append(head,actions);
  if(video){
    video.preload='auto';video.playsInline=true;video.muted=true;
    video.setAttribute('aria-label',say('player.video'));
    screen.append(video);
    video.onloadedmetadata=()=>{
      if(closed)return;
      originalDuration=Number.isFinite(video.duration)?video.duration:originalDuration;
      if(independent)return;
      total=originalDuration;
      progress.max=total;
      if(resume||cursor>0)seek(cursor,now);
      else seek(0,origin);
    };
    video.onerror=()=>{
      if(closed)return;
      stop();
      broken=true;
      warn(events.length?say('player.brokenMoves'):say('player.broken'));
      if(model){model.select(true);total=timeline.total;progress.max=total;seek(Math.max(0,cursor));}
      else play.disabled=progress.disabled=rate.disabled=true;
    };
    video.onended=()=>{if(useVideo()){stop();tick(video.currentTime);}};
    video.onpause=()=>{if(!closed&&running&&useVideo()&&video.paused)stop();};
    video.playbackRate=speed;
    video.src=typeof media==='string'&&media.startsWith('blob:')?media:'/api/station/media?id='+encodeURIComponent(row.record_id);
    screen.onclick=()=>toggle();
    if(events.length)board.append(net);
  }else screen.append(net);
  const play=tool('play',say('player.play'),()=>toggle());
  const prev=tool('prev',say('player.previous'),()=>step(-1));
  const next=tool('next',say('player.next'),()=>step(1));
  const rate=option(say('player.speed'),[['0.125','⅛×'],['0.25','¼×'],['0.5','½×'],['0.75','¾×'],['1','1×'],['1.5','1.5×']],speed,v=>{
    speed=Number(v);if(video)video.playbackRate=speed;
  });
  const bar=el('div','player-bar');
  const track=el('div','track');
  track.append(progress);
  const unscale=timeScale(track,progress,t=>seek(null,t))
  bar.append(play,prev,next,counter);
  if(video&&start>0)bar.append(button(say('player.start'),'link jump-start',()=>seek(null,start)));
  bar.append(rate);
  const full=button(say('player.full'),'link',async()=>{
    try{
      if(document.fullscreenElement===box)await document.exitFullscreen();
      else await box.requestFullscreen();
    }catch{warn(say('player.noFull'));}
  });
  if(document.fullscreenEnabled)bar.append(full);
  box.onfullscreenchange=()=>{full.textContent=document.fullscreenElement===box?say('player.exitFull'):say('player.full');};
  const switchView=on=>{
    if(!media||(synced&&!row.videoHealth?.issue))return;
    stop();independent=on;
    total=on?timeline.total:originalDuration;
    progress.max=total;
    if(on)seek(Math.max(0,cursor));
    else tick(video.currentTime,Math.max(0,cursor));
  }
  model=blind?blindModel(box,screen,blind,times,media,switchView):
    events.length?modelPage(box,screen,events,times,states,phases,media,switchView):null;
  if(!model)box.append(screen);
  box.append(track,bar);
  if(!events.length)prev.hidden=next.hidden=true;
  if(events.length){
    board.append(strip);box.append(board);
    if(media&&!synced)warn(say('player.unsynced'));
    if(timeline.estimated)warn(say('player.even'));
  }
  const textOf=event=>(event.label||event.move)+(event.inferred?'*':'')
  const keys=events.map((event,i)=>{
    const b=button(textOf(event),'move',()=>seek(i+1));
    b.title=[say('player.moveTip',{n:i+1-lead}),event.ms==null?'':(event.ms<0?'−':'')+clock(Math.abs(event.ms),3)+' s',
      Number.isInteger(event.frame)?say('player.frameTip',{n:event.frame+1}):'',event.shared?say('player.sharedTip'):''].filter(Boolean).join(' · ');
    if(result.late_turns&&event.ms>row.duration_ms){
      b.classList.add('late-step');
      b.title+=' · '+say('player.lateTip',{ms:Math.round(event.ms-row.duration_ms)});
    }
    if('MES'.includes(event.move[0]))b.classList.add('middle-step')
    if(relative){
      if(event.setup){
        b.classList.add('rotation-step','setup-step')
        if(i+1===lead)b.classList.add('setup-end')
        const [top,front]=relative.first
        b.title=say(blind?'blind.setupMove':'player.setupMove',{n:i+1,total:lead,orientation:codeTitle({top,front})})
        b.setAttribute('aria-label',b.title+' · '+event.move)
      }else if(event.kind==='rotation'||event.kind==='wide'||event.coupled){
        b.classList.add(event.kind==='rotation'?'rotation-step':'wide-step')
        b.title+=' · '+say(event.kind==='rotation'?'player.rotationTip':event.kind==='slice'?'player.sliceTip':'player.wideTip')
      }
      if(event.uncertain){b.classList.add('uncertain-step');b.title+=' · '+say('player.uncertainTip')}
      if(event.end>event.from)b.title+=' · '+say('player.originalTip',{moves:result.events.slice(event.from,event.end).map(e=>e.move).join(' ')})
    }
    b.dataset.index=i+1;
    actions.append(b);return b;
  });
  const chapters=blind?blind.data.chapters:phases?.chapters||[]
  const chaptersUI=blind?blindPanel(side,blind,seek,markGroup):[]
  let links
  if(!blind&&chapters.length){
    links=caseLinks(row,media,{events,states,times,phases,total:timeline.total},stop)
    const title=el('div','review-row');
    title.append(el('h3','',phases.ambiguous?say('player.colorUnsure'):say('player.splits')));
    const choices=[['auto',say('player.autoColor',{color:colorIn(phases.bottom)})],...'URFDLB'.split('').map(f=>[f,say('player.color',{color:colorName(f),face:f})])];
    title.append(option(say('player.crossColor'),choices,phases.manual?phases.bottom:'auto',v=>segment(v==='auto'?null:v)));
    side.append(title);
    const th=el('div','phase-row th');
    for(const s of [say('player.split'),say('unit.secShort'),say('player.moveCount'),'TPS'])th.append(el('span','',s));
    side.append(th);
    for(const ch of chapters){
      const b=button(null,'phase-row chapter',()=>seek(ch.start));
      const label=el('span','chapter-title',phaseLabel(ch));
      if(ch.tag||ch.note)label.append(el('small',ch.tag?'tech':'',ch.tag||sayStored(ch.note)));
      const sec=showTime(ch.ms);
      b.append(label,el('span','',ch.approximate&&ch.ms!=null?'≈'+sec:sec),
        el('span','',ch.steps||'—'),el('span','',number(ch.tps)));
      b.title=ch.moves||sayStored(ch.note);
      b.onmouseenter=()=>markGroup(ch);
      b.onmouseleave=()=>markGroup();
      side.append(links.wrap(ch,b));chaptersUI.push(b);
    }
    const foot=el('div','phase-row total');
    const elapsed=phases.timed?(phases.duration_ms??row.duration_ms):null;
    for(const str of [say('player.total'),showTime(elapsed),phases.htm,number(phases.tps)])foot.append(el('span','',str));
    side.append(foot);
    side.append(el('p','note',say('player.help')));
  }
  function markGroup(ch){
    keys.forEach((b,i)=>b.classList.toggle('part',!!ch&&i>=ch.start&&i<ch.end));
  }
  function render(index){
    if(index===cursor)return;
    cursor=index;
    prev.disabled=cursor<=0;next.disabled=cursor>=events.length;
    net.replaceChildren(cube(states[cursor],true));
    net.dataset.step=cursor;
    const ch=chapters.find(c=>cursor>=c.start&&cursor<c.end)||
      (cursor===events.length?chapters.find(c=>c.name===zh('phase.stop')):null);
    active.textContent=cursor<lead?say(blind?'blind.setupStatus':'player.setup',{n:cursor,total:lead}):
      (ch?(blind?groupTitle(ch):phaseLabel(ch))+' · ':'')+(cursor-lead)+' / '+(events.length-lead);
    keys.forEach((b,i)=>{
      b.classList.toggle('done',i<cursor);
      b.classList.toggle('current',i===cursor-1);
      if(i===cursor-1 && (b.offsetTop<actions.scrollTop||b.offsetTop+b.offsetHeight>actions.scrollTop+actions.clientHeight))
        actions.scrollTop=b.offsetTop-actions.clientHeight*.4;
    });
    chaptersUI.forEach((b,i)=>b.classList.toggle('current',chapters[i]===ch));
  }
  function tick(t,force){
    now=Math.max(0,Math.min(total,t));
    progress.value=now;
    const poseStep=model?.tick(now,force??(timing()?undefined:cursor));
    counter.textContent=clock(now*1000,2)+' / '+clock(total*1000,2);
    if(force!=null)render(force);
    else if(poseStep!=null)render(poseStep);
    else if(timing()){
      let n=0;
      while(n<times.length&&times[n]<=now+.0001)n++;
      render(n);
    }
  }
  function seek(index,sec){
    stop();
    setupFraction=0
    let t=sec??(index===0?origin:timing()?times[index-1]:now);
    if(!Number.isFinite(t))t=0;
    if(useVideo()&&video.readyState>=1)video.currentTime=t;
    tick(t,index);
  }
  function step(direction){seek(Math.max(0,Math.min(cursor+direction,events.length)));}
  function stop(){
    running=false;
    video?.pause();
    cancelAnimationFrame(raf);
    play.replaceChildren(icon('play'));
  }
  function frame(t){
    if(!running||closed)return;
    tick(useVideo()?video.currentTime:now+(t-last)*speed/1000);
    last=t;
    if(!useVideo()&&now>=total)stop();
    else raf=requestAnimationFrame(frame);
  }
  function setupFrame(t){
    if(!running||closed)return
    if(!model.active){setupFraction=0;return startPlayback()}
    setupFraction+=Math.max(0,t-last)*speed/260
    last=t
    while(setupFraction>=1&&cursor<lead){
      setupFraction-=1
      render(cursor+1)
    }
    if(cursor>=lead){
      setupFraction=0
      model.tick(now,lead)
      return startPlayback()
    }
    const f=setupFraction
    model.tick(now,[cursor,f*f*(3-2*f)])
    raf=requestAnimationFrame(setupFrame)
  }
  async function startPlayback(){
    try{
      if(useVideo())await video.play();
      if(!running||closed)return;
      last=performance.now();
      raf=requestAnimationFrame(frame);
    }catch{stop();if(!closed)warn(say('player.blocked'));}
  }
  function toggle(){
    if(running){stop();return;}
    if(play.disabled)return;
    if(now>=total-.002)seek(0,origin);
    running=true;play.replaceChildren(icon('pause'));
    if(model?.active&&cursor<lead&&now>=origin-.001){
      last=performance.now()
      raf=requestAnimationFrame(setupFrame)
    }else startPlayback()
  }
  function onKey(e){
    if(e.altKey||e.metaKey||e.ctrlKey||e.target.closest('input,select,textarea'))return;
    if(['ArrowRight','ArrowLeft'].includes(e.code)){
      e.preventDefault();step(e.code==='ArrowRight'?1:-1);
    }
  }
  window.addEventListener('keydown',onKey);
  progress.oninput=()=>seek(null,Number(progress.value));
  if(resume?.model??row.videoHealth?.issue)model?.select(true);
  const restored=resume?.cursor==null?undefined:Math.max(0,Math.min(events.length,resume.cursor))
  tick(resume?.now||0,resume?restored??(lead&&resume.now<=origin+.00001?0:undefined):0);
  const cleanup=()=>{
    closed=true;stop();unscale();links?.close();model?.close();
    window.removeEventListener('keydown',onKey);
    if(video){video.removeAttribute('src');video.load();}
  };
  cleanup.position=()=>({cursor,now,speed,model:model?.active});
  cleanup.pause=stop
  cleanup.relabel=()=>{
    keys.forEach((b,i)=>b.textContent=textOf(events[i]))
    chaptersUI.forEach((b,i)=>{
      const ch=chapters[i]
      if(blind)b.querySelector('.bld-jump').title=say('player.fromMove',{n:(ch.start-lead+1),moves:ch.moves})
      else b.title=ch.moves||sayStored(ch.note)||''
    })
    model?.relabel?.()
  }
  return cleanup;
}

// 早期服务版的详情页，当前网页不调用，文字未抽入语言文件。
const sources={smart:'智能魔方 · GAN',A:'原片离线 · A',B:'实时感知 · B',Fusion1:'Fusion1 复查'};
export function review(data,{dialog,api,refresh}){
  let cleanup,closed=false;
  const rid=data.record_id,uri='details?id='+encodeURIComponent(rid);
  function update(row){
    if(closed)return;
    cleanup?.();
    data=row;
    const result=data.result, media=data.media==='ready'&&data.playable;
    const changing=!['ready','failed','none'].includes(data.analysis);
    const prior=result&&result.generation!==data.result_generation;
    const info=el('div','record-info');
    info.append(el('strong','',data.dnf?'DNF':clock(data.duration_ms)),el('span','',sources[result?.path]||
      (data.mode==='smart'?'智能魔方':'普通魔方')));
    const [s,kind]=badge(data);
    info.append(el('span','badge '+kind,prior?'历史版本':changing||data.wrong?s:result?.ok?result.note:s));
    if(result?.phases){
      const p=result.phases;
      info.append(el('span','metrics',p.htm+' HTM'+(p.tps==null?'':' · '+number(p.tps)+' TPS')));
    }
    const explanation=el('div','review-alerts');
    explanation.setAttribute('role','status');
    const warn=t=>{if(t)explanation.append(el('p','note',t));};
    const action=async(name,props={})=>{
      try{
        await api(name,{record_id:rid,...props});
        update(await api(uri));refresh();
      }catch(e){warn(e.message);}
    };
    if(data.versions?.length>1){
      const opts=data.versions.map(v=>[v,'版本 '+(v+1)]);
      info.append(option('结果历史',opts,result.generation,async v=>{
        try{update(await api(uri+'&version='+v));}catch(e){warn(e.message);}
      }));
    }
    const shuffle=el('div','review-scramble');
    shuffle.append(el('small','','打乱'),el('span','',data.scramble));
    const main=el('div','replay');
    const left=el('div','watch'),right=el('div','split');
    main.append(left,right);
    dialog.replaceChildren(info,shuffle,explanation,main);
    dialog.parentNode.classList.toggle('expanded',!!(media||result?.events?.length));
    if(result?.late_turns){
      const late=result.late_turns;
      const tip=el('p','late-alert','疑似抢表 · 停表后还有 '+late.count+' 步，末步晚了 '+Math.round(late.ms)+' 毫秒。'+
        (result.phases?.timed?'分段和 TPS 计算到末步，计时成绩不变。':''));
      explanation.append(tip);
    }
    if(data.dnf)warn('起表前检测到 '+data.prestart.count+' 个转层动作，判为 DNF。原计时 '+clock(data.duration_ms)+' 秒，保留手序和录像。');
    if(data.wrong){
      warn(data.inspection_check?.status==='wrong'?checkText(data.inspection_check)+'。可对照录像核查或撤销标记。':
        '已手动标记打乱错误，成绩和录像仍保留。');
    }
    if(data.fallback)warn(data.fallback.replace(/改用(?:原片)?离线复盘/g,'改用原片解算'));
    if(!media&&data.media_note)warn(data.media_note);
    if(data.media==='uploading'&&result?.ok)warn('手序已出，录像回传中。');
    if(changing)warn('后台'+s+'，可返回计时器继续下一把。');
    if(result&&!result.ok)warn(result.note);
    for(const n of new Set([...(result?.notes||[]),...(data.sync?.notes||[])]))warn(n);
    if(media||result?.events?.length){
      cleanup=player(left,right,data,media,warn,bottom=>{
        if(prior||changing)warn('请回到最新已完成的版本后再切换底色。');
        else action('resegment',{bottom});
      });
      if(!result?.phases){
        right.append(el('h3','',result?.events?.length?'候选手序待核对':s));
        const initial=el('div','big-net');
        initial.append(cube(data.initial,true));
        right.append(initial,el('p','note','打乱后的初态 · 白顶绿前'));
      }
    }else{
      const initial=el('div','big-net');
      initial.append(cube(data.initial,true));
      main.replaceChildren(initial);
      if(!result&&!data.media_note&&!changing)warn('本把没有录像，成绩和打乱已保存。');
    }
    const tools=el('div','record-tools');
    tools.append(button(data.wrong?'撤销打乱错误':'标记打乱错误','light',()=>action('wrong',{wrong:!data.wrong})));
    if(data.media==='failed')tools.append(button('重新回传','primary',()=>action('resend')));
    if(media){
      if(!changing&&data.mode==='standard'){
        tools.append(button('原片重算','light',()=>action('retry',{path:'A'})));
        tools.append(button('Fusion1 复查','light',()=>action('retry',{path:'Fusion1'})));
      }
      const download=el('a','link','下载原片');
      download.href='/api/station/media?format=original&id='+encodeURIComponent(rid);
      download.download='GodsEye-'+data.num+'.mov';tools.append(download);
      if(!changing)tools.append(button('释放录像','link release',()=>{
        if(confirm('永久释放第 '+data.num+' 把的电脑录像和逐帧元数据？成绩、打乱和已保存的手序仍会保留。'))
          action('release',{confirm:rid});
      }));
    }
    const detail=el('details','facts');
    detail.append(el('summary','','本把信息和处理耗时'));
    const lines=[['编号',rid],['时间',new Date(data.stopped_at).toLocaleString('zh-CN')],
      ['观察',clock(data.inspection_ms)+' s'],['打乱状态',inspectionLabel(data)],
      ['录像',media?'已归档':data.media_note||({none:'无录像',uploading:'回传中',failed:'传输失败'}[data.media]||'等待手机')],
      ['首次反馈',data.telemetry?.feedback?showTime(data.telemetry.feedback.ms)+' s · '+statusText(data.telemetry.feedback.state,data.tps):'未测'],
      ['第 5 秒',statusText(data.telemetry?.at_five?.state,data.tps)||'未测']];
    for(const [label,key] of [['手序首次可见','moves'],['复盘内容就绪','available'],['首次可打开','review']]){
      const event=data.telemetry?.[key];
      if(event)lines.push([label,showTime(event.ms)+' s']);
    }
    if(result){
      lines.push(['来源',sources[result.path]||result.path],['校验',result.note]);
      if(result.model)lines.push(['模型',result.model+' · '+(result.method||'')]);
      if(result.fps)lines.push(['采集',number(result.fps)+' FPS · '+result.source_frames+' 帧']);
      const t=result.time||{};
      for(const [label,v] of [['模型准备',t.model_load_s??t.warmup_s],['感知',t.perception_s],['搜索及复核',t.solve_s],
        ['分段',result.segment_ms/1000],['本次处理',result.process_s]]){
        if(Number.isFinite(v))lines.push([label,v.toFixed(3)+' s']);
      }
      if(result.stream)lines.push(['实时流',number(result.stream.receive_fps)+' FPS · 停表积压 '+(result.stream.backlog??'—')+' 帧']);
    }
    if(data.sync)lines.push(['起停对时',data.sync.reliable?(data.sync.uncertainty_ms==null?'对时成功':'估计误差 ±'+number(data.sync.uncertainty_ms)+' ms'):'待核对']);
    const dl=el('dl');
    for(const [term,value] of lines)dl.append(el('dt','',term),el('dd','',value));
    detail.append(dl);
    dialog.append(tools,detail);
  }
  update(data);
  return {update,close(){closed=true;cleanup?.();}};
}
