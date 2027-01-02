import {say,saySlot} from '../../../../core/i18n.js'
import {el,icon} from '../../../../station/art.js'
import {shading,timedPose,firstSlot} from './model-state.js'
import {renderer} from './model-renderer.js'
import {colorName,stepName} from '../../../../local/labels.js'

export function modelPage(box,screen,events,times,states,phases,media,changed){
  const sample=timedPose(events,times)
  const bar=el('div','model-tabs'), group=el('div','mode')
  group.setAttribute('role','group');group.setAttribute('aria-label',say('model.views'))
  const original=el('button','',media?say('model.video'):say('model.net')), model=el('button','',say('model.cube'))
  group.append(original,model)
  const tools=el('div','model-tools')
  const shade=el('button','model-switch',say('export.shadow')), lamp=el('i')
  lamp.setAttribute('aria-hidden','true')
  shade.append(lamp)
  const reset=el('button','icon')
  reset.title=say('model.reset');reset.setAttribute('aria-label',reset.title);reset.append(icon('refresh'))
  tools.append(shade,reset)
  bar.append(group,tools)
  const panel=el('div','model-view')
  const status=el('div','model-caption')
  const step=el('strong'),peek=el('span')
  status.append(step,peek)
  const legend=el('div','model-legend')
  for(const [key,label] of [['active',say('model.active')],['normal',say('model.normal')],['waiting',say('model.waiting')]]){
    const item=el('span',key,label);item.prepend(el('i'));legend.append(item)
  }
  const help=el('span','model-help',say('model.help'))
  panel.append(status,legend,help)
  box.append(bar,screen,panel)
  const bottom=phases?.relative?'D':phases?.bottom||'D'
  let active=false,dim=false,scene,at=0,force=0,view=bottom
  let last=-1,oldAmount=-1
  try{dim=localStorage.getItem('godseye.modular.model.shadow')==='1'}catch{}
  const preset=el('button','model-orient')
  if(bottom!=='D')tools.prepend(preset)
  function applyView(){
    preset.textContent=say('orientation.bottom',{color:colorName(view)})
    preset.title=view==='D'?say('model.byCross'):say('model.byWg')
    const slot=!phases?.relative&&view===phases?.bottom?firstSlot(phases):null
    panel.dataset.bottom=view
    panel.dataset.frontSlot=slot||''
    scene?.reset(view,slot)
  }
  function home(){view=bottom;applyView()}
  function draw(){
    if(!active||!scene)return
    const [i,amount]=sample(at,force)
    if(i===last&&amount===oldAmount)return
    oldAmount=amount;last=i
    const {levels,next,upcoming}=shading(states[i],i,phases,events.length)
    const shaded=dim&&levels.some(level=>level!==1)
    legend.hidden=!shaded;help.hidden=shaded
    const move=events[i]?.move
    panel.dataset.turn=move||''
    panel.dataset.step=String(i)
    step.textContent=events[i]?.setup?say('model.setup'):i===events.length?say('model.solved'):(next?stepName(next.name):'')||say('model.playback')
    if(!phases&&i===events.length)step.textContent=say('model.ended')
    if(next?.slot)step.textContent+=' · '+saySlot(next.slot)
    peek.textContent=dim&&upcoming?say('model.nextPair',{slot:saySlot(upcoming.slot)}):move?say('model.nextMove',{move:(events[i].label||move)}):''
    scene.render({state:states[i],levels:shaded?levels:null,move,amount,reverseHalf:events[i]?.displayQuarter?.endsWith("'")})
  }
  function select(on){
    const switched=on!==active
    active=on;tools.hidden=panel.hidden=!on;screen.hidden=on
    original.setAttribute('aria-pressed',String(!on));model.setAttribute('aria-pressed',String(on))
    if(on&&!scene){scene=renderer(panel);home()}
    shade.setAttribute('aria-pressed',String(dim))
    last=-1;draw()
    if(switched)changed?.(active)
  }
  reset.onclick=home
  preset.onclick=()=>{view=view==='D'?phases.bottom:'D';applyView()}
  original.onclick=()=>select(false)
  model.onclick=()=>select(true)
  shade.onclick=()=>{
    dim=!dim
    try{localStorage.setItem('godseye.modular.model.shadow',dim?'1':'0')}catch{}
    select(true)
  }
  select(!media)
  return {
    get active(){return active},
    select,
    relabel(){last=-1;draw()},
    tick(t,index){at=t;force=index;draw();return active?last:null},
    close(){scene?.close()}
  }
}
