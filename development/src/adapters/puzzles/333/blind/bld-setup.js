import {say,sayStored} from '../../../../core/i18n.js'
import {modal,btn,select,field,el,icon,toast} from '../../../../local/ui.js'
import {codeTitle,colorName} from '../../../../local/labels.js'
import {faces,palette,defaultScheme,validScheme,basis,kindOf,codeCells,sticker,labelAt,SPEFFZ,letterPlans,planOf} from './bld-cube.js'
import {scene} from './bld-scene.js'

const kinds={edge:true,corner:true}
const dot=(f,shape='')=>{const e=el('i','bld-dot '+shape);e.style.backgroundColor=palette[f];return e}
const labeled=(title,selector)=>{
  selector.setAttribute('aria-label',title)
  return field(title,selector)
}
export function blindSetup(scheme,commit,storedCustom){
  let cfg=validScheme(scheme),kind='edge',cursor=cfg.edgeBuffer
  let viewer,inputs=[],tabs={},bufferControls={},faceKeys=[]
  let custom=null
  try{custom=validScheme(storedCustom)}catch{}
  const remember=()=>{
    if(planOf(cfg)==='custom'){
      try{custom=validScheme(cfg)}catch{}
    }
  }
  remember()
  const root=modal.show(say('blind.settings'),'bld-setup',()=>viewer?.close())
  const stage=el('div','bld-stage')
  const header=el('div','bld-stage-top')
  const bearing=el('div','bld-bearing')
  const reset=btn(say('blind.resetView'),()=>viewer.reset(),'link')
  reset.prepend(icon('refresh'));reset.id='resetBlindView'
  header.append(bearing,reset)
  const canvas=el('div','bld-scene')
  const hint=el('p','bld-drag',say('blind.drag'))
  const controls=el('div','bld-faces')
  controls.setAttribute('aria-label',say('blind.facing'))
  for(const f of faces){
    const key=btn(f,()=>viewer.face(f),'bld-face')
    key.title=say('blind.faceSide',{face:f})
    controls.append(key);faceKeys.push(key)
  }
  const legend=el('div','bld-buffers')
  stage.append(header,canvas,hint,controls,legend)
  const sidebar=el('div','bld-config')
  const title=el('div','bld-scheme-header')
  const plan=select([['speffz','Speffz'],['chichu',say('blind.planChichu')],['custom',say('blind.planCustom')]],planOf(cfg),value=>{
    remember()
    const next=letterPlans[value]||custom||cfg
    for(const k of Object.keys(kinds))cfg[k]=[...next[k]]
    setInputs();refresh()
    if(value==='custom'&&planOf(cfg)!=='custom'){
      plan.value='custom'
      inputs[codeCells[kind].indexOf(cursor)]?.select()
    }
  })
  plan.id='bldLetterPlan'
  plan.title=say('blind.planTip')
  title.append(el('h3','',say('blind.heading')),labeled(say('blind.plan'),plan))
  const top=select(faces.map(f=>[f,colorName(f)]),cfg.top,v=>{
    cfg.top=v
    if(faces.indexOf(v)%3===faces.indexOf(cfg.front)%3)cfg.front=faces.find(f=>faces.indexOf(f)%3!==faces.indexOf(v)%3)
    updateFaces()
  })
  top.id='bldTop'
  const front=select([],cfg.front,f=>{cfg.front=f;updateFaces()})
  front.id='bldFront'
  const fields=el('div','bld-fields')
  fields.append(labeled(say('blind.top'),top),labeled(say('blind.front'),front))
  for(const name of Object.keys(kinds)){
    const sel=select([],null,id=>{
      cfg[name+'Buffer']=Number(id)
      cursor=Number(id);kind=name
      setInputs();refresh()
    })
    sel.id='bld'+(name==='edge'?'Edge':'Corner')+'Buffer'
    bufferControls[name]=sel
    fields.append(labeled(say('blind.buffer.'+name),sel))
  }
  const codes=el('div','bld-code-header')
  const modes=el('div','mode')
  for(const name of Object.keys(kinds)){
    const b=btn(say('blind.code.'+name),()=>{
      if(kind===name)return
      kind=name;cursor=cfg[name+'Buffer']
      setInputs();refresh()
    },'')
    b.dataset.group=name
    modes.append(b);tabs[name]=b
  }
  const resetCode=btn(say('blind.restoreSpeffz'),()=>{
    cfg[kind]=[...SPEFFZ]
    setInputs();refresh()
  },'link')
  resetCode.title=say('blind.restoreTip')
  const asPicture=btn(say('blind.asPicture'),()=>{
    cfg.top='D';cfg.front='R';top.value=cfg.top;updateFaces()
  },'link')
  asPicture.id='useChiChuView'
  asPicture.title=say('blind.asPictureTip')
  codes.append(modes,resetCode,asPicture)
  const grid=el('div','bld-code-grid')
  const active=el('div','bld-active')
  const chosen=el('span','bld-chosen')
  const toBuffer=btn(say('blind.useBuffer'),()=>{cfg[kind+'Buffer']=cursor;refresh()},'link')
  toBuffer.id='useBlindBuffer'
  active.append(chosen,toBuffer)
  const guide=el('p','bld-tip',say('blind.tip'))
  const footer=el('div','bld-bottom')
  const msg=el('span','bld-message')
  msg.setAttribute('role','status')
  const restore=btn(say('blind.resetAll'),()=>{
    remember();cfg=defaultScheme();kind='edge';cursor=cfg.edgeBuffer
    top.value=cfg.top;updateFaces();viewer.reset()
  },'link')
  const save=btn(say('settings.save'),async()=>{
    const clean=validScheme(cfg)
    remember();await commit(clean,custom)
    modal.close();toast(say('blind.saved',{orientation:codeTitle(clean)}))
  },'primary')
  save.id='saveBlind'
  footer.append(restore,msg,btn(say('common.cancel'),()=>modal.close(),'light'),save)
  sidebar.append(title,fields,codes,grid,active,guide)
  root.append(stage,sidebar,footer)
  viewer=scene(canvas,cfg,i=>{
    if(kindOf(i)==='center'){viewer.face(sticker(i));return}
    if(kind!==kindOf(i)){kind=kindOf(i);setInputs()}
    cursor=i
    const input=inputs[codeCells[kind].indexOf(i)]
    input.focus({preventScroll:true});input.select()
    refresh()
  })
  function setInputs(){
    inputs=[];grid.replaceChildren()
    for(const name in kinds)tabs[name].setAttribute('aria-pressed',String(name===kind))
    const colors=basis(cfg).colors
    codeCells[kind].forEach((id,j)=>{
      const f=sticker(id)[0]
      if(j%4===0){
        const face=btn(f,()=>viewer.face(f),'bld-row-face')
        face.prepend(dot(colors[faces.indexOf(f)]));face.title=say('blind.faceSide',{face:f})
        grid.append(face)
      }
      const box=el('label','bld-cell')
      const position=el('small','',sticker(id))
      const input=el('input')
      input.type='text';input.value=cfg[kind][j];input.maxLength=6;input.autocomplete='off';input.spellcheck=false
      input.dataset.sticker=sticker(id)
      input.setAttribute('aria-label',say('blind.cell.'+kind,{sticker:sticker(id)}))
      input.onfocus=()=>{cursor=id;input.select();refresh()}
      input.oninput=e=>{
        if(e.isComposing)return
        cfg[kind][j]=input.value.trim()
        refresh()
      }
      input.oncompositionend=()=>{cfg[kind][j]=input.value.trim();refresh()}
      input.onpaste=e=>{
        const text=e.clipboardData.getData('text/plain').trim()
        let list=text.split(/[\s,，;；]+/u)
        if(list.length===1)list=Array.from(text)
        if(list.length!==24)return
        e.preventDefault()
        cfg[kind]=list
        inputs.forEach((el,i)=>{el.value=list[i]})
        refresh()
      }
      input.onkeydown=e=>{
        if(e.key==='Enter'&&!e.isComposing){e.preventDefault();inputs[(j+1)%24].focus()}
      }
      box.append(position,input);inputs.push(input);grid.append(box)
    })
  }
  function updateFaces(){
    front.replaceChildren()
    for(const f of faces)if(faces.indexOf(f)%3!==faces.indexOf(cfg.top)%3)front.add(new Option(colorName(f),f))
    front.value=cfg.front
    const cols=basis(cfg).colors
    faceKeys.forEach((b,i)=>b.replaceChildren(dot(cols[i]),faces[i]))
    bearing.replaceChildren()
    for(const [pos,n] of [[0,'top'],[2,'front'],[1,'right']]){
      const line=el('span','',say('orientation.'+n,{color:colorName(cols[pos])}))
      line.prepend(dot(cols[pos]));bearing.append(line)
    }
    setInputs();viewer.reset();refresh()
  }
  function refresh(){
    const current=planOf(cfg)
    plan.value=current
    asPicture.hidden=current!=='chichu'
    resetCode.hidden=current==='chichu'
    asPicture.disabled=cfg.top==='D'&&cfg.front==='R'
    asPicture.textContent=asPicture.disabled?say('blind.pictureOn'):say('blind.asPicture')
    legend.replaceChildren()
    for(const name in kinds){
      const control=bufferControls[name],buffer=cfg[name+'Buffer']
      const options=codeCells[name].map(i=>new Option(sticker(i)+' · '+(labelAt(cfg,i)||'—'),String(i)))
      control.replaceChildren(...options);control.value=String(buffer)
      const item=btn(say('blind.buffer.'+name),()=>{
        cursor=buffer;kind=name;setInputs();refresh();viewer.face(sticker(cursor)[0])
      },'bld-buf')
      item.prepend(el('i',name));item.append(el('strong','',sticker(buffer)+' · '+(labelAt(cfg,buffer)||'—')))
      legend.append(item)
    }
    for(const [j,input] of inputs.entries()){
      const val=cfg[kind][j],id=codeCells[kind][j]
      const error=!/^[\p{L}\p{N}]{1,3}$/u.test(val)||cfg[kind].some((x,t)=>x===val&&t!==j)
      input.setAttribute('aria-invalid',String(error))
      input.parentElement.classList.toggle('is-active',cursor===id)
      input.parentElement.classList.toggle('is-buf',cfg[kind+'Buffer']===id)
    }
    chosen.textContent=say('blind.chosen.'+kind,{sticker:sticker(cursor),letter:labelAt(cfg,cursor)||'—'})
    toBuffer.disabled=cursor===cfg[kind+'Buffer']
    toBuffer.textContent=say((toBuffer.disabled?'blind.isBuffer.':'blind.setBuffer.')+kind)
    try{
      validScheme(cfg)
      msg.textContent=say('blind.configured');msg.classList.remove('error');save.disabled=false
    }catch(e){msg.textContent=sayStored(e.message);msg.classList.add('error');save.disabled=true}
    viewer.set(cfg,{selected:cursor})
  }
  updateFaces()
}
