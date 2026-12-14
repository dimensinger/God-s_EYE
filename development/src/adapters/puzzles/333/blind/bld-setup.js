import {modal,btn,select,field,el,icon,toast} from '../../../../local/ui.js'
import {codeTitle,faces,names,palette,defaultScheme,validScheme,basis,kindOf,codeCells,sticker,labelAt,SPEFFZ,letterPlans,planOf} from './bld-cube.js'
import {scene} from './bld-scene.js'

const kinds={edge:'棱',corner:'角'}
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
  const root=modal.show('盲拧设置','bld-setup',()=>viewer?.close())
  const stage=el('div','bld-stage')
  const header=el('div','bld-stage-top')
  const bearing=el('div','bld-bearing')
  const reset=btn('复位视角',()=>viewer.reset(),'link')
  reset.prepend(icon('refresh'));reset.id='resetBlindView'
  header.append(bearing,reset)
  const canvas=el('div','bld-scene')
  const hint=el('p','bld-drag','拖动旋转 · 点击贴纸编辑 · 滚轮缩放')
  const controls=el('div','bld-faces')
  controls.setAttribute('aria-label','正视某一面')
  for(const f of faces){
    const key=btn(f,()=>viewer.face(f),'bld-face')
    key.title='正视 '+f+' 面'
    controls.append(key);faceKeys.push(key)
  }
  const legend=el('div','bld-buffers')
  stage.append(header,canvas,hint,controls,legend)
  const sidebar=el('div','bld-config')
  const title=el('div','bld-scheme-header')
  const plan=select([['speffz','Speffz'],['chichu','彳亍'],['custom','自定义']],planOf(cfg),value=>{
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
  plan.title='切换棱角两套字母，保持当前持方和缓冲不变'
  title.append(el('h3','','持方与缓冲块'),labeled('编码方案',plan))
  const top=select(faces.map(f=>[f,names[f]]),cfg.top,v=>{
    cfg.top=v
    if(faces.indexOf(v)%3===faces.indexOf(cfg.front)%3)cfg.front=faces.find(f=>faces.indexOf(f)%3!==faces.indexOf(v)%3)
    updateFaces()
  })
  top.id='bldTop'
  const front=select([],cfg.front,f=>{cfg.front=f;updateFaces()})
  front.id='bldFront'
  const fields=el('div','bld-fields')
  fields.append(labeled('顶色',top),labeled('前色',front))
  for(const name of Object.keys(kinds)){
    const sel=select([],null,id=>{
      cfg[name+'Buffer']=Number(id)
      cursor=Number(id);kind=name
      setInputs();refresh()
    })
    sel.id='bld'+(name==='edge'?'Edge':'Corner')+'Buffer'
    bufferControls[name]=sel
    fields.append(labeled(kinds[name]+'缓冲',sel))
  }
  const codes=el('div','bld-code-header')
  const modes=el('div','mode')
  for(const name of Object.keys(kinds)){
    const b=btn(kinds[name]+'编码',()=>{
      if(kind===name)return
      kind=name;cursor=cfg[name+'Buffer']
      setInputs();refresh()
    },'')
    b.dataset.group=name
    modes.append(b);tabs[name]=b
  }
  const resetCode=btn('恢复 Speffz',()=>{
    cfg[kind]=[...SPEFFZ]
    setInputs();refresh()
  },'link')
  resetCode.title='只恢复当前类别的 24 个字母'
  const asPicture=btn('按图设为黄顶红前',()=>{
    cfg.top='D';cfg.front='R';top.value=cfg.top;updateFaces()
  },'link')
  asPicture.id='useChiChuView'
  asPicture.title='匹配彳亍图的配色，保留当前缓冲块'
  codes.append(modes,resetCode,asPicture)
  const grid=el('div','bld-code-grid')
  const active=el('div','bld-active')
  const chosen=el('span','bld-chosen')
  const toBuffer=btn('设为缓冲',()=>{cfg[kind+'Buffer']=cursor;refresh()},'link')
  toBuffer.id='useBlindBuffer'
  active.append(chosen,toBuffer)
  const guide=el('p','bld-tip','每行从该面上方的棱或左上角开始，顺时针排列。可粘贴连续 24 个字母。')
  const footer=el('div','bld-bottom')
  const msg=el('span','bld-message')
  msg.setAttribute('role','status')
  const restore=btn('重置全部',()=>{
    remember();cfg=defaultScheme();kind='edge';cursor=cfg.edgeBuffer
    top.value=cfg.top;updateFaces();viewer.reset()
  },'link')
  const save=btn('保存设置',async()=>{
    const clean=validScheme(cfg)
    remember();await commit(clean,custom)
    modal.close();toast('已保存 · '+codeTitle(clean)+'，下次练习生效')
  },'primary')
  save.id='saveBlind'
  footer.append(restore,msg,btn('取消',()=>modal.close(),'light'),save)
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
        face.prepend(dot(colors[faces.indexOf(f)]));face.title='正视 '+f+' 面'
        grid.append(face)
      }
      const box=el('label','bld-cell')
      const position=el('small','',sticker(id))
      const input=el('input')
      input.type='text';input.value=cfg[kind][j];input.maxLength=6;input.autocomplete='off';input.spellcheck=false
      input.dataset.sticker=sticker(id)
      input.setAttribute('aria-label',kinds[kind]+' '+sticker(id)+' 编码')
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
    for(const f of faces)if(faces.indexOf(f)%3!==faces.indexOf(cfg.top)%3)front.add(new Option(names[f],f))
    front.value=cfg.front
    const cols=basis(cfg).colors
    faceKeys.forEach((b,i)=>b.replaceChildren(dot(cols[i]),faces[i]))
    bearing.replaceChildren()
    for(const [pos,n] of [[0,'顶'],[2,'前'],[1,'右']]){
      const line=el('span','',names[cols[pos]]+n)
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
    asPicture.textContent=asPicture.disabled?'已按图持方 · 黄顶红前':'按图设为黄顶红前'
    legend.replaceChildren()
    for(const name in kinds){
      const control=bufferControls[name],buffer=cfg[name+'Buffer']
      const options=codeCells[name].map(i=>new Option(sticker(i)+' · '+(labelAt(cfg,i)||'—'),String(i)))
      control.replaceChildren(...options);control.value=String(buffer)
      const item=btn(kinds[name]+'缓冲',()=>{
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
    chosen.textContent=kinds[kind]+'贴纸  '+sticker(cursor)+'  ·  '+(labelAt(cfg,cursor)||'—')
    toBuffer.disabled=cursor===cfg[kind+'Buffer']
    toBuffer.textContent=toBuffer.disabled?'当前'+kinds[kind]+'缓冲':'设为'+kinds[kind]+'缓冲'
    try{
      validScheme(cfg)
      msg.textContent='已配置 48 格';msg.classList.remove('error');save.disabled=false
    }catch(e){msg.textContent=e.message;msg.classList.add('error');save.disabled=true}
    viewer.set(cfg,{selected:cursor})
  }
  updateFaces()
}
