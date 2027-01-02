import {sayStored} from '../core/i18n.js'
import {$, el, icon, icons} from '../station/art.js'
export {$,el,icon,icons}
export const toast=message=>{
  clearTimeout(toast.timer)
  const owner=$('dialog')?.open?$('dialog'):document.body
  if($('toast').parentNode!==owner)owner.append($('toast'))
  $('toast').textContent=sayStored(message)
  $('toast').hidden=false
  toast.timer=setTimeout(()=>$('toast').hidden=true,4300)
}
export const btn=(label,fn,style='light')=>{
  const b=el('button',style,label)
  b.type='button'
  b.onclick=async e=>{
    try{await fn(e)}
    catch(error){toast(error.message)}
  }
  return b
}
export function field(title,node) {
  const label=el('label','input-field',title)
  label.append(node)
  return label
}
export const note=text=>el('p','note',text)
export const row=(...children)=>{
  const r=el('div','actions')
  r.append(...children)
  return r
}
export const select=(values,value,fn)=>{
  const s=el('select')
  for(const [v,text] of values)s.add(new Option(text,v))
  s.value=value
  if(fn)s.onchange=()=>fn(s.value)
  return s
}
export function check(title,value,fn){
  const label=el('label','check-field')
  const c=el('input')
  c.type='checkbox';c.checked=value
  if(fn)c.onchange=()=>fn(c.checked)
  label.append(c,document.createTextNode(title))
  return label
}
// 媒体元素在 close 或 seek 后仍可能排队请求片段。先让浏览器取消请求，再释放旧 Blob。
export function releaseMovie(url){
  if(url)setTimeout(()=>URL.revokeObjectURL(url),1000)
}
export function saveFile(blob,name){
  const url=URL.createObjectURL(blob)
  const link=el('a')
  link.href=url;link.download=name;link.click()
  setTimeout(()=>URL.revokeObjectURL(url),30000)
}
export const modal={
  get active(){return $('dialog').open},
  revision:0,
  cleanup:null,
  show(title,kind='',cleanup=null){
    this.revision++
    this.cleanup?.()
    this.cleanup=cleanup
    const d=$('dialog')
    d.className=kind;$('title').textContent=title
    $('content').replaceChildren()
    d.scrollTop=0
    if(!d.open)d.showModal()
    return $('content')
  },
  close(){
    this.revision++
    const d=$('dialog')
    this.cleanup?.()
    this.cleanup=null
    d.close();$('content').replaceChildren()
    document.activeElement?.blur()
  },
  bind(){
    $('dismiss').onclick=()=>this.close()
    $('dialog').oncancel=e=>{e.preventDefault();this.close()}
    $('dialog').onclick=e=>{
      const box=e.currentTarget.getBoundingClientRect()
      if(e.target===e.currentTarget&&(e.clientX<box.left||e.clientX>box.right||e.clientY<box.top||e.clientY>box.bottom))this.close()
    }
  }
}
