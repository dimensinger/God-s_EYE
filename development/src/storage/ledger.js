import {zh} from '../core/stored-text.js'
import {defaultGroups,editGroups,checkedGroups,mergeGroups,checkMembership,visibleRow,nextNumbers,removalPlan,applyRemoval} from './practice-groups.js'
const catalogKey='practiceGroups'
const numberKey=id=>'groupNext:'+id
const G=1024**3
const DB='GodsEYE.modular.v1'
const defaults={limit:1,mode:'blind',model:'A',provider:'auto',record:true,live:true,showPoints:true,
  cameraSide:'left',wideNotation:'Rw',blockWrong:true,track:false}
const request=req=>new Promise((resolve,reject)=>{
  req.onsuccess=()=>resolve(req.result)
  req.onerror=()=>reject(req.error)
})
const commit=tx=>new Promise((resolve,reject)=>{
  tx.oncomplete=()=>resolve()
  tx.onabort=()=>reject(tx.error||Error(zh('store.aborted')))
  tx.onerror=()=>{}
})
// 用录像键统计实际保存的数量，不读出 Blob。检查、删除和切换分组共用同一个事务。
async function groupSnapshot(tx){
  const settings=tx.objectStore('settings')
  const [groups,rows,keys,cfg]=await Promise.all([
    request(settings.get(catalogKey)),request(tx.objectStore('rows').getAll()),
    request(tx.objectStore('media').getAllKeys()),request(settings.get('cfg'))
  ])
  return {groups:groups??defaultGroups(),rows,keys,cfg}
}

export const storedBytes=r=>(r.bytes||0)+(r.perception?.size||0)
export function space(bytes){
  if(bytes>G*.99)return (bytes/G).toFixed(2)+' GiB'
  if(bytes<1024*1024)return Math.ceil(bytes/1024)+' KiB'
  return (bytes/1024/1024).toFixed(1)+' MiB'
}

export class Ledger {
  async open(){
    const db=indexedDB.open(DB,1)
    db.onupgradeneeded=()=>{
      db.result.createObjectStore('rows',{keyPath:'record_id'})
      db.result.createObjectStore('media')
      db.result.createObjectStore('settings')
    }
    this.db=await request(db)
    this.db.onversionchange=()=>this.db.close()
    const cfg=await request(this.db.transaction('settings').objectStore('settings').get('cfg'))
    this.cfg={...defaults,...cfg}
    return this
  }
  async savedGroups(){
    return request(this.db.transaction('settings').objectStore('settings').get(catalogKey))
  }
  async listGroups(){return (await this.savedGroups())??defaultGroups()}
  async previewRemoval(group){
    const {groups,rows,keys}=await groupSnapshot(this.db.transaction(['rows','media','settings']))
    return removalPlan(groups,rows,keys,group)
  }
  async removeGroup(preview){
    const tx=this.db.transaction(['rows','media','settings'],'readwrite')
    const done=commit(tx)
    try{
      const {groups,rows,keys,cfg}=await groupSnapshot(tx)
      const result=applyRemoval(groups,rows,keys,preview)
      const records=tx.objectStore('rows'),media=tx.objectStore('media'),meta=tx.objectStore('settings')
      for(const id of result.ids){
        records.delete(id)
        media.delete(id)
      }
      const settings={...this.cfg,...cfg,activeGroup:result.next.id,mode:result.next.mode}
      meta.delete(numberKey(preview.group.id))
      meta.put(result.groups,catalogKey)
      meta.put(settings,'cfg')
      await done
      this.cfg=settings
      return result
    }catch(e){
      try{tx.abort()}catch{}
      await done.catch(()=>{})
      throw e
    }
  }
  async saveGroup(item,create){
    const tx=this.db.transaction('settings','readwrite'),settings=tx.objectStore('settings')
    const list=editGroups(await request(settings.get(catalogKey))??defaultGroups(),item,create)
    settings.put(list,catalogKey)
    await commit(tx)
    return list
  }
  async read(){
    const rows=await request(this.db.transaction('rows').objectStore('rows').getAll())
    return rows.sort((a,b)=>b.stopped_at-a.stopped_at||b.num-a.num).map(visibleRow)
  }
  async get(id){
    return visibleRow(await request(this.db.transaction('rows').objectStore('rows').get(id)))
  }
  async media(id) {
    return request(this.db.transaction('media').objectStore('media').get(id))
  }
  async insert(row){
    const tx=this.db.transaction(['rows','settings'],'readwrite')
    const meta=tx.objectStore('settings')
    const groups=await request(meta.get(catalogKey))??defaultGroups()
    const groupId=checkMembership(row,groups)
    const key=numberKey(groupId)
    const store=tx.objectStore('rows')
    const num=await request(meta.get('next'))||1
    const groupNum=await request(meta.get(key))||nextNumbers(await request(store.getAll())).get(groupId)||1
    const value={bytes:0,media:'none',analysis:'none',...row,num,groupId,groupNum}
    store.add(value)
    meta.put(num+1,'next');meta.put(groupNum+1,key)
    await commit(tx)
    return visibleRow(value)
  }
  async merge(rows,incoming=[]){
    const tx=this.db.transaction(['rows','settings'],'readwrite')
    const meta=tx.objectStore('settings'),store=tx.objectStore('rows')
    const existing=await request(store.getAll())
    const saved=await request(meta.get(catalogKey))
    const groups=!saved&&!existing.length&&incoming.length?checkedGroups(incoming):mergeGroups(saved??defaultGroups(),incoming)
    const modes=new Map(groups.map(g=>[g.id,g]))
    const seen=new Set(existing.map(r=>r.record_id))
    const next=nextNumbers(existing)
    const used=new Set()
    let num=await request(meta.get('next'))||1
    const add=[]
    for(const row of rows){
      if(seen.has(row.record_id))continue
      const id=checkMembership(row,modes)
      if(!used.has(id)){
        next.set(id,Math.max(next.get(id)||1,await request(meta.get(numberKey(id)))||1))
        used.add(id)
      }
      const groupNum=Math.max(next.get(id),row.groupNum||1)
      add.push({...row,groupId:id,num:num++,groupNum})
      next.set(id,groupNum+1)
      seen.add(row.record_id)
    }
    // 先完整校验再在同一事务中写入，避免分组与成绩只恢复一半。
    for(const row of add)store.add(row)
    for(const id of used)meta.put(next.get(id),numberKey(id))
    meta.put(groups,catalogKey)
    meta.put(num,'next')
    await commit(tx)
    return add.length
  }
  async update(id,patch){
    if(['groupId','puzzleId','mode','groupNum','num','initial','scramble'].some(k=>Object.hasOwn(patch,k)))throw Error(zh('store.moved'))
    const hasPoints=!!patch.perception?.size
    const tx=this.db.transaction(hasPoints?['rows','settings']:['rows'],'readwrite')
    const store=tx.objectStore('rows'),row=await request(store.get(id))
    if(!row)return
    if(hasPoints){
      const cfg=await request(tx.objectStore('settings').get('cfg'))||this.cfg
      const used=(await request(store.getAll())).reduce((sum,r)=>sum+storedBytes(r),0)
      // 诊断数据不得挤掉已保存的录像。空间不足时可在导出时从原片重算。
      if(row.media==='released'||row.keep===false||used-(row.perception?.size||0)+patch.perception.size>cfg.limit*G)
        patch={...patch,perception:null}
    }
    if(patch.media==='released')patch={...patch,perception:null}
    Object.assign(row,patch)
    try{
      store.put(row)
      await commit(tx)
    }catch(e){
      if(hasPoints&&patch.perception)return this.update(id,{...patch,perception:null})
      throw e
    }
    return row
  }
  // 同一事务中核对原解算，再只补姿态。不能把另一窗口的重算、判罚或分段覆盖回旧值。
  async addPose(original,viewTrace,side){
    const tx=this.db.transaction('rows','readwrite')
    const store=tx.objectStore('rows'),row=await request(store.get(original.record_id))
    if(!row||row.result?.viewTrace||row.analysis!==original.analysis||row.jobStarted!==original.jobStarted||
      row.initial!==original.initial||row.wrong||row.bytes!==original.bytes||
      JSON.stringify(row.result?.events)!==JSON.stringify(original.result?.events))
      throw Error(zh('store.stale'))
    row.result.viewTrace=viewTrace
    row.cameraSide??=side
    store.put(row)
    await commit(tx)
    return visibleRow(row)
  }
  // 分离成绩和录像。删旧片与保存新片同时提交，额度不足等失败不会先删掉用户已有的片子。
  async storeVideo(id,blob,health=null){
    if(!blob?.size)return this.update(id,{media:'failed',media_note:zh('media.empty')})
    const tx=this.db.transaction(['rows','media','settings'],'readwrite')
    const store=tx.objectStore('rows'),media=tx.objectStore('media')
    const data=await request(store.getAll())
    const cfg=await request(tx.objectStore('settings').get('cfg'))||this.cfg
    const row=data.find(r=>r.record_id===id)
    if(!row)return
    if(blob.size>cfg.limit*G){
      row.perception=null;row.media='released';row.media_note=zh('media.tooBig')
    }else{
      if(blob.size+(row.perception?.size||0)>cfg.limit*G)row.perception=null
      row.bytes=blob.size;row.media='ready'
      row.mime=blob.type;row.videoHealth=health
      media.put(blob,id)
    }
    store.put(row)
    this.evict(data,store,media,cfg.limit*G)
    await commit(tx)
    return row
  }
  evict(rows,store,media,limit){
    let bytes=rows.reduce((sum,r)=>sum+storedBytes(r),0)
    for(const row of rows.sort((a,b)=>a.num-b.num)){
      if(bytes<=limit)break
      if(!storedBytes(row))continue
      bytes-=storedBytes(row)
      row.perception=null
      if(!row.bytes){store.put(row);continue}
      media.delete(row.record_id)
      row.bytes=0;row.media='released';row.media_note=zh('media.cleaned')
      store.put(row)
    }
  }
  async configure(patch){
    const tx=this.db.transaction(['rows','media','settings'],'readwrite')
    const meta=tx.objectStore('settings')
    const cfg={...this.cfg,...await request(meta.get('cfg')),...patch}
    if('activeGroup' in patch){
      const groups=await request(meta.get(catalogKey))??defaultGroups()
      if(!groups.some(g=>g.id===cfg.activeGroup&&g.mode===cfg.mode))throw Error(zh('session.changed'))
    }
    if(!Number.isFinite(cfg.limit)||cfg.limit<.01||cfg.limit>2048)throw Error(zh('store.limit'))
    meta.put(cfg,'cfg')
    if('limit' in patch){
      const store=tx.objectStore('rows')
      this.evict(await request(store.getAll()),store,tx.objectStore('media'),cfg.limit*G)
    }
    await commit(tx)
    this.cfg=cfg
    return cfg
  }
  async remove(id,onlyVideo=false){
    const tx=this.db.transaction(['rows','media'],'readwrite')
    const store=tx.objectStore('rows')
    if(onlyVideo){
      const row=await request(store.get(id))
      if(row)store.put({...row,perception:null,media:'released',bytes:0,media_note:zh('media.deleted')})
    }else store.delete(id)
    tx.objectStore('media').delete(id)
    await commit(tx)
  }
}

// 浏览器禁止持久化时仍能计时、识别并导出手序，不在内存中常驻录像。
export class SessionLedger {
  constructor(){
    this.temporary=true
    this.cfg={...defaults,record:false}
    this.groups=defaultGroups()
    this.numbering=new Map()
    this.rows=new Map()
    this.next=1
  }
  async listGroups(){return structuredClone(this.groups)}
  async previewRemoval(group){
    return removalPlan(this.groups,[...this.rows.values()],[],group)
  }
  async removeGroup(preview){
    const result=applyRemoval(this.groups,[...this.rows.values()],[],preview)
    for(const id of result.ids)this.rows.delete(id)
    this.numbering.delete(preview.group.id)
    this.groups=result.groups
    Object.assign(this.cfg,{activeGroup:result.next.id,mode:result.next.mode})
    return structuredClone(result)
  }
  async saveGroup(item,create){
    this.groups=editGroups(this.groups,item,create)
    return this.listGroups()
  }
  async read(){return structuredClone([...this.rows.values()].reverse().map(visibleRow))}
  async get(id){return structuredClone(visibleRow(this.rows.get(id)))}
  async media(){return null}
  async insert(row){
    if(this.rows.has(row.record_id))throw Error(zh('store.exists'))
    const groupId=checkMembership(row,this.groups)
    const groupNum=this.numbering.get(groupId)||1
    this.numbering.set(groupId,groupNum+1)
    const value={bytes:0,media:'none',analysis:'none',...row,num:this.next++,groupId,groupNum}
    this.rows.set(row.record_id,structuredClone(value))
    return visibleRow(value)
  }
  async update(id,patch){
    if(['groupId','puzzleId','mode','groupNum','num','initial','scramble'].some(k=>Object.hasOwn(patch,k)))throw Error(zh('store.moved'))
    if(!this.rows.has(id))return
    return structuredClone(Object.assign(this.rows.get(id),structuredClone(patch)))
  }
  async configure(patch){Object.assign(this.cfg,patch,{record:false});return this.cfg}
  async remove(id){this.rows.delete(id)}
}

// 标签页异常退出时浏览器会释放锁，其他正在计算的窗口不会被误判为中断。
export function withJob(id,work,unavailable){
  if(!navigator.locks?.request)return work(false)
  return navigator.locks.request(DB+'.job.'+id,{ifAvailable:true},lock=>lock?work(true):unavailable?.())
}
