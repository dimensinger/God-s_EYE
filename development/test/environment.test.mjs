import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync,readFileSync} from 'node:fs'
import {sampleEnvironment,buildProfile,validProfile,applyEnvironment} from '../src/adapters/puzzles/333/vision/environment.js'
import {Engine} from '../src/adapters/puzzles/333/vision/engine.js'

const colors=[[220,215,200],[204,34,46],[23,155,68],[220,205,32],[241,110,25],[28,105,224]]
const profile={version:1,colors}
function face(c){
  const matrix=new Float32Array(9*22),tiles=new Uint8Array(27),grid=new Float32Array(54*6)
  for(let j=0;j<9;j++){
    const i=22*j,x=j%3-1,y=Math.floor(j/3)-1,s=27/(1-.0625*1.495)
    matrix[i]=.95;matrix[i+1]=95.5+x*s;matrix[i+2]=95.5+y*s;matrix[i+3+c]=1
    matrix[i+9]=-x*s/60;matrix[i+10]=-y*s/60;matrix[i+15]=1;matrix[i+16]=1
    matrix[i+18]=x;matrix[i+19]=y;matrix[i+20]=1;matrix[i+21]=j===4?.95:.01
    tiles.set(colors[c],j*3)
    grid[(18+j)*6+c]=.95
  }
  return {matrix,tiles,grid}
}
const frame=c=>{const row=face(c);return sampleEnvironment(row,row.grid)}
test('每帧每色只计一次，每个面都要有足够帧，六色满足后才能得到模板',()=>{
  const empty=buildProfile([])
  assert.equal(empty.profile,null)
  assert.deepEqual(empty.counts,[0,0,0,0,0,0])
  const samples=[]
  for(let c=0;c<6;c++){
    samples.push([...frame(c),...frame(c)])
    const status=buildProfile(samples)
    assert.equal(status.counts[c],1)
    assert.equal(status.profile,null)
    for(let i=1;i<status.required;i++)samples.push(frame(c))
  }
  const completed=buildProfile(samples)
  assert.deepEqual(completed.profile,profile)
  assert.ok(validProfile(JSON.parse(JSON.stringify(profile))))
  assert.equal(completed.counts[5],completed.required)
})
test('剔除混色面、冲突色心、格外噪声、暗部和不完整的几何证据',()=>{
  const row=face(4)
  assert.deepEqual(sampleEnvironment(row,null),[])
  const mixed=row.grid.slice()
  for(let j=0;j<3;j++){
    mixed[(18+j)*6+4]=0;mixed[(18+j)*6+5]=.95
  }
  assert.deepEqual(sampleEnvironment(row,mixed),[])
  const conflict=row.grid.slice()
  conflict[22*6+4]=0;conflict[22*6+3]=.95
  assert.deepEqual(sampleEnvironment(row,conflict),[])
  const out=row.matrix.slice()
  for(let j=0;j<5;j++)out[j*22+1]=-2
  assert.deepEqual(sampleEnvironment({...row,matrix:out},row.grid),[])
  row.tiles.fill(12)
  assert.deepEqual(sampleEnvironment(row,row.grid),[])
})
test('少数异常像素或异常帧不能带偏色样，重复、缺失、混淆色板无效',()=>{
  const row=face(0)
  row.tiles.set([245,146,140])
  assert.deepEqual(sampleEnvironment(row,row.grid),[[0,...colors[0]]])
  const samples=colors.flatMap((_,i)=>Array.from({length:6},()=>frame(i)))
  samples.push([[0,245,146,140]])
  assert.deepEqual(buildProfile(samples).profile,profile)
  for(const bad of [null,{}, {version:1,colors:[]}, {version:2,colors},
    {version:1,colors:colors.map((x,c)=>c===1?colors[4]:x)},
    {version:1,colors:colors.map((x,c)=>c===4?[200,NaN,180]:x)},
    {version:1,colors:colors.map((x,c)=>c===4?[203,44,39]:x)}])assert.equal(validProfile(bad),false)
})
test('标定只改两种有竞争的颜色，保留原始观测和概率总和',()=>{
  const row=face(4),m=row.matrix
  m[4]=.64;m[7]=.36
  assert.equal(applyEnvironment(row),row)
  const corrected=applyEnvironment(row,profile)
  assert.ok(corrected.matrix[7]>corrected.matrix[4])
  assert.ok(Math.abs(corrected.matrix[7]+corrected.matrix[4]-1)<1e-6)
  assert.ok(m[7]<m[4])
  assert.equal(corrected.tiles,row.tiles)
  for(let i=0;i<m.length;i++)if(i!==4&&i!==7)assert.equal(corrected.matrix[i],m[i])
  for(const rgb of [[230,70,38],[254,253,251],[32,15,4]]){
    row.tiles.set(rgb)
    assert.equal(applyEnvironment(row,profile),row)
  }
  row.tiles.set(colors[4]);m[4]=.96;m[7]=.04
  assert.equal(applyEnvironment(row,profile),row)
})
const file=name=>new URL('../assets/private/'+name,import.meta.url)
test('使用发行版 WASM 对已知投影的九格面及红橙投票进行采样',
     {skip:!existsSync(file('engine.wasm'))||!existsSync(file('bank.dat'))},async()=>{
  const engine=new Engine()
  await engine.start({bytes:name=>readFileSync(file(name))})
  for(let c=0;c<6;c++){
    const row=face(c)
    if(c===4)for(let i=0;i<row.matrix.length;i+=22){
      row.matrix[i+4]=.6;row.matrix[i+7]=.4
    }
    const grid=engine.grid(row)
    assert.ok(grid)
    assert.deepEqual(sampleEnvironment(row,grid),[[c,...colors[c]]])
  }
})
