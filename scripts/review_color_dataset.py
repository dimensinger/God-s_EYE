"""多模态图像标注接入：生成不显示预测的检查图，写入逐图视觉标签。"""
import argparse,json,hashlib,shutil,csv
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np,cv2
CODES={'w':'white','y':'yellow','g':'green','b':'blue','r':'red','o':'orange','u':'uncertain'}
IDS={'white':0,'yellow':1,'green':2,'blue':3,'red':4,'orange':5,'uncertain':7}
def load(out):
 records=[]
 for line in (out/'candidates.jsonl').read_text().splitlines():
  try:records.append(json.loads(line))
  except json.JSONDecodeError:continue
 labels={}
 if (out/'visual_labels.jsonl').exists():
  for r in map(json.loads,(out/'visual_labels.jsonl').read_text().splitlines()):labels[r['id']]=r
 return records,labels

def bucket(r):
 f=r['features']
 if not f or r['mask_overlap']<.35:return 'uncertain'
 lab=np.array(f['lab']);rgb=np.array(f['rgb'],np.float32)
 if np.linalg.norm(lab[1:])<22:return 'white'
 hsv=cv2.cvtColor((rgb/255).reshape(1,1,3),cv2.COLOR_RGB2HSV)[0,0];h=hsv[0]
 if h<16 or h>=335:return 'red'
 if h<46:return 'orange'
 if h<83:return 'yellow'
 if h<177:return 'green'
 if h<285:return 'blue'
 return 'red'

def page(out,count=70):
 records,labels=load(out);existing={r['sha256'] for r in labels.values()};eligible=[r for r in labels.values() if r.get('mask_valid_pixels',0)>=25];counts=Counter(r['label'] for r in eligible);source_counts=Counter((r['label'],r['video']) for r in eligible);bins=defaultdict(list)
 for r in records:
  if r['id'] in labels or r['sha256'] in existing or r.get('mask_valid_pixels',0)<25:continue
  bins[bucket(r)].append(r)
 rng=np.random.default_rng(20261012+len(labels));selected=[]
 # 自动颜色信息仅用来安排需要补足的候选，最终标签由视觉检查输入。
 for name in CODES.values():
  need=max(0,500-counts[name])
  if not need:continue
  available=bins[name];rng.shuffle(available)
  take=min(len(available),max(3,round(count*need/sum(max(0,500-counts[n]) for n in CODES.values()))))
  by_source={video:[r for r in available if r['video']==video] for video in ['IMG_1912','finaltest']}
  chosen=[]
  for _ in range(take):
   videos=[video for video in by_source if by_source[video]]
   if not videos:break
   video=min(videos,key=lambda video:source_counts[(name,video)]+sum(r['video']==video for r in chosen))
   chosen.append(by_source[video].pop())
  selected.extend(chosen)
 if len(selected)>count:selected=selected[:count]
 rng.shuffle(selected)
 if not selected:raise ValueError('no unlabelled candidates')
 page_id=f'p{len(labels):05d}'
 mapping=[];cols=10;cell=128;rows=(len(selected)+cols-1)//cols;canvas=np.full((rows*cell,cols*cell,3),35,np.uint8)
 for i,r in enumerate(selected):
  im=cv2.imread(str(out/r['paths']['candidates']));target=cv2.imread(str(out/r['paths']['masks']),0)
  if im is None:raise ValueError('missing patch')
  scale=min(116/im.shape[1],99/im.shape[0]);size=(max(1,int(im.shape[1]*scale)),max(1,int(im.shape[0]*scale)));im=cv2.resize(im,size,interpolation=cv2.INTER_AREA)
  x=(i%cols)*cell+4;y=(i//cols)*cell+3;canvas[y:y+size[1],x:x+size[0]]=im
  # 目标mask只以小图标显示，避免标注把外接矩形角落的邻贴纸当目标。
  thumb=cv2.resize(target,(20,20),interpolation=cv2.INTER_NEAREST);canvas[y+82:y+102,x+96:x+116]=cv2.cvtColor(thumb,cv2.COLOR_GRAY2BGR)
  cv2.putText(canvas,f'{i:02d} {r["video"][0]} f{r["source_frame_id"]} s{r["facelet"]}',(x,y+117),cv2.FONT_HERSHEY_SIMPLEX,.34,(235,235,235),1)
  mapping.append(r)
 (out/'review'/f'{page_id}.json').write_text(json.dumps(mapping,indent=2))
 cv2.imwrite(str(out/'review'/f'{page_id}.jpg'),canvas,[cv2.IMWRITE_JPEG_QUALITY,97])
 print(json.dumps(dict(page=page_id,count=len(selected),path=str((out/'review'/f'{page_id}.jpg').resolve()),label_counts=dict(counts))))

def apply(out,page_id,codes):
 records=json.loads((out/'review'/f'{page_id}.json').read_text());codes=''.join(c for c in codes.lower() if not c.isspace())
 if len(codes)!=len(records) or any(c not in CODES for c in codes):raise ValueError(f'need {len(records)} codes from {list(CODES)}; got {len(codes)}')
 _,labels=load(out);hashes={r['sha256'] for r in labels.values()};added=[]
 with (out/'visual_labels.jsonl').open('a') as stream:
  for i,(record,code) in enumerate(zip(records,codes)):
   if record['id'] in labels:continue
   if record['sha256'] in hashes:continue
   label=CODES[code];directory=out/label;directory.mkdir(exist_ok=True)
   # 500真实图像/类；冗余视觉检查保留标签，但不挤入已满类别。
   row=dict(**record,label=label,color_id=IDS[label],annotation_source='assistant_multimodal_visual_review',review_page=page_id,review_tile=i)
   stream.write(json.dumps(row)+'\n');hashes.add(record['sha256']);added.append(row)
 stream.flush() if not stream.closed else None
 _,all_labels=load(out);counts=Counter(r['label'] for r in all_labels.values())
 # 按时间分散而不是前500，初次先保存所有已审图，最终构建每类500版本。
 for row in added:shutil.copy2(out/row['paths']['candidates'],out/row['label']/f'{row["id"]}.png')
 print(json.dumps(dict(added=len(added),counts=dict(counts)),ensure_ascii=False))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);sub=p.add_subparsers(dest='command',required=True)
 a=sub.add_parser('page');a.add_argument('--count',type=int,default=70)
 a=sub.add_parser('apply');a.add_argument('--page',required=True);a.add_argument('--codes',required=True)
 args=p.parse_args()
 if args.command=='page':page(args.output,args.count)
 else:apply(args.output,args.page,args.codes)
if __name__=='__main__':main()
