from pathlib import Path
p=Path(__file__).parent/'web/app.js';s=p.read_text(encoding='utf8')
s=s.replace("const sample=()=>", "const asset=(s,suffix)=>'assets/'+(s.asset_prefix||'')+s.id+'_'+suffix;\nconst sample=()=>")
s=s.replace("assets/${s.id}_${full?'full.jpg':'rgb.png'}", "${asset(s,full?'full.jpg':'rgb.png')}")
s=s.replace('assets/${s.id}_mask_binary.png',"${asset(s,'mask_binary.png')}")
s=s.replace('assets/${s.id}_full.jpg',"${asset(s,'full.jpg')}")
s=s.replace('assets/${x.id}_rgb.png',"${asset(SAMPLES.find(s=>s.id===x.id),'rgb.png')}")
s=s.replace('alt="帧${x.id}"','alt="帧${x.id}" loading="lazy"')
p.write_text(s,encoding='utf8')
