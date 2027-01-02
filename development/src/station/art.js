// 计时数字的笔画采用圆角等宽轨迹，在计时过程中只替换变化的字符。
import {say} from '../core/i18n.js'
export const $ = id => document.getElementById(id);
export function el(tag, cls, text) {
  const node=document.createElement(tag);
  if (cls) node.className=cls;
  if (text != null) node.textContent=text;
  return node;
}
const lines = {
  copy:'M9 8H19Q21 8 21 10V20Q21 22 19 22H9Q7 22 7 20V10Q7 8 9 8ZM4 16Q2 16 2 14V4Q2 2 4 2H14Q16 2 16 4V5',
  download:'M12 3V15M7 10L12 15L17 10M3 15V19Q3 21 5 21H19Q21 21 21 19V15',
  cam:'M5 6H14Q16 6 16 8V16Q16 18 14 18H5Q3 18 3 16V8Q3 6 5 6ZM16 10L21 7V17L16 14',
  settings:'M4 7H9M13 7H20M4 17H13M17 17H20M9 7A2 2 0 1 0 13 7A2 2 0 1 0 9 7M13 17A2 2 0 1 0 17 17A2 2 0 1 0 13 17',
  pen:'M4 20L5 15L16 4Q17 3 18 4L20 6Q21 7 20 8L9 19ZM14 6L18 10',
  refresh:'M5 9A7.5 7.5 0 0 1 18 7L20 10M20 5V10H15M19 15A7.5 7.5 0 0 1 6 17L4 14M4 19V14H9',
  history:'M3 5V10H8M4 10A8 8 0 1 1 5 17M12 7V12L15 14',
  close:'M6 6L18 18M6 18L18 6',
  play:'M6 4L19 12L6 20Z', pause:'M8 4V20M16 4V20',
  back:'M19 12H5M11 6L5 12L11 18',
  prev:'M6 5V19M18 5L9 12L18 19Z', next:'M18 5V19M6 5L15 12L6 19Z',
  ok:'M4 12L9 17L20 6',
  arrow:'M9 6L15 12L9 18',
  cube:'M12 2L21 7V17L12 22L3 17V7ZM3 7L12 12L21 7M12 12V22',
  signal:'M4 15V19M9 11V19M14 8V19M19 4V19',
};
function svg(name, attrs) {
  const s=document.createElementNS('http://www.w3.org/2000/svg',name);
  for (const [k,v] of Object.entries(attrs)) s.setAttribute(k,v);
  return s;
}
export function icon(name) {
  const s=svg('svg',{viewBox:'0 0 24 24','aria-hidden':'true',fill:'none',stroke:'currentColor',
    'stroke-width':1.8,'stroke-linecap':'round','stroke-linejoin':'round'});
  s.append(svg('path',{d:lines[name]}));return s;
}
export function icons(root=document) {
  root.querySelectorAll('i[data-icon]').forEach(i=>i.replaceChildren(icon(i.dataset.icon)));
}
const glyph={
  'D':'M10 9H27C45 9 54 22 54 41V59C54 79 45 91 27 91H10Z',
  'N':'M9 91V9L53 91V9',
  'F':'M11 91V9H54M11 49H46',
  '0':'M8 33C8 17 17 8 31 8S54 17 54 33V67C54 83 45 92 31 92S8 83 8 67Z',
  '1':'M14 23L35 8V92',
  '2':'M9 29C9 16 18 8 31 8C46 8 54 16 54 28C54 39 47 46 38 55L9 86V92H55',
  '3':'M9 9H53V13L28 46C44 44 55 53 55 69C55 84 46 92 31 92C16 92 8 85 7 73',
  '4':'M43 92V8H39L5 65V68H57',
  '5':'M52 9H13L10 48C19 42 26 41 33 42C47 42 55 51 55 66C55 84 45 92 31 92C17 92 9 84 7 74',
  '6':'M50 14C45 10 40 8 32 8C15 8 8 22 8 45V67C8 84 19 92 31 92C46 92 55 82 55 67C55 52 47 42 32 42C19 42 8 52 8 66',
  '7':'M7 9H55V13L22 92',
  '8':'M31 48C18 48 10 40 10 28C10 16 18 8 31 8C44 8 52 16 52 28C52 40 44 48 31 48C17 48 7 56 7 70C7 84 17 92 31 92C45 92 55 84 55 70C55 56 45 48 31 48',
  '9':'M12 86C17 90 22 92 30 92C47 92 54 78 54 55V33C54 16 43 8 31 8C16 8 7 18 7 33C7 48 15 58 30 58C43 58 54 48 54 34',
};
let prior='';
export function digits(text) {
  if (prior===text) return;
  const node=$('digits');
  if (prior.length!==text.length || prior.indexOf('.')!==text.indexOf('.')) {
    let x=0;
    const s=svg('svg',{'aria-hidden':'true'});
    for (const c of text) {
      if (c==='.' || c===':') {
        const points=svg('g',{fill:'currentColor'});
        for (const y of c==='.'?[90]:[35,71]) points.append(svg('circle',{cx:x+10,cy:y,r:6.6}));
        x+=20;s.append(points);
      } else {
        s.append(svg('path',{transform:'translate('+(x+3)+' 0)',stroke:'currentColor',
          'stroke-linecap':'round','stroke-linejoin':'round','stroke-width':10.7,fill:'none'}));
        x+=68;
      }
    }
    s.setAttribute('viewBox','0 0 '+x+' 100');
    node.replaceChildren(s);
    prior='';
  }
  for(let i=0;i<text.length;i++){
    if(prior[i]!==text[i] && glyph[text[i]]) node.firstChild.children[i].setAttribute('d',glyph[text[i]]);
  }
  node.setAttribute('aria-label',text);
  prior=text;
}
export const colors={U:'#ffffff',R:'#eb4b48',F:'#0ca675',D:'#ffd34c',L:'#ff8c35',B:'#346bf0'};

function face(state,letter,transform,order) {
  const g=svg('g',{transform});
  const pos='URFDLB'.indexOf(letter)*order*order, step=30/order;
  g.append(svg('rect',{x:-.3,y:-.3,width:30.6,height:30.6,rx:1.3,fill:'#21334c'}));
  for (let i=0;i<order*order;i++) {
    g.append(svg('rect',{x:step*((i%order)+.048),y:step*(Math.floor(i/order)+.048),width:step*.904,height:step*.904,
      rx:step*.123,fill:colors[state[pos+i]]||'#bccbe0'}));
  }
  return g;
}
export function cube(state,flat=false,order=3) {
  const s=svg('svg',{viewBox:flat?'-1 -1 128 96':'-1 -1 63 68',role:'img',
    'aria-label':flat?say('model.netWg'):say('model.cubeWg')});
  if(!flat) {
    s.append(face(state,'U','matrix(1 .48 -1 .48 30.5 1)',order),
      face(state,'F','matrix(1 .48 0 1.15 .5 15.4)',order),
      face(state,'R','matrix(1 -.48 0 1.15 30.5 29.8)',order));
  } else {
    for(const [letter,x,y] of [['U',1,0],['L',0,1],['F',1,1],['R',2,1],['B',3,1],['D',1,2]]) {
      s.append(face(state,letter,'translate('+x*32+' '+y*32+')',order));
    }
  }
  return s;
}
export function trend(rows) {
  const values=rows.filter(r=>!r.dnf).slice(0,30).reverse().map(r=>r.duration_ms);
  if(values.length<3) return null;
  const max=Math.max(...values),min=Math.min(...values);
  const points=values.map((v,i)=>[5+i*150/(values.length-1),43-35*(v-min)/Math.max(1,max-min)]);
  const s=svg('svg',{viewBox:'0 0 160 50',role:'img','aria-label':say('stats.trendLabel',{n:values.length})});
  s.append(svg('polyline',{points:points.join(' '),fill:'none',stroke:'currentColor','stroke-width':2.2,
    'stroke-linecap':'round','stroke-linejoin':'round'}));
  const [cx,cy]=points.at(-1);
  s.append(svg('circle',{cx,cy,r:4,fill:'currentColor'}));
  return s;
}
