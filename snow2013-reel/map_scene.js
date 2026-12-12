// In-page drawing code for map.js (runs in Chromium).
const topo=window.TOPO;
const land0=topojson.feature(topo,topo.objects.countries);
const land={features:land0.features.filter(f=>{const b=d3.geoBounds(f);return b[1][1]>20&&b[0][1]<75&&b[0][0]>-30&&b[0][0]<90&&String(f.id)!=='010'})};
const isr=land.features.filter(f=>['376','275'].includes(String(f.id)));
const SCENE=window.SCENE;
const B=Object.assign({h:2.6,arrow:4.2,polar:5.5,russia:6.0,turkey:7.9,low:10.9,moist:12.9,snow:14.5,jer:0,gush:0,samaria:0.3,safed:3.2,golan:4.0,coast:7.7,samariaVal:'שלג כבד ועבה',coastVal:'גשמי זעף והצפות'},window.BEATS||{});
const proj = SCENE==='synoptic'
  ? d3.geoConicConformal().rotate([-34,0]).center([0,47]).parallels([35,60]).scale(1300).translate([540,1040])
  : d3.geoMercator().center([35.2,32.2]).scale(18000).translate([700,1080]);
const gp=d3.geoPath(proj);
const svg=document.getElementById('s');
const NS='http://www.w3.org/2000/svg';
const el=(t,a,p=svg)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);p.appendChild(e);return e};
const defs=el('defs',{});
defs.innerHTML='<radialGradient id="hi"><stop offset="0" stop-color="#6fb2ff" stop-opacity=".55"/><stop offset="1" stop-color="#6fb2ff" stop-opacity="0"/></radialGradient>'+
'<radialGradient id="lo"><stop offset="0" stop-color="#ff6b6b" stop-opacity=".0"/><stop offset=".6" stop-color="#9ad0ff" stop-opacity=".35"/><stop offset="1" stop-color="#9ad0ff" stop-opacity="0"/></radialGradient>'+
'<filter id="glow"><feGaussianBlur stdDeviation="6"/></filter>';
// graticule-ish ocean shimmer
el('rect',{x:0,y:0,width:1080,height:1920,fill:'#071427'});
const gLand=el('g',{});
land.features.forEach(f=>el('path',{d:gp(f),fill:'#1b2b44',stroke:'#2e4466','stroke-width':SCENE==='synoptic'?1:2.5},gLand));
isr.forEach(f=>el('path',{d:gp(f),fill:'#2b4166',stroke:'#7fb0ff','stroke-width':SCENE==='synoptic'?1.5:3},gLand));
const dyn=el('g',{});
const P=(lon,lat)=>proj([lon,lat]);
const ease=u=>u<=0?0:u>=1?1:0.5-0.5*Math.cos(Math.PI*u);
const clamp=u=>Math.max(0,Math.min(1,u));
function label(x,y,txt,size,op,cls='lbl',anchor='middle'){const t=el('text',{x,y,'font-size':size,'text-anchor':{end:'start',start:'end'}[anchor]||anchor,direction:'rtl',class:cls,opacity:op},dyn);t.textContent=txt;return t}
function curve(pts){ // Catmull-Rom through projected points
  const p=pts.map(q=>P(q[0],q[1]));let d='M'+p[0];
  for(let i=0;i<p.length-1;i++){const a=p[i-1]||p[i],b=p[i],c=p[i+1],e=p[i+2]||c;
    d+=' C'+[b[0]+(c[0]-a[0])/6,b[1]+(c[1]-a[1])/6]+' '+[c[0]-(e[0]-b[0])/6,c[1]-(e[1]-b[1])/6]+' '+c;}
  return d;}
// deterministic snow particles
const snow=[...Array(260)].map((_,i)=>{const r=Math.sin(i*12.9898)*43758.5453;return [r-Math.floor(r),(Math.sin(i*78.233)*43758.5453)%1]});
window.draw=function(t){
  dyn.innerHTML='';
  if(SCENE==='synoptic'){
    // 0 high (t 1.2), 1 polar arrow (3.5-8), 2 low (9.8), 3 moisture (11.5), 4 snow (12.5+)
    const hi=ease((t-B.h)/1.2), [hx,hy]=P(12,52);
    if(hi>0){el('circle',{cx:hx,cy:hy,r:260*hi,fill:'url(#hi)'},dyn);
      label(hx,hy+40,'H',140*hi,hi);label(hx,hy+110,'רמה ברומטרית',46,hi,'lbl sub');}
    const arrowPts=[[50,58.5],[44,53.5],[38,48],[34.5,40.5],[33.6,36.6]];
    const a=ease((t-B.arrow)/5.0);
    if(a>0){const pth=el('path',{d:curve(arrowPts),fill:'none',stroke:'#9fd4ff','stroke-width':26,'stroke-linecap':'round',opacity:.25,filter:'url(#glow)'},dyn);
      const L=pth.getTotalLength();
      const main=el('path',{d:curve(arrowPts),fill:'none',stroke:'#cfeaff','stroke-width':14,'stroke-linecap':'round','stroke-dasharray':L,'stroke-dashoffset':L*(1-a)},dyn);
      pth.setAttribute('stroke-dasharray',L);pth.setAttribute('stroke-dashoffset',L*(1-a));
      // flowing dashes
      el('path',{d:curve(arrowPts),fill:'none',stroke:'#ffffff','stroke-width':5,'stroke-dasharray':'18 40','stroke-dashoffset':-t*140,opacity:a>0.98?1:0},dyn);
      const tip=main.getPointAtLength(L*a), back=main.getPointAtLength(Math.max(0,L*a-30));
      const ang=Math.atan2(tip.y-back.y,tip.x-back.x)*180/Math.PI;
      const g=el('g',{transform:`translate(${tip.x},${tip.y}) rotate(${ang})`},dyn);el('path',{d:'M18,0 L-26,-26 L-14,0 L-26,26 Z',fill:'#cfeaff'},g);
      const [lx,ly]=P(47,59.2);label(lx-60,ly-30,'אוויר קוטבי',60,clamp((t-B.polar)/0.8));label(lx-60,ly+28,'מצפון רוסיה',40,clamp((t-B.russia)/0.8),'lbl sub');
      const [tx,ty]=P(33,40.5);label(tx-150,ty,'טורקיה',38,clamp((t-B.turkey)/0.8),'lbl sub');}
    const lo=ease((t-B.low)/1.2),[lx2,ly2]=P(32.6,34.4);
    if(lo>0){el('circle',{cx:lx2,cy:ly2,r:150*lo,fill:'url(#lo)'},dyn);
      for(let k=0;k<3;k++){el('path',{d:`M${lx2+ (50+k*35)*lo},${ly2} A${(50+k*35)*lo},${(50+k*35)*lo} 0 1,1 ${lx2},${ly2-(50+k*35)*lo}`,fill:'none',stroke:'#9ad0ff','stroke-width':4,opacity:.7*lo,transform:`rotate(${-t*40+k*50} ${lx2} ${ly2})`},dyn)}
      label(lx2,ly2+35,'L',100*lo,lo);label(lx2-200,ly2-20,'שקע קר',54,lo);}
    const m=ease((t-B.moist)/1.2);
    if(m>0){[[27,33.2],[25.5,34.4],[28.5,32.2]].forEach(([lo_,la],i)=>{const [x,y]=P(lo_,la),[x2,y2]=P(33.6,32.2+i*0.6);
        el('path',{d:`M${x},${y} Q${(x+x2)/2},${(y+y2)/2+40} ${x+(x2-x)*m},${y+(y2-y)*m}`,fill:'none',stroke:'#5fe0c8','stroke-width':8,'stroke-linecap':'round','stroke-dasharray':'16 18','stroke-dashoffset':-t*90,opacity:.9},dyn)});
      const [x,y]=P(26.5,31.8);label(x,y+40,'לחות מהים',46,m,'lbl sub');}
    const s=ease((t-B.snow)/1.5);
    if(s>0){const [cx,cy]=P(35.2,32.2);
      snow.forEach(([u,v],i)=>{const yy=cy-130+((v*260+t*60+i*7)%260),xx=cx-90+u*180;
        el('circle',{cx:xx,cy:yy,r:1.5+(i%3)*0.8,fill:'#fff',opacity:.85*s},dyn)});
      label(cx+190,cy+20,'שלג',80,s);}
  } else {
    const items=[[35.75,33.0,'רמת הגולן','עשרות ס״מ',B.golan,585,'#ffffff'],[35.5,32.96,'צפת והגליל','עשרות ס״מ',B.safed,735,'#ffffff'],
      [35.17,32.10,'השומרון ואריאל',B.samariaVal,B.samaria,885,'#ffffff'],[34.78,32.08,'מישור החוף',B.coastVal,B.coast,1035,'#5fe0c8'],
      [35.21,31.77,'ירושלים','\u206640–70\u2069 ס״מ',B.jer,1185,'#ffffff'],[35.12,31.65,'גוש עציון','קרוב למטר',B.gush,1335,'#ffffff']];
    items.forEach(([lo_,la,name,val,t0,ly,col])=>{const u=ease((t-t0)/0.7);if(u<=0)return;const [x,y]=P(lo_,la);
      el('circle',{cx:x,cy:y,r:14,fill:col,opacity:u},dyn);
      const ph=((t-t0)*45)%70;el('circle',{cx:x,cy:y,r:18+ph,fill:'none',stroke:col,'stroke-width':4,opacity:Math.max(0,.8-ph/70)},dyn);
      const lx=560;el('path',{d:`M${x},${y} L${lx+30},${ly+18}`,stroke:col,'stroke-width':3,opacity:.75*u,fill:'none'},dyn);
      const nt=label(lx,ly,name,40,u,'lbl nm','end');nt.setAttribute('opacity',1);const bb=nt.getBoundingClientRect();nt.setAttribute('opacity',u);
      const bub=el('rect',{x:bb.left-22,y:bb.top-6,width:bb.width+44,height:bb.height+12,rx:(bb.height+12)/2,fill:col==='#ffffff'?'#2f7bff':'#12a58c',opacity:u},dyn);dyn.insertBefore(bub,nt);
      label(lx,ly+60,val,42,u,'lbl','end').setAttribute('fill',col==='#ffffff'?'#bfe3ff':'#8ff0de');});
  }
};
