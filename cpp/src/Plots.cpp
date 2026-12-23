// -----------------------------------------------------------------------------
//  Plots.cpp -- plots.html: the run on one page, no dependencies.  The solver
//  writes the data (residual history, mesh, cell fields) as JSON into a page
//  whose script draws the charts: residuals and monitors against iteration,
//  axial and radial profiles, 2D maps.  Hover reads the values (arrow keys on
//  a focused chart), every chart has a table view and an SVG download.
//  Colours: the validated categorical order, an ordinal blue ramp for the
//  radial levels, a one-hue sequential ramp for the maps; dark mode follows
//  the system setting.
// -----------------------------------------------------------------------------
#include "bf2d/Output.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <sstream>

#include "bf2d/Constants.hpp"
#include "bf2d/Logging.hpp"

namespace bf2d {

namespace {

const char kPage[] = R"PAGE(<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>bf2d plots</title><style>
.viz-root{color-scheme:light;--surface-1:#fff;--page:#f9f9f9;--text-primary:#191919;--text-secondary:#666;--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.1);
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--o1:#84b9f3;--o2:#519ced;--o3:#257de0;--o4:#1b64be;--o5:#0f4a96}
@media (prefers-color-scheme:dark){.viz-root{color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.1);
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--o1:#1757ac;--o2:#2370cd;--o3:#338ced;--o4:#6aabf1;--o5:#b6d5f8}}
body{margin:0;background:var(--page);color:var(--text-primary);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
#app{max-width:1560px;margin:0 auto;padding:24px}h1{font-size:20px;margin:0 0 2px}h2{font-size:16px;margin:28px 0 10px}h3{font-size:14px;font-weight:600;margin:0}
.sub{color:var(--text-secondary);font-size:12px;margin:0 0 6px}.grid{display:flex;flex-wrap:wrap;gap:16px;align-items:flex-start}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:14px 16px;max-width:100%;box-sizing:border-box}
.card svg{display:block;max-width:100%;height:auto;outline:none}.card svg:focus-visible{outline:2px solid var(--text-secondary);outline-offset:2px}
.leg{display:flex;flex-wrap:wrap;gap:2px 14px;font-size:12px;color:var(--text-secondary);margin:4px 0 6px}
.leg i,.tip i{display:inline-block;width:14px;height:2px;border-radius:1px;vertical-align:middle;margin-right:6px}
.tools{display:flex;gap:12px;align-items:flex-start;margin-top:6px;font-size:12px}summary{color:var(--text-secondary);cursor:pointer}
button{font:inherit;font-size:12px;color:var(--text-secondary);background:none;border:1px solid var(--border);border-radius:6px;padding:1px 8px;cursor:pointer}
.tbl{max-height:320px;overflow:auto;margin-top:6px}table{border-collapse:collapse;font-size:11px;font-variant-numeric:tabular-nums}
td,th{padding:2px 8px;text-align:right;border-bottom:1px solid var(--grid)}th{color:var(--text-secondary);font-weight:500;position:sticky;top:0;background:var(--surface-1)}
.tip{position:fixed;display:none;pointer-events:none;background:var(--surface-1);border:1px solid var(--border);border-radius:6px;padding:6px 10px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.18);z-index:9}
.tip .th{color:var(--text-secondary);margin-bottom:2px}.tip b{font-weight:600;margin-right:6px}.tip span{color:var(--text-secondary)}
</style></head><body class="viz-root"><div id="app"></div><script>
const D=/*DATA*/;
)PAGE" R"PAGE(
const NS='http://www.w3.org/2000/svg',app=document.getElementById('app'),L=Math.log10;
function el(v,t,a,p){const e=v?document.createElementNS(NS,t):document.createElement(t);for(const k in a)k=='text'?e.textContent=a[k]:e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
const h=(t,a={},p)=>el(0,t,a,p),s=(t,a={},p)=>el(1,t,a,p),ok=v=>v!=null&&isFinite(v);
const fmt=v=>!ok(v)?'–':(Math.abs(v)>=1e5||(v!=0&&Math.abs(v)<1e-2))?v.toExponential(2):String(+v.toPrecision(4));
function nice(a,b,n){const st=Math.pow(10,Math.floor(L((b-a)/n))),e=(b-a)/n/st,k=st*(e>5?10:e>2?5:e>1?2:1),lo=Math.floor(a/k+1e-9)*k,hi=Math.ceil(b/k-1e-9)*k,t=[];for(let v=lo;v<=hi+k/2;v+=k)t.push(+v.toPrecision(10));return{lo,hi,t}}
const tip=h('div',{class:'tip',role:'status'},document.body);let C;
function showTip(ev,head,rows){tip.replaceChildren();h('div',{class:'th',text:head},tip);for(const[c,v,n]of rows){const r=h('div',{},tip);if(c)h('i',{style:'background:'+c},r);h('b',{text:v},r);h('span',{text:n},r)}
 tip.style.display='block';tip.style.left=Math.min(ev.clientX+14,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=Math.min(ev.clientY+14,innerHeight-tip.offsetHeight-8)+'px'}
const hide=g=>{g.replaceChildren();tip.style.display='none'};
function card(sec,o,cls){const c=h('div',{class:'card '+(cls||'')},sec);h('h3',{text:o.title},c);if(o.sub)h('p',{class:'sub',text:o.sub},c);return c}
function frame(c,W,H,o){const v=s('svg',{viewBox:`0 0 ${W} ${H}`,width:W,height:H,tabindex:0,role:'img','aria-label':o.title,'font-family':'system-ui,-apple-system,Segoe UI,sans-serif','font-size':11},c);s('rect',{width:W,height:H,fill:C.surface},v);return v}
const txt=(g,x,y,t,a={})=>s('text',Object.assign({x,y,fill:C.text2,text:t},a),g);
function tools(c,svg,o,fill){const b=h('div',{class:'tools'},c);h('button',{text:'Download SVG'},b).onclick=()=>{const a=h('a',{href:URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(svg)],{type:'image/svg+xml'})),download:o.id+'.svg'});a.click()};
 const d=h('details',{},b);h('summary',{text:'Table'},d);d.ontoggle=()=>{if(d.open&&d.children.length<2)fill(h('div',{class:'tbl'},d))}}
function line(sec,o){
 const c=card(sec,o,o.small?'small':''),V=o.vert,W=o.small?300:V?360:560,H=o.small?170:V?500:300,M={l:58,r:16,t:10,b:40},T=o.t,pw=W-M.l-M.r,ph=H-M.t-M.b;
 if(o.ser.length>1){const l=h('div',{class:'leg'},c);for(const q of o.ser){const i=h('span',{},l);h('i',{style:'background:'+q.c},i);i.append(q.n)}}
 let lo=Infinity,hi=-Infinity,vt;for(const q of o.ser)for(const v of q.v)if(ok(v)&&(!o.log||v>0)){lo=Math.min(lo,v);hi=Math.max(hi,v)}
 if(o.range)[lo,hi]=o.range;for(const[r]of o.refs||[]){lo=Math.min(lo,r);hi=Math.max(hi,r)}if(!(hi>lo)){lo-=1;hi+=1}
 if(o.log){lo=Math.pow(10,Math.floor(L(lo)));hi=Math.pow(10,Math.ceil(L(hi)));const st=Math.max(1,Math.ceil(L(hi/lo)/6));vt=[];for(let e=L(lo);e<=L(hi)+1e-9;e+=st)vt.push(Math.pow(10,e))}
 else{const n=nice(lo,hi,V?4:5);[lo,hi,vt]=[n.lo,n.hi,n.t]}
 const tl=T[0],th=T[T.length-1],fv=v=>o.log?(L(v)-L(lo))/(L(hi)-L(lo)):(v-lo)/(hi-lo),ft=t=>(t-tl)/(th-tl||1),P=(t,v)=>V?[M.l+fv(v)*pw,M.t+(1-ft(t))*ph]:[M.l+ft(t)*pw,M.t+(1-fv(v))*ph];
 const svg=frame(c,W,H,o),lab=v=>o.log?'1e'+Math.round(L(v)):fmt(v);
 for(const v of vt){const[x,y]=P(tl,v);if(V){s('line',{x1:x,x2:x,y1:M.t,y2:M.t+ph,stroke:C.grid},svg);txt(svg,x,H-M.b+15,lab(v),{'text-anchor':'middle'})}
  else{s('line',{x1:M.l,x2:M.l+pw,y1:y,y2:y,stroke:C.grid},svg);txt(svg,M.l-6,y+4,lab(v),{'text-anchor':'end'})}}
 for(const t of nice(tl,th,V?6:5).t.filter(t=>t>=tl&&t<=th)){const[x,y]=P(t,lo);V?txt(svg,M.l-6,y+4,fmt(t),{'text-anchor':'end'}):txt(svg,x,H-M.b+15,fmt(t),{'text-anchor':'middle'})}
 s('line',V?{x1:M.l,x2:M.l,y1:M.t,y2:M.t+ph,stroke:C.axis}:{x1:M.l,x2:M.l+pw,y1:M.t+ph,y2:M.t+ph,stroke:C.axis},svg);
 const tt=o.tl+(o.tu?','+o.tu:'');txt(svg,M.l+pw/2,H-6,V?o.vl:tt,{'text-anchor':'middle'});txt(svg,0,0,V?tt:o.vl,{'text-anchor':'middle',transform:`translate(13 ${M.t+ph/2}) rotate(-90)`});
 for(const[r,n]of o.refs||[]){const y=P(tl,r)[1];s('line',{x1:M.l,x2:M.l+pw,y1:y,y2:y,stroke:C.axis},svg);txt(svg,M.l+pw-4,y-4,n,{'text-anchor':'end'})}
 for(const q of o.ser){let d='',pen=0;q.v.forEach((v,k)=>{if(!ok(v)||(o.log&&v<=0)){pen=0;return}const[x,y]=P(T[k],v);d+=(pen?'L':'M')+x.toFixed(1)+' '+y.toFixed(1);pen=1});
  s('path',{d,fill:'none',stroke:q.c,'stroke-width':2,'stroke-linejoin':'round','stroke-linecap':'round'},svg)}
 const g=s('g',{},svg),hit=s('rect',{x:M.l,y:M.t,width:pw,height:ph,fill:'transparent'},svg);let cur=-1;
 const near=t=>{let a=0,b=T.length-1;while(b-a>1){const m=(a+b)>>1;T[m]<t?a=m:b=m}return Math.abs(T[a]-t)<=Math.abs(T[b]-t)?a:b};
 const show=(k,ev)=>{cur=k;g.replaceChildren();const[x,y]=P(T[k],lo);s('line',V?{x1:M.l,x2:M.l+pw,y1:y,y2:y,stroke:C.axis}:{x1:x,x2:x,y1:M.t,y2:M.t+ph,stroke:C.axis},g);
  const rows=o.ser.map(q=>{const v=q.v[k];if(ok(v)&&(!o.log||v>0)){const[a,b]=P(T[k],v);s('circle',{cx:a,cy:b,r:4,fill:q.c,stroke:C.surface,'stroke-width':2},g)}return[o.ser.length>1&&q.c,fmt(v)+(o.vu||''),o.ser.length>1?q.n:'']});
  showTip(ev,o.tl+' '+fmt(T[k])+(o.tu||''),rows)};
 hit.onpointermove=ev=>{const r=svg.getBoundingClientRect(),f=W/r.width,px=(ev.clientX-r.left)*f,py=(ev.clientY-r.top)*f;show(near(V?tl+(1-(py-M.t)/ph)*(th-tl):tl+(px-M.l)/pw*(th-tl)),ev)};
 hit.onpointerleave=svg.onblur=()=>hide(g);
 svg.onkeydown=ev=>{const d={ArrowRight:1,ArrowUp:1,ArrowLeft:-1,ArrowDown:-1}[ev.key];if(!d)return;ev.preventDefault();const k=Math.max(0,Math.min(T.length-1,(cur<0?0:cur)+d*Math.max(1,Math.round(T.length/100))));
  const r=svg.getBoundingClientRect(),[x,y]=P(T[k],lo),f=r.width/W;show(k,{clientX:r.left+(V?M.l+pw:x)*f,clientY:r.top+(V?y:M.t+ph/2)*f})};
 tools(c,svg,o,d=>{const tb=h('table',{},d),hr=h('tr',{},h('thead',{},tb)),st=Math.max(1,Math.ceil(T.length/250)),bd=h('tbody',{},tb);h('th',{text:o.tl+(o.tu||'')},hr);o.ser.forEach(q=>h('th',{text:q.n},hr));
  for(let k=0;k<T.length;k+=st){const r=h('tr',{},bd);h('td',{text:fmt(T[k])},r);o.ser.forEach(q=>h('td',{text:fmt(q.v[k])},r))}if(st>1)h('p',{class:'sub',text:`Every ${st}th row; history.csv has them all.`},d)})}
)PAGE" R"PAGE(
function map(sec,o){
 const c=card(sec,o,'map'),{nr,nz,rf,zf,act}=D.m,R=rf[nr],Z=zf[nz],ph=460,pw=Math.max(40,Math.round(ph*R/Z)),M={l:40,r:72,t:10,b:38},W=pw+M.l+M.r,H=ph+M.t+M.b;
 let lo=Infinity,hi=-Infinity;o.v.forEach((v,k)=>{if(act[k]&&ok(v)){lo=Math.min(lo,v);hi=Math.max(hi,v)}});if(!(hi>lo))hi=lo+1;
 const n=C.ramp.length-1,col=v=>{const x=Math.max(0,Math.min(1,(v-lo)/(hi-lo)))*n,i=Math.min(n-1,Math.floor(x)),f=x-i,a=C.ramp[i],b=C.ramp[i+1];return`rgb(${[0,1,2].map(j=>Math.round(a[j]+(b[j]-a[j])*f))})`};
 const cv=h('canvas',{width:pw*2,height:ph*2}),cx=cv.getContext('2d');
 for(let j=0;j<nz;j++)for(let i=0;i<nr;i++){const k=j*nr+i;if(!act[k]||!ok(o.v[k]))continue;cx.fillStyle=col(o.v[k]);const x0=rf[i]/R*pw*2,y0=(1-zf[j+1]/Z)*ph*2;cx.fillRect(x0,y0,rf[i+1]/R*pw*2-x0+.6,(1-zf[j]/Z)*ph*2-y0+.6)}
 const svg=frame(c,W,H,o),X=r=>M.l+r/R*pw,Y=z=>M.t+(1-z/Z)*ph;s('image',{href:cv.toDataURL(),x:M.l,y:M.t,width:pw,height:ph},svg);
 for(const r of nice(0,R,2).t.filter(r=>r<=R+1e-9))txt(svg,X(r),H-M.b+15,fmt(r),{'text-anchor':'middle'});
 for(const z of nice(0,Z,6).t.filter(z=>z<=Z+1e-9))txt(svg,M.l-6,Y(z)+4,fmt(z),{'text-anchor':'end'});
 s('line',{x1:M.l,x2:M.l,y1:M.t,y2:M.t+ph,stroke:C.axis},svg);txt(svg,M.l+pw/2,H-6,'r, m',{'text-anchor':'middle'});txt(svg,0,0,'z, m',{'text-anchor':'middle',transform:`translate(11 ${M.t+ph/2}) rotate(-90)`});
 const gr=s('linearGradient',{id:'g_'+o.id,x1:0,y1:1,x2:0,y2:0},s('defs',{},svg));C.rampHex.forEach((x,i)=>s('stop',{offset:i/n,'stop-color':x},gr));
 const bx=M.l+pw+18;s('rect',{x:bx,y:M.t,width:10,height:ph,fill:`url(#g_${o.id})`,rx:2},svg);
 for(const v of nice(lo,hi,4).t.filter(v=>v>=lo&&v<=hi))txt(svg,bx+15,M.t+(1-(v-lo)/(hi-lo))*ph+4,fmt(v));
 const g=s('g',{},svg),hit=s('rect',{x:M.l,y:M.t,width:pw,height:ph,fill:'transparent'},svg),bs=(a,v)=>{let i=0;while(i<a.length-2&&a[i+1]<=v)i++;return i};
 hit.onpointermove=ev=>{const r=svg.getBoundingClientRect(),f=W/r.width,rr=((ev.clientX-r.left)*f-M.l)/pw*R,zz=(1-((ev.clientY-r.top)*f-M.t)/ph)*Z,i=bs(rf,rr),j=bs(zf,zz),k=j*nr+i;
  g.replaceChildren();if(!act[k]||!ok(o.v[k])){tip.style.display='none';return}
  s('rect',{x:X(rf[i]),y:Y(zf[j+1]),width:X(rf[i+1])-X(rf[i]),height:Y(zf[j])-Y(zf[j+1]),fill:'none',stroke:C.text,'stroke-width':1.5},g);
  showTip(ev,`r ${fmt((rf[i]+rf[i+1])/2)} m · z ${fmt((zf[j]+zf[j+1])/2)} m`,[[0,fmt(o.v[k])+' '+o.unit,o.title]])};
 hit.onpointerleave=()=>hide(g);tools(c,svg,o,d=>h('p',{class:'sub',text:'Every cell, with r, z and all fields: fields.csv in this folder.'},d))}
function build(){
 const cs=getComputedStyle(document.body),g=n=>cs.getPropertyValue(n).trim(),dark=matchMedia('(prefers-color-scheme: dark)').matches,
  ramp=['#cce3fd','#b6d5f8','#9dc8f7','#84b9f3','#6aabf1','#519ced','#338ced','#257de0','#2370cd','#1b64be','#1757ac','#0f4a96','#0e3d7e'];
 C={surface:g('--surface-1'),text:g('--text-primary'),text2:g('--text-secondary'),grid:g('--grid'),axis:g('--axis'),s:[1,2,3,4,5,6].map(i=>g('--s'+i)),o:[1,2,3,4,5].map(i=>g('--o'+i)),rampHex:dark?ramp.slice().reverse():ramp};
 C.ramp=C.rampHex.map(x=>[1,3,5].map(i=>parseInt(x.slice(i,i+2),16)));app.replaceChildren();
 const{nr,nz,rf,zf,act}=D.m,F=D.f,Hh=D.h,it=Hh.it,rc=rf.slice(0,nr).map((r,i)=>(r+rf[i+1])/2),zc=zf.slice(0,nz).map((z,j)=>(z+zf[j+1])/2),A=i=>rf[i+1]**2-rf[i]**2;
 const cols=zc.map((_,j)=>{const a=[];for(let i=0;i<nr;i++)if(act[j*nr+i])a.push(i);if(!a.length)return null;const w=rf[a[a.length-1]+1]/2;return[a[0],a.reduce((m,i)=>Math.abs(rc[i]-w)<Math.abs(rc[m]-w)?i:m),a[a.length-1]]});
 const at=(v,p)=>zc.map((_,j)=>cols[j]?v[j*nr+cols[j][p]]:null),pos=['Centre','Mid-radius','Wall'],three=v=>pos.map((n,q)=>({n,v:at(v,q),c:C.s[q]}));
 const sec=f=>zc.map((_,j)=>{let a=0,w=0;for(let i=0;i<nr;i++)if(act[j*nr+i]&&ok(f[j*nr+i])){a+=f[j*nr+i]*A(i);w+=A(i)}return w?a/w:null});
 const fe=['Fe2O3','Fe3O4','FeO','Fe'],met=F.met.map((v,k)=>fe.reduce((x,m)=>x+F[m][k],0)>1?v:null),eta=F.CO.map((v,k)=>v+F.CO2[k]>0?F.CO2[k]/(v+F.CO2[k])*100:null),Z={t:zc,tl:'z',tu:' m',vert:1};
 let TR=[Infinity,-Infinity];for(const k of['Tg','Ts'])F[k].forEach((v,q)=>{if(act[q]&&ok(v)){TR[0]=Math.min(TR[0],v);TR[1]=Math.max(TR[1],v)}});
 h('h1',{text:'bf2d · '+D.case},app);h('p',{class:'sub',text:`${D.converged?'Converged':'Not converged'} in ${D.iterations} iterations · hot metal ${fmt(D.tpd)} t/day at ${fmt(D.hmt)} °C · z is height above the domain floor, r = 0 the furnace axis`},app);
 const S=t=>{const x=h('section',{},app);h('h2',{text:t},x);return h('div',{class:'grid'},x)};let G=S('Convergence');
 line(G,{id:'residuals',title:'Residuals',sub:`Log scale. Converged below ${D.tol}, with the energy transient below ${D.ttol}`,t:it,tl:'Iteration',vl:'Residual',log:1,refs:[[D.tol,'residual tolerance'],[D.ttol,'transient tolerance']],
  ser:[['Continuity','continuity'],['Gas energy','gas_energy'],['Solid energy','solid_energy'],['Species','species'],['Solid phases','solid'],['Energy transient','transient']].map(([n,k],q)=>({n,v:Hh[k],c:C.s[q]}))});
 for(const[n,u,k]of[['Top gas temperature','°C','T_top'],['Gas utilisation η_CO','%','eta_CO'],['Pressure drop','bar','dP'],['Iron and slag leaving the floor','°C','T_floor'],['Mean solid temperature','°C','mean_Ts']])
  line(G,{id:'monitor_'+k,title:n,sub:u,small:1,t:it,tl:'Iteration',vl:u,vu:' '+u,ser:[{n,v:Hh[k].map(v=>k=='T_floor'&&!v?null:v),c:C.s[0]}]});
 G=S('Temperature');
 for(const[k,n]of[['Tg','Gas temperature'],['Ts','Solid temperature']])line(G,{id:k+'_axial',title:n+' along the height',sub:'°C at the centre, mid-radius and wall',...Z,vl:'°C',vu:' °C',range:TR,ser:three(F[k])});
 const top=zc[cols.reduce((m,c,j)=>c?j:m,0)],js=[0,1,2,3,4].map(q=>{const z=D.zt+(0.95*top-D.zt)*q/4;return zc.reduce((m,c,j)=>cols[j]&&Math.abs(c-z)<Math.abs(zc[m]-z)?j:m,0)});
 for(const[k,n]of[['Tg','Gas temperature'],['Ts','Solid temperature']])line(G,{id:k+'_radial',title:n+' across the radius',sub:'°C at five heights, tuyeres to stock line',t:rc,tl:'r',tu:' m',vl:'°C',vu:' °C',range:TR,
  ser:js.map((j,q)=>({n:'z '+zc[j].toFixed(1)+' m',v:rc.map((_,i)=>act[j*nr+i]?F[k][j*nr+i]:null),c:C.o[q]}))});
 G=S('Pressure and gas');
 line(G,{id:'P_axial',title:'Pressure along the height',sub:'bar absolute',...Z,vl:'bar',vu:' bar',ser:three(F.P)});
 line(G,{id:'eta_axial',title:'Gas utilisation η_CO along the height',sub:'CO2 / (CO + CO2), %',...Z,vl:'%',vu:' %',ser:three(eta)});
 line(G,{id:'gas_axial',title:'Gas composition along the height',sub:'Section mean, mol %',...Z,vl:'mol %',vu:' %',ser:['CO','CO2','H2','H2O','N2'].map((n,q)=>({n,v:sec(F[n]),c:C.s[q]}))});
 G=S('Iron');
 line(G,{id:'iron_state',title:'Where the iron is along the height',sub:'Share of the section\'s iron in each phase, %',...Z,vl:'% of the iron',vu:' %',range:[0,100],
  ser:fe.map((n,q)=>({n:n=='Fe'?'Fe (metal)':n,v:zc.map((_,j)=>{let a=0,t=0;for(let i=0;i<nr;i++){const k=j*nr+i;if(!act[k])continue;a+=F[n][k]*A(i);t+=fe.reduce((x,m)=>x+F[m][k],0)*A(i)}return t>0?a/t*100:null}),c:C.s[q]}))});
 line(G,{id:'met_axial',title:'Metallization along the height',sub:'% of the iron as metal; blank where the bed holds no iron',...Z,vl:'%',vu:' %',range:[0,100],ser:three(met)});
 G=S('Maps');
 for(const[k,n,u]of[['Tg','Gas temperature','°C'],['Ts','Solid temperature','°C'],['P','Pressure','bar'],['met','Metallization','%'],['soft','Softening (cohesive zone)','0 granular, 1 molten'],['eta','Gas utilisation η_CO','%']])
  map(G,{id:'map_'+k,title:n,sub:u,unit:k=='soft'?'':u,v:k=='eta'?eta:k=='met'?met:F[k]});
 h('p',{class:'sub',text:'The data: history.csv (every iteration), profiles.csv, fields.csv and results.json in this folder.'},app)}
build();matchMedia('(prefers-color-scheme: dark)').addEventListener('change',build);
</script></body></html>
)PAGE";

}  // namespace

void writePlotsHtml(const std::string& path, const Parameters& p,
                    const SimulationResult& res, const Fields& f, const Mesh& m) {
    std::ostringstream o;
    o << std::setprecision(5);
    auto arr = [&o](const std::string& k, std::size_t n, const std::function<double(std::size_t)>& g) {
        o << '"' << k << "\":[";
        for (std::size_t q = 0; q < n; ++q) { const double v = g(q); o << (q ? "," : ""); if (std::isfinite(v)) o << v; else o << "null"; }
        o << "],";
    };
    const std::vector<ResidualSnapshot>& h = res.history.all();
    std::vector<std::size_t> ix;   // at most ~3000 points; history.csv has every one
    for (std::size_t k = 0; k < h.size(); k += std::max<std::size_t>(1, h.size() / 3000)) ix.push_back(k);
    if (!h.empty() && ix.back() + 1 != h.size()) ix.push_back(h.size() - 1);
    std::string name = jsonEscape(p.case_name);
    for (std::size_t q; (q = name.find('<')) != std::string::npos;) name.replace(q, 1, "\\u003c");
    o << "{\"case\":\"" << name << "\",\"converged\":" << (res.converged ? 1 : 0) << ",\"iterations\":" << res.iterations
      << ",\"tol\":" << p.convergence_rms << ",\"ttol\":" << p.energy_transient_tol << ",\"zt\":" << p.tuyere_elevation
      << ",\"hmt\":" << res.prediction.hot_metal_temperature_C << ",\"tpd\":" << res.prediction.hot_metal_t_per_day << ",\"h\":{";
    arr("it", ix.size(), [&](std::size_t q) { return double(h[ix[q]].iteration); });
    typedef double ResidualSnapshot::*Member;
    const std::pair<const char*, Member> hs[] = {
        {"continuity", &ResidualSnapshot::continuity}, {"gas_energy", &ResidualSnapshot::gas_energy},
        {"solid_energy", &ResidualSnapshot::solid_energy}, {"species", &ResidualSnapshot::species_max},
        {"solid", &ResidualSnapshot::solid_max}, {"transient", &ResidualSnapshot::energy_transient},
        {"T_top", &ResidualSnapshot::T_top_gas}, {"eta_CO", &ResidualSnapshot::eta_CO}, {"dP", &ResidualSnapshot::dP_bar},
        {"T_floor", &ResidualSnapshot::T_floor_liq}, {"mean_Ts", &ResidualSnapshot::mean_T_s}};
    for (const auto& k : hs) arr(k.first, ix.size(), [&](std::size_t q) { return h[ix[q]].*k.second; });
    const std::size_t nc = std::size_t(m.nr) * m.nz;
    o << "},\"m\":{\"nr\":" << m.nr << ",\"nz\":" << m.nz << ",";
    arr("rf", m.r_f.size(), [&](std::size_t q) { return m.r_f[q]; });
    arr("zf", m.z_f.size(), [&](std::size_t q) { return m.z_f[q]; });
    arr("act", nc, [&](std::size_t q) { return double(m.active(q % m.nr, q / m.nr)); });
    o << "},\"f\":{";
    auto cell = [&](const char* k, const Array2D& a, double sc, double off) { arr(k, nc, [&](std::size_t q) { return a(q % m.nr, q / m.nr) * sc + off; }); };
    cell("Tg", f.T_g, 1, -273.15); cell("Ts", f.T_s, 1, -273.15); cell("P", f.P, 1e-5, 0);
    cell("met", f.metallization, 100, 0); cell("soft", f.softening, 1, 0);
    for (int g : {CO, CO2, H2, H2O, N2}) cell(gasName(g), f.x_gas[g], 100, 0);
    const double fe_per[4] = {2, 3, 1, 1};   // Fe atoms per formula unit: mol Fe per m3 of bed in each phase
    for (int ph = 0; ph < 4; ++ph)
        arr(solidName(ph), nc, [&](std::size_t q) { const int i = int(q % m.nr), j = int(q / m.nr);
            return std::max(f.f_solid[ph](i, j), 0.0) * f.rho_s_bulk(i, j) / MW_SOLID[ph] * fe_per[ph]; });
    o << "}}";
    const std::string page(kPage), tag("/*DATA*/");
    const std::size_t at = page.find(tag);
    std::ofstream os = openOutput(path);
    os << page.substr(0, at) << o.str() << page.substr(at + tag.size());
}

}  // namespace bf2d
