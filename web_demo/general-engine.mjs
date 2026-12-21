const step=900000,day=86400000;
export function parseCSV(text,delimiter){
  text=text.replace(/^\uFEFF/,''); const header=text.split(/\r?\n/)[0];
  const sep=delimiter||(header.includes(';')&&!header.includes(',')?';':',');
  let rows=[],line=[],v='',q=false;
  for(let i=0;i<text.length;i++){const c=text[i];
    if(c==='"'){if(q&&text[i+1]==='"'){v+='"';i++;}else q=!q;}
    else if(!q&&c===sep){line.push(v.trim());v='';}
    else if(!q&&(c==='\r'||c==='\n')){if(c==='\r'&&text[i+1]==='\n')i++;line.push(v.trim());if(line.some(Boolean))rows.push(line);line=[];v='';}
    else v+=c;
  }
  if(q)throw Error('Unterminated CSV quote.');
  line.push(v.trim());if(line.some(Boolean))rows.push(line);
  if(rows.length<2||rows[0].length<2)throw Error('CSV requires a header and meter readings.');
  return rows;
}
function date(s,dayfirst=true){
  let a=s.match(/^(\d{4})-(\d{1,2})-(\d{1,2})[ T](\d{1,2}):(\d{2})(?::(\d{2}))?$/),y,m,d,h,min,sec;
  if(a){[,y,m,d,h,min,sec='0']=a;}
  else {a=s.match(/^(\d{1,2})\/(\d{1,2})\/(\d{4})[ T](\d{1,2}):(\d{2})(?::(\d{2}))?$/);if(!a)throw Error('Use YYYY-MM-DD or DD/MM/YYYY plus HH:mm.');let p,k;[,p,k,y,h,min,sec='0']=a;[d,m]=dayfirst?[p,k]:[k,p];}
  [y,m,d,h,min,sec]=[y,m,d,h,min,sec].map(Number);
  const t=Date.UTC(y,m-1,d,h,min,sec),dt=new Date(t);
  if(dt.getUTCFullYear()!==y||dt.getUTCMonth()!==m-1||dt.getUTCDate()!==d||dt.getUTCHours()!==h||dt.getUTCMinutes()!==min||dt.getUTCSeconds()!==sec)throw Error('Invalid time or calendar date.');
  return t;
}
export function prepare(rows,{dateCol,energyCol,timeCol='',unit='kWh',label='end',dayfirst=true,uci=false}){
  const [header,...lines]=rows,dc=header.indexOf(dateCol),ec=header.indexOf(energyCol),tc=timeCol?header.indexOf(timeCol):-1;
  if(dc<0||ec<0||dc===ec||(timeCol&&(tc<0||tc===dc||tc===ec)))throw Error('Select separate date, time (if applicable) and consumption columns.');
  if(uci&&label!=='end')throw Error('Raw UCI timestamps describe interval ends.');
  let r=lines.map((a,i)=>{
    if(a.length!==header.length)throw Error('Incorrect column count on row '+(i+2));
    let t=date(a[dc]+(tc>=0?' '+a[tc]:''),dayfirst);
    if(uci&&t%day===0)t+=day;
    if(a[ec]===''||!Number.isFinite(Number(a[ec]))||Number(a[ec])<0)throw Error('Invalid or negative consumption on row '+(i+2));
    return {t,v:Number(a[ec])};
  }).sort((a,b)=>a.t-b.t);
  if(r.length<2)throw Error('At least 24 hours of readings are needed.');
  const native=(r[1].t-r[0].t)/60000,nativeStep=native*60000;
  if(![1,3,5,15,30,60].includes(native))throw Error('Supported intervals: 1, 3, 5, 15, 30 or 60 minutes.');
  for(let i=1;i<r.length;i++)if(r[i].t-r[i-1].t!==nativeStep)throw Error('Readings must have no gaps or duplicates.');
  r=r.map(({t,v})=>({t:t+(label==='start'?nativeStep:0),v:unit==='kW'?v*native/60:v}));
  const notes=[];
  if(native<15){const sums=new Map();for(const {t,v} of r){const key=Math.ceil(t/step)*step,old=sums.get(key)||[0,0];sums.set(key,[old[0]+v,old[1]+1]);}r=[...sums].filter(([k,x])=>x[1]===15/native).map(([t,x])=>({t,v:x[0]}));notes.push('Finer readings are summed to complete 15-minute intervals.');}
  if(native>15){const n=native/15;r=r.flatMap(({t,v})=>Array.from({length:n},(_,i)=>({t:t-nativeStep+step*(i+1),v:v/n})));notes.push('Coarse interval energy is apportioned uniformly and predictions are aggregated back to the measured cadence. Intrainterval peaks are unknown.');}
  if(r.length<96||r.some((x,i)=>x.t%step||(i&&x.t-r[i-1].t!==step)))throw Error('At least 24 hours of complete aligned readings are required.');
  return {past:r.slice(-96),native,notes,label};
}
export function forecast(input,m){
  const {past,native,label,notes}=input,v=past.map(r=>r.v),s=Math.max(v.reduce((a,b)=>a+b,0)/96,Math.max(...v)/4,.01);
  const first=past.at(-1).t+step,dt=new Date(first),h=(dt.getUTCHours()*60+dt.getUTCMinutes())/1440*2*Math.PI,dow=(dt.getUTCDay()+6)%7,lastDow=(new Date(first+95*step).getUTCDay()+6)%7;
  const X=[...v.map(x=>Math.log1p(x/s)),Math.sin(h),Math.cos(h),...Array.from({length:7},(_,i)=>Number(i===dow)),Number(lastDow>=5)].map(Math.fround);
  const affine=(x,w,b)=>b.map((y,j)=>x.reduce((sum,xi,i)=>sum+xi*w[i][j],y));
  const pred=m.kind==='mlp'?affine(affine(X,m.w0,m.b0).map(x=>Math.max(x,0)),m.w1,m.b1):affine(X,m.w0,m.b0);
  let y=pred.map((z,i)=>Math.max(0,m.blend*Math.expm1(Math.max(0,Math.min(Math.log1p(20),z)))*s+(1-m.blend)*v[i]));
  if(!v.some(Boolean)){y=y.map(()=>0);notes.push('Latest 24 hours are all zero. Future startup cannot be predicted.');}
  let times=y.map((_,i)=>first+i*step),interval=Math.max(native,15);
  if(native>15){const n=native/15;y=Array.from({length:96/n},(_,i)=>y.slice(i*n,(i+1)*n).reduce((a,b)=>a+b,0));times=times.filter((_,i)=>(i+1)%n===0);}
  if(label==='start')times=times.map(t=>t-interval*60000);
  if(native!==15)notes.push('Model was independently evaluated at 15-minute resolution; other cadences are converted, not independently trained.');
  return {values:y,times,interval,notes,total:y.reduce((a,b)=>a+b,0),peakKW:Math.max(...y)*60/interval};
}
