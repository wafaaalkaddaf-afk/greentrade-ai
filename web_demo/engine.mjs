export const numericNames = ['Usage_kWh','Lagging_Current_Reactive.Power_kVarh','Leading_Current_Reactive_Power_kVarh','CO2(tCO2)','Lagging_Current_Power_Factor','Leading_Current_Power_Factor'];
const stepMs = 900000, dayMs=86400000;
export function csvParse(text) {
  text=text.replace(/^\uFEFF/,'');
  const rows=[]; let line=[],value='',quoted=false;
  for(let i=0;i<text.length;i++){
    const ch=text[i];
    if(ch==='"'){
      if(quoted&&text[i+1]==='"'){value+='"';i++;}
      else quoted=!quoted;
    }else if(ch===','&&!quoted){line.push(value.trim());value='';}
    else if((ch==='\n'||ch==='\r')&&!quoted){
      if(ch==='\r'&&text[i+1]==='\n')i++;
      line.push(value.trim());if(line.some(x=>x!==''))rows.push(line);line=[];value='';
    }else value+=ch;
  }
  if(quoted)throw Error('CSV contains an unterminated quoted field.');
  line.push(value.trim());if(line.some(x=>x!==''))rows.push(line);
  if(rows.length<2)throw Error('CSV must include a header and measurements.');
  return rows;
}
function timestamp(s) {
  let parts=s.match(/^(\d{1,2})\/(\d{1,2})\/(\d{4})[ T](\d{1,2}):(\d{2})(?::(\d{2}))?$/),y,m,d,h,min,sec;
  if(parts){[,d,m,y,h,min,sec='0']=parts;}
  else {
    parts=s.match(/^(\d{4})-(\d{1,2})-(\d{1,2})[ T](\d{1,2}):(\d{2})(?::(\d{2}))?$/);
    if(!parts)throw Error('Invalid timestamp: use DD/MM/YYYY HH:mm or YYYY-MM-DD HH:mm.');
    [,y,m,d,h,min,sec='0']=parts;
  }
  [y,m,d,h,min,sec]=[y,m,d,h,min,sec].map(Number);
  const t=Date.UTC(y,m-1,d,h,min,sec),dt=new Date(t);
  if(dt.getUTCFullYear()!==y||dt.getUTCMonth()!==m-1||dt.getUTCDate()!==d||dt.getUTCHours()!==h||dt.getUTCMinutes()!==min||dt.getUTCSeconds()!==sec||min%15!==0||sec!==0) throw Error('Timestamps must be valid 15-minute readings.');
  return t;
}
function numeric(s){if(typeof s!=='string'||s.trim()===''||!Number.isFinite(Number(s)))throw Error('Missing or non-numeric meter reading.');return Number(s);}
function consecutive(a){for(let i=1;i<a.length;i++){if(a[i].time-a[i-1].time!==stepMs)return false;}return true;}
const sorted=a=>[...a].sort((x,y)=>x.time-y.time);
export function loadCSV(text,mode='auto'){
  const [header,...lines]=csvParse(text);
  if(lines.length<96)throw Error('Upload at least 96 consecutive readings (24 hours).');
  const indices=['date',...numericNames].map(n=>header.indexOf(n));
  const missing=['date',...numericNames].filter((n,i)=>indices[i]<0);
  if(missing.length)throw Error('Missing columns: '+missing.join(', '));
  const nsm=header.indexOf('NSM');
  const rows=lines.map((line,i)=>{
    if(line.length!==header.length)throw Error('Incorrect column count on CSV row '+(i+2)+'.');
    const time=timestamp(line[indices[0]]),dt=new Date(time);
    const seconds=dt.getUTCHours()*3600+dt.getUTCMinutes()*60;
    if(nsm>=0&&numeric(line[nsm])!==seconds)throw Error('NSM does not agree with the time of day.');
    return {time,values:indices.slice(1).map(j=>numeric(line[j])),midnight:seconds===0};
  });
  const shifted=rows.map(r=>({...r,time:r.time+(r.midnight?dayMs:0)}));
  let chosen;
  if(mode==='normal')chosen=sorted(rows);
  else if(mode==='uci')chosen=sorted(shifted);
  else if(consecutive(rows))chosen=rows;
  else if(consecutive(shifted))chosen=shifted;
  else if(consecutive(sorted(rows)))chosen=sorted(rows);
  else chosen=sorted(shifted);
  if(!consecutive(chosen))throw Error('Readings have gaps or duplicate timestamps. Use an uninterrupted 15-minute series.');
  return chosen.slice(-96);
}
export function preprocess(rows,meta){
  if(rows.length!==96)throw Error('Exactly 96 input readings required.');
  return rows.map(row=>{
    const dt=new Date(row.time), angle=2*Math.PI*(dt.getUTCHours()*3600+dt.getUTCMinutes()*60)/86400,dow=(dt.getUTCDay()+6)%7,da=2*Math.PI*dow/7;
    return Float32Array.from([...row.values.map((v,i)=>(v-meta.means[i])/meta.scales[i]),Math.sin(angle),Math.cos(angle),Math.sin(da),Math.cos(da),dow>=5?1:0]);
  });
}
export function decodeWeights(buffer){
  const floats=new Float32Array(buffer);let at=0;
  const take=n=>{const v=floats.subarray(at,at+n);at+=n;return v;};
  const models=Array.from({length:3},()=>({k:take(11*512),r:take(128*512),b:take(512),w:take(128*96),db:take(96)}));
  if(floats.length!==at)throw Error('Incomplete model weights.');
  return models;
}
const sigmoid=v=>1/(1+Math.exp(-v));
export function lstmPredict(input,m){
  const h=new Float32Array(128),s=new Float32Array(128),z=new Float64Array(512);
  for(const row of input){
    z.set(m.b);
    for(let i=0;i<11;i++){
      const v=row[i],offset=i*512;
      for(let j=0;j<512;j++)z[j]+=v*m.k[offset+j];
    }
    for(let i=0;i<128;i++){
      const v=h[i],offset=i*512;
      for(let j=0;j<512;j++)z[j]+=v*m.r[offset+j];
    }
    for(let j=0;j<128;j++){
      s[j]=sigmoid(z[128+j])*s[j]+sigmoid(z[j])*Math.tanh(z[256+j]);
      h[j]=sigmoid(z[384+j])*Math.tanh(s[j]);
    }
  }
  const out=new Float64Array(96);out.set(m.db);
  for(let i=0;i<128;i++)for(let j=0;j<96;j++)out[j]+=h[i]*m.w[i*96+j];
  return out;
}
export function forecast(rows,meta,models){
  const input=preprocess(rows,meta),preds=models.map(m=>lstmPredict(input,m));
  const raw=Array.from({length:96},(_,i)=>(preds[0][i]+preds[1][i]+preds[2][i])/3*meta.scales[0]+meta.means[0]);
  if(!raw.every(Number.isFinite))throw Error('Forecast returned invalid values.');
  const values=raw.map(v=>Math.max(0,v)),peak=Math.max(...values),peakIndex=values.indexOf(peak);
  return {values,peak,peakIndex,clipped:raw.filter(x=>x<0).length,times:values.map((_,i)=>rows[95].time+(i+1)*stepMs)};
}
