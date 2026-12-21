import {loadCSV,decodeWeights,forecast} from './engine.mjs';
const $=id=>document.getElementById(id);
let meta,models,source='',fileName='demo_window.csv',rows,result,timer,expanded=false,geometry;
const format=(v,d=1)=>v.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
const timeLabel=t=>new Intl.DateTimeFormat('en-GB',{timeZone:'UTC',hour:'2-digit',minute:'2-digit',hourCycle:'h23'}).format(new Date(t));
const dateLabel=t=>new Intl.DateTimeFormat('en-GB',{timeZone:'UTC',month:'short',day:'numeric',hour:'2-digit',minute:'2-digit',hourCycle:'h23'}).format(new Date(t));
function setStatus(s){$('status').textContent=s;}
function showError(e){$('error').hidden=false;$('error').textContent=e.message||String(e);setStatus('Check input data');}
function clearError(){$('error').hidden=true;}
async function readDemo(){
  clearError();source=await fetch('./demo_window.csv').then(r=>{if(!r.ok)throw Error('Example CSV could not load.');return r.text()});
  fileName='demo_window.csv';$('fileName').textContent=fileName;$('fileDetails').textContent='96 example training readings';$('timestampMode').value='auto';run();
}
function drawChart(){
  const canvas=$('chart'),rect=canvas.getBoundingClientRect(),dpr=Math.max(1,window.devicePixelRatio||1);
  canvas.width=rect.width*dpr;canvas.height=rect.height*dpr;
  const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);
  const w=rect.width,h=rect.height,l=46,r=13,top=21,bottom=34,innerW=w-l-r,innerH=h-top-bottom;
  ctx.font='11px system-ui';ctx.textAlign='right';ctx.textBaseline='middle';
  const hist=rows?.map(x=>x.values[0])||[],future=result?.values||[];
  const mx=Math.max(20,...hist,...future),step= Math.ceil(mx/5/10)*10,max=step*5;
  const x=i=>l+i/(191)*innerW,y=v=>top+innerH-(v/max)*innerH;
  ctx.fillStyle='#eaf7ef';ctx.fillRect(x(95.5),top,w-r-x(95.5),innerH);
  for(let i=0;i<=5;i++){const v=step*i,py=y(v);ctx.beginPath();ctx.strokeStyle='#e6eee9';ctx.moveTo(l,py);ctx.lineTo(w-r,py);ctx.stroke();ctx.fillStyle='#73867a';ctx.fillText(String(v),l-8,py);}
  ctx.textAlign='center';ctx.textBaseline='top';
  for(let i of [0,24,48,72,96,120,144,168,191]){
    if(i!==0&&i!==191&&w<440&&i%48!==0)continue;
    const t=i<96?rows?.[i]?.time:result?.times[i-96];if(t){ctx.fillStyle='#73867a';ctx.fillText(timeLabel(t),x(i),h-bottom+9);}
  }
  ctx.setLineDash([4,4]);ctx.strokeStyle='#39926a';ctx.beginPath();ctx.moveTo(x(95.5),top);ctx.lineTo(x(95.5),h-bottom);ctx.stroke();ctx.setLineDash([]);
  ctx.font='bold 10px system-ui';ctx.fillStyle='#4d7764';ctx.textAlign='left';ctx.fillText('NEXT 24 HOURS',x(96)+7,4);
  if(hist.length&&future.length){
    function line(values,offset,color){ctx.beginPath();values.forEach((v,i)=>{const xx=x(offset+i),yy=y(Math.max(0,v));if(i===0)ctx.moveTo(xx,yy);else ctx.lineTo(xx,yy)});ctx.lineJoin='round';ctx.lineCap='round';ctx.lineWidth=1.8;ctx.strokeStyle=color;ctx.stroke();}
    line(hist,0,'#879d92');
    ctx.beginPath();ctx.moveTo(x(96),y(0));future.forEach((v,i)=>ctx.lineTo(x(96+i),y(v)));ctx.lineTo(x(191),y(0));ctx.closePath();const g=ctx.createLinearGradient(0,top,0,h-bottom);g.addColorStop(0,'#17945f30');g.addColorStop(1,'#17945f04');ctx.fillStyle=g;ctx.fill();
    line(future,96,'#148952');
    const px=x(96+result.peakIndex),py=y(result.peak);ctx.beginPath();ctx.arc(px,py,4,0,Math.PI*2);ctx.fillStyle='#167951';ctx.fill();ctx.strokeStyle='white';ctx.lineWidth=1.5;ctx.stroke();
  }
  geometry={l,w:r,innerW,x,y,chartWidth:w,chartHeight:h,hist,future};
}
function updateTable(){const body=$('intervals');body.replaceChildren();if(!result)return;const n=expanded?96:6;for(let i=0;i<n;i++){const tr=document.createElement('tr'),t1=document.createElement('td'),t2=document.createElement('td');t1.textContent=dateLabel(result.times[i]);t2.textContent=format(result.values[i],3);tr.append(t1,t2);body.append(tr);}$('tableToggle').textContent=expanded?'Show less':'Show all';$('tableToggle').setAttribute('aria-expanded',String(expanded));}
async function run(){
  if(!models||!source)return;clearError();$('forecastBtn').disabled=true;$('exportBtn').disabled=true;setStatus('Running ensemble…');
  await new Promise(r=>requestAnimationFrame(r));
  try{rows=loadCSV(source,$('timestampMode').value);const begin=performance.now();result=forecast(rows,meta,models);timer=performance.now()-begin;
    $('total').textContent=format(result.values.reduce((a,b)=>a+b,0));$('peak').textContent=format(result.peak,2);$('historyTotal').textContent=format(rows.reduce((a,b)=>a+b.values[0],0));
    $('peakTime').textContent='kWh · '+dateLabel(result.times[result.peakIndex]);$('fileDetails').textContent='Latest 96 readings validated';$('forecastRange').textContent=dateLabel(result.times[0])+' – '+dateLabel(result.times[95]);$('runtime').textContent='Inference: '+format(timer,0)+' ms';setStatus('Forecast ready');$('exportBtn').disabled=false;updateTable();drawChart();
  }catch(e){showError(e);}
  finally{$('forecastBtn').disabled=false;}
}
async function selectFile(file){if(!file)return;if(file.size>20*1024*1024){showError(Error('Please choose a CSV smaller than 20 MB.'));return;}source=await file.text();fileName=file.name;$('fileName').textContent=fileName;$('fileDetails').textContent='Ready for validation';clearError();run();}
$('upload').addEventListener('change',e=>selectFile(e.target.files[0]));
const drop=$('dropArea');drop.addEventListener('dragover',e=>{e.preventDefault();drop.classList.add('drag')});drop.addEventListener('dragleave',()=>drop.classList.remove('drag'));drop.addEventListener('drop',e=>{e.preventDefault();drop.classList.remove('drag');selectFile(e.dataTransfer.files[0]);});
$('forecastBtn').onclick=run;$('demoBtn').onclick=()=>readDemo().catch(showError);
$('timestampMode').onchange=()=>{if(source)run();};
$('tableToggle').onclick=()=>{expanded=!expanded;updateTable();};
$('exportBtn').onclick=()=>{if(!result)return;const text='date,predicted_Usage_kWh\n'+result.values.map((v,i)=>new Date(result.times[i]).toISOString().slice(0,16).replace('T',' ')+','+v.toFixed(6)).join('\n');const url=URL.createObjectURL(new Blob([text],{type:'text/csv'}));const a=document.createElement('a');a.href=url;a.download='greentrade-24h-forecast.csv';a.click();URL.revokeObjectURL(url);};
$('chart').addEventListener('pointermove',ev=>{if(!geometry||!result)return;const bounds=$('chart').getBoundingClientRect(),xx=ev.clientX-bounds.left,idx=Math.round((xx-geometry.l)/geometry.innerW*191);if(idx<0||idx>191){$('tooltip').hidden=true;return;}const pred=idx>=96,v=pred?result.values[idx-96]:rows[idx].values[0],t=pred?result.times[idx-96]:rows[idx].time,tip=$('tooltip');tip.textContent=(pred?'Forecast':'Historical')+' · '+timeLabel(t)+' · '+format(v,2)+' kWh';tip.hidden=false;tip.style.left=Math.min(Math.max(xx+8,0),bounds.width-tip.offsetWidth-5)+'px';tip.style.top=Math.max(0,Math.min(geometry.y(Math.max(0,v))-30,bounds.height-28))+'px';});
$('chart').addEventListener('pointerleave',()=>$('tooltip').hidden=true);new ResizeObserver(drawChart).observe($('chart'));
(async()=>{try{const [m,buffer]=await Promise.all([fetch('./model.json').then(r=>{if(!r.ok)throw Error('Model metadata unavailable');return r.json()}),fetch('./model.bin').then(r=>{if(!r.ok)throw Error('Model weights unavailable');return r.arrayBuffer()})]);meta=m;models=decodeWeights(buffer);$('forecastBtn').disabled=false;await readDemo();}catch(e){showError(e);}})();
