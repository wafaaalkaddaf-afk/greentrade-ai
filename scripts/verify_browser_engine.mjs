import fs from 'node:fs';
import assert from 'node:assert/strict';
import {parseCSV,prepare,forecast} from '../web_demo/general-engine.mjs';
const root=new URL('../',import.meta.url);
const read=p=>fs.readFileSync(new URL(p,root),'utf8');
const model=JSON.parse(read('web_demo/general-model.json'));
const evidence={};
for(const name of ['unseen','failure']){
 const input=prepare(parseCSV(read('data/heldout_demo/'+name+'_input.csv')),{dateCol:'timestamp',energyCol:'energy_kWh',unit:'kWh',label:'end'});
 const pred=forecast(input,model);
 const [header,...data]=parseCSV(read('data/heldout_demo/'+name+'_actual.csv'));
 const idx=header.indexOf('forecast_kWh');
 assert.equal(pred.values.length,96);
 const diff=Math.max(...pred.values.map((v,i)=>Math.abs(v-Number(data[i][idx]))));
 assert(diff<1e-4,'Forecast difference '+diff);
 evidence[name]={forecast_steps:96,forecast_total_kWh:pred.total,max_absolute_difference_kWh:diff};
}
console.log(JSON.stringify(evidence,null,2));
console.log('PASS: browser JavaScript forecast engine agrees with Python on unseen and failure cases.');
