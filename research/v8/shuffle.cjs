// Node 24: node research/v8/shuffle.cjs
'use strict';
const fs=require('node:fs'),assert=require('node:assert/strict'),P=6/45;
function summary(a){
  const n=a.length,mean=a.reduce((s,x)=>s+x,0)/n;
  const half=1.96*Math.sqrt(a.reduce((s,x)=>s+(x-mean)**2,0)/(n*(n-1)));
  return {mean,ci:[mean-half,mean+half]};
}
function rng(seed){
  return ()=>{let t=seed=(seed+0x6D2B79F5)|0;
    t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);
    return ((t^(t>>>14))>>>0)/4294967296;};
}

function hac(a){
  const n=a.length,m=summary(a).mean,d=a.map(x=>x-m);
  let v=0;
  for(let k=0;k<=26;k++){
    let s=0;
    for(let i=k;i<n;i++)s+=d[i]*d[i-k];
    v+=(k?2:1)*(1-k/27)*s;
  }
  const h=1.96*Math.sqrt(Math.max(0,v))/n;
  return {mean:m,ci:[m-h,m+h],first:summary(a.slice(0,377)).mean,second:summary(a.slice(377)).mean};
}


function keys(a){
  const out=[a,[],[]];
  for(let i=0;i<6;i++)for(let j=0;j<i;j++){
    const x=a[i]*(a[i]-1)/2+a[j];out[1].push(x);
    for(let k=0;k<j;k++)out[2].push(a[i]*(a[i]-1)*(a[i]-2)/6+a[j]*(a[j]-1)/2+a[k]);
  }
  return out;
}
function mi(n,a,b,c){
  let bits=0;
  for(const [v,d] of [[c,a*b],[a-c,a*(n-b)],[b-c,(n-a)*b],[n-a-b+c,(n-a)*(n-b)]])
    if(v)bits+=v/n*Math.log2(v*n/d);
  return bits;
}
function run(rows,detail=false){
  const tables=[45,990,14190].map(n=>new Uint16Array(n*46));
  const gains=[[],[],[]],seen=[0,0,0],counts=new Uint16Array(45),both=new Uint16Array(2025);
  const p=new Float64Array(45);
  for(let t=1;t<rows.length;t++){
    const sets=keys(rows[t-1]);
    if(t>=500)for(let h=0;h<3;h++){
      const table=tables[h];p.fill(0);
      for(const k of sets[h]){
        const o=k*46,n=table[o];
        if(!n)continue;
        seen[h]++;
        for(let j=0;j<45;j++)p[j]+=(table[o+j+1]-n*P)/(n+100);
      }
      let s=0,check=0;
      for(let j=0;j<45;j++){
        const d=p[j]/=sets[h].length;
        s-=d*d;check+=d;
      }
      assert(Math.abs(check)<1e-10);
      for(const j of rows[t])s+=2*p[j];
      gains[h].push(s/45);
    }
    for(let h=0;h<3;h++)for(const k of sets[h]){
      const o=k*46,table=tables[h];table[o]++;
      for(const j of rows[t])table[o+1+j]++;
    }
    for(const j of rows[t-1])counts[j]++;
    for(const i of rows[t-1])for(const j of rows[t-1])if(i<j)both[i*45+j]++;
  }
  for(const j of rows.at(-1)){counts[j]++;for(const i of rows.at(-1))if(i<j)both[i*45+j]++;}
  let same=0,lag=0;
  for(let i=0;i<45;i++)for(let j=0;j<45;j++){
    if(i<j)same=Math.max(same,mi(rows.length,counts[i],counts[j],both[i*45+j]));
    lag=Math.max(lag,mi(rows.length-1,tables[0][46*i],counts[j]-Number(rows[0].includes(j)),tables[0][46*i+j+1]));
  }
  const avg=gains.map(a=>summary(a).mean);
  const result={same,lag,single:avg[0],pair:avg[1],triple:avg[2],best:Math.max(...avg)};
  if(detail){
    result.metrics=gains.map(hac);
    result.coverage=seen.map((n,i)=>n/(754*[6,15,20][i]));
    result.vsSingle=gains.slice(1).map(a=>hac(a.map((v,j)=>v-gains[0][j])));
  }
  return result;
}
const data=fs.readFileSync(process.argv[2]||'data/draws.csv','utf8').trim().split(/\r?\n/).slice(1,1255).map((s,t)=>{
  const [id,date,...nums]=s.split(',').map(Number);
  assert(id===t+1&&nums.length===7&&new Set(nums).size===7&&nums.every(j=>Number.isInteger(j)&&j>=1&&j<=45));
  return nums.slice(0,6).map(i=>i-1).sort((a,b)=>a-b);
});
assert.equal(data.length,1254);
const actual=run(data,true),nulls=[];
for(const seed of [53387,55871,56117,58741,60083]){
  const r=rng(seed);
  for(let t=0;t<200;t++){
    const rows=data.slice();
    for(let i=rows.length-1;i>0;i--){
      const j=Math.floor((i+1)*r());[rows[i],rows[j]]=[rows[j],rows[i]];
    }
    nulls.push(run(rows));
  }
}
const tests={};
for(const k of Object.keys(nulls[0])){
  if(k==='same'){assert(nulls.every(x=>x.same===actual.same));continue;}
  const a=nulls.map(x=>x[k]).sort((a,b)=>a-b),ge=a.filter(x=>x>=actual[k]).length;
  tests[k]={ge,le:a.filter(x=>x<=actual[k]).length,p:(ge+1)/1001,median:a[499],q95:a[949]};
}
console.log(JSON.stringify({actual,tests},null,2));
