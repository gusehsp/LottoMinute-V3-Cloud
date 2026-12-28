// Node 24. Run from the repository root: node research/v8/forecast.cjs
'use strict';
const fs=require('node:fs'), assert=require('node:assert/strict');
const {avg,sd,w,ta}=require('./results.json');
const P=6/45, U=Array(45).fill(P), ids=U.map((_,i)=>i);
function forecast(c,n){
  const z=c.map(v=>(v-n*P)/Math.sqrt(n*P*(1-P))).sort((a,b)=>a-b);
  const m=k=>z.reduce((a,v)=>a+v**k,0)/45;
  const x=[m(2),m(3),m(4),z[44],z.slice(-6).reduce((a,b)=>a+b)];
  const score=x.reduce((s,v,i)=>s+w[i+1]*(v-avg[i])/sd[i],w[0]);
  // Fixed shrinkage, equivalent to 2,500 uniform pseudo-draws.
  const smooth=c.map(v=>(v+2500*P)/(n+2500));
  return {smooth,gated:score>ta?smooth:U,alarm:score>ta};
}
function measure(p,counts,n){
  // Mean Brier gain across balls. Positive = better than uniform.
  return p.reduce((s,q,i)=>s+(q-P)*(2*counts[i]/n-q-P),0)/45;
}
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
function draws(r,b,n){
  // By permutation symmetry the six favored indices can be fixed.
  const used=new Int32Array(45),c=U.map(()=>0);
  for(let t=1;t<=n;t++)for(let i=0;i<6;){
    const j=Math.floor(45*r());
    if(used[j]===t||(j>=6&&r()>=1/(1+b/100)))continue;
    used[j]=t;c[j]++;i++;
  }
  assert.equal(c.reduce((a,b)=>a+b),6*n);
  return c;
}
function simulate(b,shift=false){
  const smooth=[],gated=[];let alarms=0;
  for(const seed of [182,391,613,837,1041]){
    const r=rng(100000*seed+7*b);
    for(let i=0;i<400;i++){
      const f=forecast(draws(r,b,1256),1256),y=draws(r,b,100);
      if(shift)y.push(...y.splice(0,6));
      alarms+=Number(f.alarm);
      smooth.push(measure(f.smooth,y,100));gated.push(measure(f.gated,y,100));
    }
  }
  return {b,shift,alarms,smooth:summary(smooth),gated:summary(gated)};
}
function history(path){
  const rows=fs.readFileSync(path,'utf8').trim().split(/\r?\n/).slice(1,1255);
  assert.equal(rows.length,1254);
  const counts=U.map(()=>0),records=[],recent=U.slice(),alpha=1-2**(-1/52);
  rows.forEach((line,t)=>{
    const [id,date,...nums]=line.split(',').map(Number);
    assert(id===t+1&&nums.length===7&&new Set(nums).size===7);
    assert(nums.every(v=>Number.isInteger(v)&&v>=1&&v<=45));
    const f=t>=500?forecast(counts,t):null;
    const y=ids.map(j=>Number(nums.slice(0,6).includes(j+1)));
    if(f){
      const top=ids.slice().sort((i,j)=>counts[j]-counts[i]||i-j).slice(0,6);
      const short=recent.map(q=>P+0.1*(q-P));
      records.push({recent:measure(short,y,1),smooth:measure(f.smooth,y,1),gated:measure(f.gated,y,1),
        hits:top.reduce((a,j)=>a+y[j],0),alarm:+f.alarm});
    }
    y.forEach((v,i)=>{counts[i]+=v;recent[i]+=alpha*(v-recent[i]);});
  });
  return [records,records.slice(0,377),records.slice(377)].map(a=>({
    n:a.length,alarms:a.reduce((s,x)=>s+x.alarm,0),
    recent:summary(a.map(x=>x.recent)),smooth:summary(a.map(x=>x.smooth)),gated:summary(a.map(x=>x.gated)),
    frequencyTop6:summary(a.map(x=>x.hits))}));
}
// Exact null distribution for any predictable six distinct picks under iid fair draws.
function nullTail(n,total){
  const choose=(a,b)=>{let v=1;for(let i=1;i<=b;i++)v=v*(a-i+1)/i;return v;};
  const p=Array.from({length:7},(_,k)=>choose(6,k)*choose(39,6-k)/choose(45,6));
  const d=new Float64Array(6*n+1);d[0]=1;
  for(let t=1;t<=n;t++)for(let j=6*t;j>=0;j--){
    let v=0;for(let k=0;k<=Math.min(j,6);k++)v+=p[k]*d[j-k];d[j]=v;
  }
  assert(Math.abs(d.reduce((s,v)=>s+v,0)-1)<1e-9);
  return d.slice(total).reduce((a,b)=>a+b,0);
}
const real=history(process.argv[2]||'data/draws.csv');
assert.equal(measure(U,U,1),0);
console.log(JSON.stringify({uniformBrier:P*(1-P),real,upperTail:nullTail(754,Math.round(754*real[0].frequencyTop6.mean)),
  synthetic:[...[0,1,3,5,10,20].map(b=>simulate(b)),simulate(20,true)]},null,2));
