// Node 24. Run from the repository root: node research/v8/blend.cjs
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

// Check whether the old 6 most frequent numbers still outperform chance.
const W=250;
function check(old,last,n){
  const top=ids.slice().sort((a,b)=>old[b]-old[a]||a-b).slice(0,6);
  const k=top.reduce((s,j)=>s+last[j],0);
  const z=(k-W*6*P)/Math.sqrt(W*6*P*(1-P)*39/44);
  const total=old.map((v,i)=>v+last[i]);
  const f=forecast(total,n);
  const recent=last.map(v=>(v+2500*P)/(W+2500));
  return {v81:f.gated,long:f.smooth,short:recent,confirm:z>1.645?f.smooth:U,
    active:z>1.645,top,z};
}
function blend(f){return f.v81.map((p,i)=>(p+f.confirm[i])/2);}
function sim(before,after,move){
  const mix=[],diff=[],a=[],b=[],delta=[],flags=[],oldFlags=[];
  for(const seed of [3811,4193,5007,6091,7123]){
    const r=rng(seed*100000+before*100+after);
    for(let i=0;i<400;i++){
      const old=draws(r,before,1006),last=draws(r,after,W),future=draws(r,after,100);
      if(move)for(const v of [last,future])v.push(...v.splice(0,6));
      const f=check(old,last,1256);
      const x=measure(f.v81,future,100),y=measure(f.confirm,future,100);
      const g=measure(blend(f),future,100);mix.push(g);diff.push(g-y);a.push(x);b.push(y);delta.push(y-x);flags.push(+f.active);oldFlags.push(+(f.v81!==U));
    }
  }
  return {before,after,move,blend:summary(mix),vs82:summary(diff),v81:summary(a),confirm:summary(b),delta:summary(delta),
    active:summary(flags).mean,oldActive:summary(oldFlags).mean};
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
function history(path,r){
  const rows=r?Array(1254):fs.readFileSync(path,'utf8').trim().split(/\r?\n/).slice(1,1255);
  assert.equal(rows.length,1254);
  const old=U.map(()=>0),last=old.slice(),past=[],pair=ids.map(()=>old.slice()),trans=ids.map(()=>old.slice());
  const scores={blend:[],v81:[],long:[],short:[],confirm:[],pair:[],transition:[]};
  const rounds=[],groups=Array.from({length:7},()=>({n:0,errors:0}));
  let errors=0,active=0,losses=0;
  for(let t=0;t<rows.length;t++){
    const prev=past[t-1];
    let f;
    if(t>=500){
      f=check(old,last,t);f.blend=blend(f);
      // Center and bound the scores from prior co-occurrences and one-step transitions.
      function context(table){
        const v=ids.map(j=>prev.reduce((s,i)=>s+table[i][j],0));
        const m=v.reduce((s,x)=>s+x,0)/45,max=Math.max(...v);
        return v.map(x=>P+0.01*(x-m)/(1+max));
      }
      f.pair=context(pair);f.transition=context(trans);
    }
    let id=t+1,nums=[];
    if(r){while(nums.length<7){const j=1+Math.floor(r()*45);if(!nums.includes(j))nums.push(j);}}
    else [id,,...nums]=rows[t].split(',').map(Number);
    assert(id===t+1&&nums.length===7&&new Set(nums).size===7&&nums.every(i=>Number.isInteger(i)&&i>0&&i<=45));
    const now=nums.slice(0,6).map(v=>v-1);
    if(f){
      const y=ids.map(i=>+now.includes(i));
      for(const key of Object.keys(scores)){
        const p=f[key];
        assert(p.every(v=>v>=0&&v<=1)&&Math.abs(p.reduce((s,x)=>s+x,0)-6)<1e-10);
        scores[key].push(measure(p,y,1));
      }
      if(f.active){rounds.push(id);active++;losses+=+(scores.confirm.at(-1)<0);}
      const bad=+(['long','short','pair','transition'].every(k=>scores[k].at(-1)<0));
      const group=groups[prev.filter(j=>now.includes(j)).length];
      group.n++; group.errors+=bad; errors+=bad;
    }
    for(const j of now){
      last[j]++;
      for(const i of now)if(i!==j)pair[i][j]++;
      if(prev)for(const i of prev)trans[i][j]++;
    }
    past.push(now);
    if(t>=W)for(const j of past[t-W]){old[j]++;last[j]--;}
  }
  if(r)return {errors,gains:Object.values(scores).map(a=>a.reduce((s,x)=>s+x,0)/a.length)};
  assert(Math.abs(hac(scores.long).mean+0.000017939338930155692)<1e-12);
  assert(scores.v81.every(v=>v===0));
  return {vs82:hac(scores.blend.map((x,i)=>x-scores.confirm[i])),active,losses,errors,rounds,groups,metrics:Object.fromEntries(Object.entries(scores).map(([k,a])=>[k,hac(a)]))};
}
const real=history(process.argv[2]||'data/draws.csv');
assert.equal(real.errors,161);
assert.equal(real.active,16);
assert(Math.abs(real.metrics.confirm.mean-7.310343966420405e-7)<1e-15);
const drawsNull=[];
for(const seed of [13378,27514,33217,42553,50667]){
  const r=rng(seed);
  for(let i=0;i<200;i++)drawsNull.push(history(null,r));
}
function tail(a,value){
  a.sort((x,y)=>x-y);
  const exceed=a.filter(x=>x>=value).length;
  return {value,exceed,n:a.length,p:(1+exceed)/(1+a.length),quantiles:[24,499,974].map(i=>a[i])};
}
const nullTests={blend:tail(drawsNull.map(d=>d.gains[0]),real.metrics.blend.mean),
  confirm:tail(drawsNull.map(d=>d.gains[4]),real.metrics.confirm.mean),
  best:tail(drawsNull.map(d=>Math.max(...d.gains)),Math.max(...Object.values(real.metrics).map(x=>x.mean))),
  common:tail(drawsNull.map(d=>d.errors),real.errors)};
console.log(JSON.stringify({real,nullTests,
  synthetic:[...[0,1,3,5,10,20].map(b=>sim(b,b,false)),sim(0,20,false),sim(20,0,false),sim(20,20,true)]},null,2));
