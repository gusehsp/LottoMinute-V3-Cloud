// Node 24. Run from the repository root: node research/v8/replicate.cjs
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
  for(const seed of [8837,9056,10278,11319,12116]){
    const r=rng(seed*100000+before*100+after);
    for(let i=0;i<2000;i++){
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
console.log(JSON.stringify(sim(10,10,false),null,2));
