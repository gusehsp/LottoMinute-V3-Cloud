// Node 24. Run from the repository root: node research/v8/guard.cjs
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

const add=(x,y)=>x.map((v,i)=>v+y[i]), sub=(x,y)=>x.map((v,i)=>v-y[i]);
const zero=()=>U.map(()=>0);
function experts(get,n){
  const total=get(n),old=get(n-250);
  const b=blend(check(old,sub(total,old),n));
  const change=total.map(v=>(v+2500*P)/(n+2500));
  let peak=0,ball,lag;
  for(const k of [125,250,375,500]){
    if(n-k<125)break;
    const pre=get(n-k);
    for(let j=0;j<45;j++){
      const post=total[j]-pre[j];
      const z=(post/k-pre[j]/(n-k))/Math.sqrt(P*(1-P)*(1/k+1/(n-k)));
      if(Math.abs(z)>Math.abs(peak)){peak=z;ball=j+1;lag=k;}
    }
  }
  if(Math.abs(peak)>3.75){
    const i=ball-1;
    change[i]=(total[i]-get(n-lag)[i]+2500*P)/(lag+2500);
  }
  const sum=change.reduce((s,v)=>s+v,0);
  return {models:[U,b,change.map(v=>6*v/sum)],peak,lag,ball};
}
function predict(get,n){
  const past=experts(get,n-125),f=experts(get,n);
  const y=sub(get(n),get(n-125));
  // Discounted marginal log-likelihood on the preceding 125 draws.
  const logs=past.models.map(p=>p.reduce((s,q,i)=>s+
     y[i]*Math.log(q/P)+(125-y[i])*Math.log((1-q)/(1-P)),0)*0.5);
  const weights=logs.map(x=>Math.exp(x)/logs.reduce((s,v)=>s+Math.exp(v),0));
  const p=ids.map(i=>weights.reduce((s,v,j)=>s+v*f.models[j][i],0));
  assert(p.every(q=>q>=0&&q<=1)&&Math.abs(p.reduce((s,v)=>s+v,0)-6)<1e-9);
  return {...f,p:Math.abs(f.peak)>3.75?p:f.models[1],weights};
}
function history(path){
  const data=fs.readFileSync(path,'utf8').trim().split(/\r?\n/).slice(1,1255);
  assert.equal(data.length,1254);
  const prefix=[zero()],a=[],b=[],diff=[],alerts=[],weights=[];
  for(let t=0;t<data.length;t++){
    const f=t>=500?predict(i=>{assert(i<=t);return prefix[i];},t):null;
    const [id,date,...nums]=data[t].split(',').map(Number);
    assert(id===t+1&&nums.length===7&&new Set(nums).size===7&&nums.every(j=>Number.isInteger(j)&&j>=1&&j<=45));
    const y=ids.map(j=>+nums.slice(0,6).includes(j+1));
    if(f){
      a.push(measure(f.p,y,1));b.push(measure(f.models[1],y,1));diff.push(a.at(-1)-b.at(-1));
      weights.push(f.weights);
      if(Math.abs(f.peak)>3.75)alerts.push({id,ball:f.ball,afterRound:t-f.lag,z:f.peak});
    }
    prefix.push(add(prefix[t],y));
  }
  assert(Math.abs(hac(b).mean-4.055157501058232e-7)<1e-14);
  return {v84:hac(a),v83:hac(b),vs83:hac(diff),alerts,
    weights:[0,1,2].map(i=>summary(weights.map(w=>w[i])).mean)};
}
function machine(r,b,h,move){
  const m=new Map([[0,zero()]]);
  let t=0;
  for(const n of [631,125,125,125,125,125,100]){
    const y=draws(r,t<1006?b:h,n);
    if(t>=1006&&move)y.push(...y.splice(0,6));
    m.set(t+n,add(m.get(t),y));t+=n;
  }
  const f=predict(i=>{assert(i<=1256);return m.get(i);},1256);
  const y=sub(m.get(1356),m.get(1256));
  const a=measure(f.p,y,100),v=measure(f.models[1],y,100);
  const alarm=Math.abs(f.peak)>3.75;
  const correct=alarm&&f.lag===250&&((f.peak<0&&f.ball<=6&&(move||h<b))||
    (f.peak>0&&(move?f.ball>39:h>b&&f.ball<=6)));
  return {a,v,d:a-v,alarm:+alarm,correct:+correct};
}
function sim(b,h,move=false){
  const rows=[];
  for(const seed of [5721,6772,7823,8961,9711]){
    const r=rng(seed*100000+100*b+h+Number(move)*5000);
    for(let i=0;i<1000;i++)rows.push(machine(r,b,h,move));
  }
  return {b,h,move,...Object.fromEntries(['a','v','d','alarm','correct'].map(k=>[k,summary(rows.map(x=>x[k]))]))};
}
console.log(JSON.stringify({real:history(process.argv[2]||'data/draws.csv'),
  sim:[...[0,1,3,5,10,20].map(b=>sim(b,b)),sim(0,20),sim(20,0),sim(20,20,true)]},null,2));
