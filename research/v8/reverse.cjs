// Node 24: node research/v8/reverse.cjs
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
const lags=[1,2,4,8,13,26,52], gaps=[10,20,30];
const names=['single','pair','triple','invSingle','invPair','invTriple','gap10','gap20','gap30'];
function run(rows,detail=false){
  const tables=[45,990,14190].map(n=>new Uint16Array(n*46));
  const gains=names.map(()=>[]),last=new Int32Array(45).fill(-1);
  const freq=gaps.map(()=>[0,0]),overlap=lags.map(()=>0);
  const p=new Float64Array(45);
  let common=0;
  for(let t=0;t<rows.length;t++){
    const sets=t?keys(rows[t-1]):[];
    if(t>=500){
      for(let h=0;h<3;h++){
        const table=tables[h];p.fill(0);
        for(const k of sets[h]){
          const o=k*46,n=table[o];
          if(n)for(let j=0;j<45;j++)p[j]+=(table[o+j+1]-n*P)/(n+100);
        }
        let q=0,s=0,m=0;
        for(let j=0;j<45;j++){
          const d=p[j]/=sets[h].length;
          q+=d*d;s+=d;m=Math.max(m,Math.abs(d));
        }
        assert(Math.abs(s)<1e-10);
        const shrink=m>P?P/m:1;
        let dot=0;
        for(const j of rows[t])dot+=p[j];
        gains[h].push((2*dot-q)/45);
        gains[h+3].push((-2*dot*shrink-q*shrink*shrink)/45);
      }
      if(gains[0].at(-1)<0&&gains[1].at(-1)<0&&gains[2].at(-1)<0)common++;
      for(let k=0;k<gaps.length;k++){
        let n=0,y=0;
        for(let j=0;j<45;j++)if(t-last[j]-1>=gaps[k])n++;
        for(const j of rows[t])if(t-last[j]-1>=gaps[k])y++;
        freq[k][0]+=n;freq[k][1]+=y;
        // Raise overdue probabilities by 1 percentage point before centering.
        gains[k+6].push((.02*(y-n*P)-.0001*n*(1-n/45))/45);
      }
      for(let k=0;k<lags.length;k++)for(const j of rows[t])
        if(rows[t-lags[k]].includes(j))overlap[k]++;
    }
    for(let h=0;h<sets.length;h++)for(const k of sets[h]){
      const o=k*46,table=tables[h];table[o]++;
      for(const j of rows[t])table[o+1+j]++;
    }
    for(const j of rows[t])last[j]=t;
  }
  const stats=gains.map(x=>summary(x).mean);
  for(const n of overlap)stats.push(mi(754*45,754*6,754*6,n));
  return detail?{stats,metrics:gains.map(hac),common,freq,overlap}:{stats,common};
}
const data=fs.readFileSync(process.argv[2]||'data/draws.csv','utf8').trim().split(/\r?\n/).slice(1,1255).map((s,t)=>{
  const [id,date,...nums]=s.split(',').map(Number);
  assert(id===t+1&&nums.length===7&&new Set(nums).size===7&&nums.every(j=>Number.isInteger(j)&&j>=1&&j<=45));
  return nums.slice(0,6).map(i=>i-1).sort((a,b)=>a-b);
});
assert.equal(data.length,1254);
const actual=run(data,true),nulls=[];
for(const seed of [64301,65027,66823,67543,68903]){
  const r=rng(seed);
  for(let i=0;i<200;i++){
    const fake=data.map(()=>{
      const a=[];while(a.length<6){const j=Math.floor(45*r());if(!a.includes(j))a.push(j);}
      return a.sort((a,b)=>a-b);
    });
    nulls.push(run(fake));
  }
}

const all=[actual,...nulls],minRanks=all.map(()=>all.length);
const tests={};
const labels=names.concat(lags.map(l=>'lag'+l));
for(let k=0;k<labels.length;k++){
  const a=all.map(x=>x.stats[k]).sort((x,y)=>y-x);
  const rank=new Map(a.map((x,i)=>[x,i+1]));
  all.forEach((x,i)=>minRanks[i]=Math.min(minRanks[i],rank.get(x.stats[k])));
  tests[labels[k]]={value:a[rank.get(actual.stats[k])-1],p:rank.get(actual.stats[k])/all.length};
}
for(const x of Object.values(tests))x.adjusted=minRanks.filter(v=>v<=Math.round(x.p*all.length)).length/all.length;
const common=nulls.map(x=>x.common).sort((a,b)=>a-b);
assert(Math.abs(actual.stats[2]+.000009468549256270892)<1e-13);
console.log(JSON.stringify({actual,tests,commonNull:[common[24],common[499],common[974]]},null,2));
