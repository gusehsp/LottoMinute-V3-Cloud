// Node.js 24. Run from repository root.
'use strict';
const fs=require('node:fs'),assert=require('node:assert/strict');
const P=6/45,N=754,mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
function rng(seed){
  return ()=>{let t=seed=(seed+0x6D2B79F5)|0;
    t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);
    return ((t^(t>>>14))>>>0)/4294967296;};
}
const head=new Int32Array(148995+14190),next=new Int32Array(44000);
function run(rows,detail=false){
  head.fill(-1);
  const keys=[new Int32Array(20),new Int32Array(15)],z=new Float64Array(45);
  const result=keys.map(()=>({gain:[],hits:[],seen:0,active:0,ties:[]}));
  for(let t=1;t<rows.length;t++){
    const a=rows[t-1];let m=0,n=0;
    for(let i=2;i<6;i++)for(let j=1;j<i;j++)for(let k=0;k<j;k++){
      const x=a[i],y=a[j],w=a[k];
      keys[0][m++]=x*(x-1)*(x-2)/6+y*(y-1)/2+w;
      for(let l=0;l<k;l++)keys[1][n++]=14190+x*(x-1)*(x-2)*(x-3)/24+y*(y-1)*(y-2)/6+w*(w-1)/2+a[l];
    }
    let pos=t*35;
    for(let h=0;h<2;h++){
      const d=result[h],group=keys[h];
      if(t>=500){
        z.fill(0);let base=0;
        for(const key of group){
          if(head[key]<0)continue;
          d.seen++;
          let count=0;
          for(let u=head[key];u>=0;u=next[u])count++;
          const weight=1/((100+count)*group.length);
          base+=P*count*weight;
          for(let u=head[key];u>=0;u=next[u])for(const j of rows[Math.floor(u/35)])z[j]+=weight;
        }
        if(base>0)d.active++;
        let q=0,scale=1;
        for(let j=0;j<45;j++){
          const v=base-z[j];q+=v*v;
          if(Math.abs(v)>P)scale=Math.min(scale,P/Math.abs(v));
        }
        // Smaller z ranks higher. Average all random tie breaks at sixth place.
        let cutoff=0,lo=0,eq=0;
        for(let j=0;j<45;j++)if(!z[j])eq++;
        if(eq<6){
          cutoff=Array.from(z).sort((x,y)=>x-y)[5];eq=0;
          for(const x of z){if(x<cutoff-1e-14)lo++;else if(Math.abs(x-cutoff)<1e-14)eq++;}
        }
        const frac=(6-lo)/eq;assert(frac>0&&frac<=1);
        let dot=0,hits=0;
        for(const j of rows[t]){
          dot+=base-z[j];
          hits+=z[j]<cutoff-1e-14?1:Math.abs(z[j]-cutoff)<1e-14?frac:0;
        }
        d.gain.push((2*scale*dot-scale*scale*q)/45);d.hits.push(hits);d.ties.push(eq);
      }
      for(const key of group){next[pos]=head[key];head[key]=pos++;}
    }
  }
  return result.map((d,i)=>{
    const g=d.gain,h=d.hits;assert.equal(g.length,N);
    const out={gain:mean(g),hits:mean(h)};
    if(detail){
      out.coverage=d.seen/(N*keys[i].length);out.active=d.active;out.meanTie=mean(d.ties);
      out.blocks=Array.from({length:6},(_,k)=>{
        const x=Math.floor(k*N/6),y=Math.floor((k+1)*N/6);
        return {start:x+501,end:y+500,gain:mean(g.slice(x,y)),hits:mean(h.slice(x,y)),
          without:mean(g.slice(0,x).concat(g.slice(y)))};
      });
      const ranked=g.slice().sort((x,y)=>x-y);
      out.trimBoth8=mean(ranked.slice(8,-8));out.withoutBest8=mean(ranked.slice(0,-8));
      out.wins=g.filter(v=>v>1e-15).length;
    }
    return out;
  });
}
const data=fs.readFileSync(process.argv[2]||'data/draws.csv','utf8').trim().split(/\r?\n/).slice(1,1255).map((s,t)=>{
  const [id,date,...nums]=s.split(',').map(Number);
  assert(id===t+1&&nums.length===7&&new Set(nums).size===7&&nums.every(j=>Number.isInteger(j)&&j>=1&&j<=45));
  return nums.slice(0,6).map(i=>i-1).sort((a,b)=>a-b);
});
assert.equal(data.length,1254);
const real=run(data,true),nulls=[];
assert(Math.abs(real[0].gain-7.263014590133054e-6)<1e-14);
for(const seed of [88671,88972,89843,91142,92343]){
  const r=rng(seed);
  for(let i=0;i<200;i++){
    const fake=data.map(()=>{
      const a=[];while(a.length<6){const j=Math.floor(45*r());if(!a.includes(j))a.push(j);}
      return a.sort((a,b)=>a-b);
    });
    nulls.push(run(fake));
  }
}
function test(value,values){
  const p=(1+values.filter(x=>x>=value).length)/1001;
  values.sort((a,b)=>a-b);
  return {value,p,bonferroni6:Math.min(1,6*p),null95:[values[24],values[974]]};
}
const tests={};
for(const key of ['gain','hits']){
  for(let i=0;i<2;i++)tests[key+(i+3)]=test(real[i][key],nulls.map(x=>x[i][key]));
  const diff=x=>x[1][key]-x[0][key];
  tests[key+'4minus3']=test(diff(real),nulls.map(diff));
}
console.log(JSON.stringify({real,tests},null,2));