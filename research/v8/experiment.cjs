// Node 22+ | node experiment.cjs > results.json
'use strict';
const assert = require('node:assert/strict');
const levels=[0,1,3,5,10,20], N=1256, K=45, B=6;
function random(seed) {
  // Mulberry32, separate streams for each split
  return () => {
    let t=seed=(seed+0x6D2B79F5)|0;
    t=Math.imul(t^(t>>>15),t|1);
    t^=t+Math.imul(t^(t>>>7),t|61);
    return ((t^(t>>>14))>>>0)/4294967296;
  };
}
function machine(r,b) {
  const hot=new Uint8Array(K), used=new Int32Array(K), counts=new Int32Array(K);
  for(let i=0;i<B;) {
    const j=Math.floor(K*r());
    if(!hot[j]) { hot[j]=1; i++; }
  }
  // Uniform proposal with rejection gives sequential weighted draws without replacement.
  for(let t=1;t<=N;t++) {
    for(let i=0;i<B;) {
      const j=Math.floor(K*r());
      if(used[j]===t || (!hot[j] && r()>=1/(1+b/100))) continue;
      used[j]=t; counts[j]++; i++;
    }
  }
  assert.equal(counts.reduce((a,c)=>a+c),N*B);
  assert(Math.max(...counts)<=N);
  const share=counts.reduce((a,c,i)=>a+c*hot[i],0)/(N*B);
  counts.sort();
  const mu=N*B/K, sd=Math.sqrt(mu*(1-B/K));
  const z=Array.from(counts,c=>(c-mu)/sd);
  const moment=k=>z.reduce((a,v)=>a+v**k,0)/K;
  const H=counts.reduce((a,c)=>c?a-c/(N*B)*Math.log2(c/(N*B)):a,0);
  return {x:[moment(2),moment(3),moment(4),z[K-1],z.slice(-6).reduce((a,v)=>a+v)],
    H,share,baseline:moment(2), b};
}
function batch(seed,n,bs) {
  const r=random(seed);
  return bs.flatMap(b=>Array.from({length:n},()=>machine(r,b)));
}
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const train=batch(81231,700,levels);
const avg=train[0].x.map((_,i)=>mean(train.map(d=>d.x[i])));
const sd=avg.map((m,i)=>Math.sqrt(mean(train.map(d=>(d.x[i]-m)**2))));
function features(d) {return [1,...d.x.map((v,i)=>(v-avg[i])/sd[i])];}
const w=Array(avg.length+1).fill(0);
const dot=x=>w.reduce((a,v,i)=>a+v*x[i],0);
const rows=train.map(d=>[features(d),Number(d.b>0)]);
for(let step=0;step<500;step++){
  const grad=w.map(()=>0);
  for(const [x,y] of rows) {
    const err=(1/(1+Math.exp(-dot(x)))-y)*(y?0.6:3);
    for(let i=0;i<w.length;i++) grad[i]+=err*x[i];
  }
  for(let i=0;i<w.length;i++) w[i]-=0.2*(grad[i]/rows.length+(i?0.001*w[i]:0));
}
const ai=d=>dot(features(d)), base=d=>d.baseline;
const cal=batch(28492,4000,[0]);
const cutoff=f=>cal.map(f).sort((a,b)=>a-b)[Math.ceil(0.95*(cal.length+1))-1];
const ta=cutoff(ai), tb=cutoff(base);
const seeds=[71928,33217,41085,91345,60073];
const tests=seeds.map(seed=>batch(seed,400,levels));
function wilson(k,n){
  const z=1.96,p=k/n,h=z*Math.sqrt(p*(1-p)/n+z*z/(4*n*n));
  return [-1,1].map(s=>(p+z*z/(2*n)+s*h)/(1+z*z/n));
}
const results=levels.map(b=>{
  const groups=tests.map(ds=>ds.filter(d=>d.b===b)), ds=groups.flat();
  const A=d=>ai(d)>ta, T=d=>base(d)>tb;
  const count=f=>ds.filter(f).length;
  const a=count(A), t=count(T), both=count(d=>A(d)===!!b&&T(d)===!!b);
  const common=count(d=>A(d)!==!!b&&T(d)!==!!b);
  assert.equal(common+both+count(d=>A(d)!==T(d)),ds.length);
  return {b,n:ds.length,ai:a,ai95:wilson(a,ds.length),baseline:t,commonErrors:common,
    aiOnlyCorrect:count(d=>A(d)===!!b&&T(d)!==!!b),
    baseOnlyCorrect:count(d=>A(d)!==!!b&&T(d)===!!b),
    H:mean(ds.map(d=>d.H)),hotShare:mean(ds.map(d=>d.share)),
    commonErrorH:common?mean(ds.filter(d=>A(d)!==!!b&&T(d)!==!!b).map(d=>d.H)):null,
    aiBySeed:groups.map(g=>g.filter(A).length)};
});
console.log(JSON.stringify({N,K,B,seeds,avg,sd,w,ta,tb,Hmax:Math.log2(K),results},null,2));
