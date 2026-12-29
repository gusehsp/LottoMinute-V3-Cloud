// Node 24. Pass rank_inputs.py output on stdin.
'use strict';
const fs=require('node:fs'),assert=require('node:assert/strict');
const data=fs.readFileSync(0,'utf8').trim().split(/\r?\n/).map(x=>JSON.parse(x));
const ref=require('./combo.json');
assert.equal(data.length,756);
const combos=[];
function gen(a,k){if(a.length===6){combos.push(a);return;}
for(let i=k;i<=18-6+a.length;i++)gen([...a,i],i+1);}
gen([],0);
const N=combos.length;assert.equal(N,18564);
const ids=combos.map((_,i)=>i);
const pop=x=>{let n=0;while(x){x&=x-1;n++;}return n;};
function score(d){
 const prev=new Set(d.prev),scores=[new Float64Array(N),new Float64Array(N)];
 const f=Array(10);
 for(let i=0;i<N;i++){
   const g=combos[i];
   let sum=0,odd=0,con=0,r=0,c=0,u=0,over=0,b=0,h=0,last=-2;
   for(const k of g){
     const j=d.pool[k];sum+=j;odd+=j%2;con+=+(j===last+1);last=j;
     r|=1<<Math.floor(j/7);c|=1<<(j%7);u|=1<<((j+1)%10);
     over+=+prev.has(j);b+=+(j===d.last);h+=d.freq[j];
   }
   f[0]=Math.floor(sum/20);f[1]=odd;f[2]=Math.floor((last-d.pool[g[0]])/5);f[3]=con;
   f[4]=pop(r);f[5]=pop(c);f[6]=pop(u);f[7]=over;f[8]=b;f[9]=Math.floor(h/5);
   for(let j=0;j<2;j++){
     let v=0;for(let k=0;k<10;k++)v+=d.w[j][k][f[k]]??0;
     scores[j][i]=Math.round(v*1e12);
   }
 }
 const orders=scores.map(s=>ids.slice().sort((a,b)=>s[b]-s[a]));
 const ranks=orders.map((o,j)=>{
   const v=new Int32Array(N);let r=1;
   for(let k=0;k<N;k++){if(k&&scores[j][o[k]]!==scores[j][o[k-1]])r=k+1;v[o[k]]=r;}
   return v;
 });
 const loss=ids.map(i=>ranks[0][i]+ranks[1][i]);
 orders.push(ids.slice().sort((a,b)=>loss[a]-loss[b]));
 return {orders,ranks,loss};
}
function grade(d,{orders,ranks,loss}){
 const main=new Set(d.main);
 const hits=g=>g.reduce((s,k)=>s+main.has(d.pool[k]),0);
 const bonus=g=>g.some(k=>d.pool[k]===d.bonus);
 const valid=d.pool.includes(d.bonus)&&d.pool.filter(i=>main.has(i)).length>=5?
    ids.filter(i=>hits(combos[i])===5&&bonus(combos[i])):[];
 return orders.map((order,j)=>{
   const games=[];
   for(const i of order){
     const g=combos[i];
     if(games.every(h=>g.filter(x=>h.includes(x)).length<=2))games.push(g);
     if(games.length===5)break;
   }
   assert.equal(games.length,5);
   let rank=null;
   if(valid.length){
     if(j<2)rank=Math.min(...valid.map(i=>ranks[j][i]));
     else{const m=Math.min(...valid.map(i=>loss[i]));rank=1+loss.filter(x=>x<m).length;}
   }
   return {rank,best:Math.max(...games.map(hits)),second:games.some(g=>hits(g)===5&&bonus(g)),
      coverage:new Set(games.flat()).size,counts:games.map(hits)};
 });
}
const rows=data.map((d,i)=>{assert.equal(d.t,501+i);return grade(d,score(d));});
const history=rows.slice(0,754);
const ranks=history.flatMap((a,i)=>a[0].rank?[{round:501+i,ranks:a.map(x=>x.rank)}]:[]);
assert.deepEqual(ranks.map(d=>[d.round,...d.ranks.slice(0,2)]),ref.diagnostics.map(d=>[d.round,...d.ranks]));
function summary(s){
 return [0,1,2].map(j=>{
   const a=s.map(x=>x[j]);
   return {atLeast:[3,4,5,6].map(k=>a.filter(x=>x.best>=k).length),second:a.filter(x=>x.second).length,
     meanCoverage:a.reduce((v,x)=>v+x.coverage,0)/s.length,meanMatch:a.reduce((v,x)=>v+x.counts.reduce((u,w)=>u+w,0),0)/(5*s.length)};
 });
}
console.log(JSON.stringify({ranks,history:summary(history),first:summary(history.slice(0,377)),last:summary(history.slice(377)),
  extra:rows.slice(754),extraPool:data.slice(754).map(d=>({t:d.t,main:d.main.filter(v=>d.pool.includes(v)).length,bonus:d.pool.includes(d.bonus)}))},null,2));