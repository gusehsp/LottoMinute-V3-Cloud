const fs=require('node:fs'), assert=require('node:assert/strict');
const cases=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const rows=cases.map(({t,matrix:m,slots,bonus})=>{
  const targets=slots.length===5?[slots]:slots.map(x=>slots.filter(y=>x!==y));
  const scores=targets.map(s=>[...s,bonus].reduce((v,x,i,a)=>v+a.slice(0,i).reduce((w,y)=>w+m[x][y],0),0));
  const hi=Math.max(...scores), lo=Math.min(...scores);
  let greater=0, less=0, equalHi=0, equalLo=0, n=0;
  for(let a=0;a<25;a++)for(let b=a+1;b<26;b++)for(let c=b+1;c<27;c++){
    const s=m[a][b]+m[a][c]+m[b][c];
    for(let d=c+1;d<28;d++){
      const u=s+m[a][d]+m[b][d]+m[c][d];
      for(let e=d+1;e<29;e++){
        const v=u+m[a][e]+m[b][e]+m[c][e]+m[d][e];
        for(let f=e+1;f<30;f++){
          const w=v+m[a][f]+m[b][f]+m[c][f]+m[d][f]+m[e][f];
          greater+=w>hi;less+=w<lo;equalHi+=w===hi;equalLo+=w===lo;n++;
        }
      }
    }
  }
  assert(n===593775 && equalHi && equalLo);
  return [t,scores.length,greater+1,equalHi,less+1,equalLo];
});
assert(rows.length===137);
function stats(r,i){
  const mid=r.map(x=>x[i]+(x[i+1]-1)/2).sort((a,b)=>a-b);
  const j=(mid.length-1)/2;
  return {n:r.length,best:r.reduce((a,b)=>a[i]<=b[i]?a:b),top5:r.filter(x=>x[i]<=5).length,
    median:(mid[Math.floor(j)]+mid[Math.ceil(j)])/2,mean:mid.reduce((a,b)=>a+b)/mid.length};
}
const single=rows.filter(x=>x[1]===1);
console.log(JSON.stringify({together:stats(rows,2),apart:stats(rows,4),singleTogether:stats(single,2),singleApart:stats(single,4),rows}));
