'use strict';
const assert=require('node:assert/strict');
const rows=JSON.parse(require('node:fs').readFileSync(process.argv[2],'utf8'));
let leaves=0,prunes=0;
function best(pool,models,brute=false){
  const n=pool.length;
  const tools=models.map(([w,k])=>{
    const total=w.reduce((a,b)=>a+b,0);
    const top=pool.map((_,i)=>pool.slice(i).sort((a,b)=>w[b]-w[a]).slice(0,6));
    return {w,k,total,top};
  });
  let high=-1,ticket,stack=[];
  function search(i){
    const d=stack.length,need=6-d;
    if(!need||!brute){
      let mass=0;
      for(let j=0;j<4;j++){
        const {w,k,total,top}=tools[j];
        let m=k,s=total,r=0;
        for(let l=0;l<6;l++){
          const v=w[l<d?stack[l]:top[i][l-d]];
          m*=v;s-=v;r+=1/v;
        }
        mass+=m*(1+s*r);
      }
      if(!need){
        if(!brute)leaves++;
        if(mass>high){ticket=stack.slice();high=mass;}
        return;
      }
      // Each component maximizes its completion at its highest remaining weights.
      if(mass<high*(1-1e-12)){prunes++;return;}
    }
    for(let l=i;l<=n-need;l++){
      stack.push(pool[l]);search(l+1);stack.pop();
    }
  }
  search(0);
  return [ticket,high];
}
function chunks(order){return Array.from({length:5},(_,i)=>order.slice(i*6,i*6+6));}
function predict([order,models,ids],test){
  let pool=order,gs=[],sum=0,old=0;
  const base=chunks(order);
  for(let i=0;i<5;i++){
    const [g,s]=best(pool,models);
    if(test && (i===0||i===4))assert(Math.abs(best(pool,models,true)[1]-s)<1e-15);
    gs.push(g);sum+=s;
    old+=best(base[i],models,true)[1];
    pool=pool.filter(j=>!g.includes(j));
  }
  return {sets:[base,gs,chunks(ids)],sum,old};
}
const audit=[],rare=[];
let changed=0,improved=0;
for(const [round,x,main,b] of rows){
  const {sets,sum,old}=predict(x,[701,978,1254].includes(round));
  const check=sets.map(gs=>{
    assert.equal(new Set(gs.flat()).size,30);
    const hits=gs.map(g=>g.filter(j=>main.includes(j)).length);
    return [Math.max(...hits),hits.reduce((a,b)=>a+b),Number(gs.some((g,i)=>hits[i]===6||hits[i]===5&&g.includes(b)))];
  });
  if(check[1][0]>=5)rare.push([round,sets[1].filter(g=>g.filter(j=>main.includes(j)).length>=5)]);
  if(sets[1].some(g=>!sets[0].some(h=>g.every(v=>h.includes(v)))))changed++;
  if(sum>old+1e-15)improved++;
  audit.push([round,...check,old,sum]);
}
assert.equal(audit.length,554);
console.log(JSON.stringify({leaves,prunes,changed,improved,rare,audit}));
