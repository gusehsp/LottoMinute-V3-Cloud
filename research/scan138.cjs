// V13.8 rolling scans. Node 22+, no dependencies or network.
const fs=require('node:fs'), assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const N=1254, CAL=4000, REPS=500, windows=[52,156,312];
const ends=Array.from({length:22},(_,i)=>700+26*i).concat(N);
const read=p=>fs.readFileSync(p,'utf8').replace(/^\uFEFF/,'');
const rows=read(process.argv[2]).trim().split(/\r?\n/).slice(1,N+1).map((line,t)=>{
    const f=line.replaceAll('"','').split(',');
    assert.equal(+f[0],t+1);
    const g=f.slice(2,9).map(x=>Number(x)-1);
    assert.equal(new Set(g).size,7);
    assert(g.every(x=>Number.isInteger(x)&&x>=0&&x<45));
    return [...g.slice(0,6).sort((a,b)=>a-b),g[6]];
});
const history=createHash('sha256').update(JSON.stringify(rows)).digest('hex');
assert.equal(history,JSON.parse(read(__dirname+'/summary137.json')).history);
let state=138001;
function next(){
    let x=state=(state+0x6D2B79F5)|0;
    x=Math.imul(x^(x>>>15),x|1);
    x^=x+Math.imul(x^(x>>>7),x|61);
    return ((x^(x>>>14))>>>0)/4294967296;
}
const ids=Array.from({length:45},(_,i)=>i);
function take(a,k,out){
    for(let i=0;i<k;i++){
        const j=i+Math.floor(next()*(a.length-i)),v=a[j];
        a[j]=a[i];a[i]=v;out.push(v);
    }
}
function choose(n,k){
    let x=1;
    for(let i=1;i<=k;i++) x=x*(n-i+1)/i;
    return x;
}
const prefix=Array.from({length:N+1},()=>new Int16Array(45));
function simulate(level){
    const pool=ids.slice(),hidden=[];
    take(pool,12,hidden);
    const groups=[hidden.slice(0,6),hidden.slice(6)];
    const others=groups.map(g=>ids.filter(i=>!g.includes(i)));
    const change=388+Math.floor(next()*555);
    let sum=0;
    const cdf=Array.from({length:7},(_,k)=>sum+=choose(6,k)*choose(39,6-k)*(1+level/100)**k);
    const g=[];
    for(let t=0;t<N;t++){
        const h=+(t>=change);
        g.length=0;
        if(level){
            const u=next()*sum;
            let k=0;
            while(cdf[k]<=u)k++;
            take(groups[h],k,g);take(others[h],6-k,g);
        }else take(pool,6,g);
        prefix[t+1].set(prefix[t]);
        for(const x of g)prefix[t+1][x]++;
    }
    return change;
}
function scan(){
    return ends.map(t=>{
        let max=-1,window=0;
        for(const w of windows){
            let ss=0;
            for(let i=0;i<45;i++){
                const d=prefix[t][i]-2*prefix[t-w][i]+prefix[t-2*w][i];
                ss+=d*d;
            }
            const score=ss/w;
            if(score>max){max=score;window=w;}
        }
        return {t,window,score:max,split:t-window};
    });
}
const peak=sc=>sc.reduce((a,b)=>a.score>=b.score?a:b);
const ref=[];
for(let i=0;i<CAL;i++){
    simulate(0);ref.push(peak(scan()).score);
}
ref.sort((a,b)=>a-b);
const pvalue=x=>(1+ref.filter(v=>v>=x).length)/(CAL+1);
const power={};
for(const level of [0,1,3,5,10,20]){
    state=138100+level;
    let detected=0,located=0;
    for(let r=0;r<REPS;r++){
        const change=simulate(level),best=peak(scan());
        if(pvalue(best.score)<=.05){
            detected++;
            if(level&&Math.abs(best.split-change)<=52)located++;
        }
    }
    power[level]={detected,located:level?located:null};
}
for(let t=0;t<N;t++){
    prefix[t+1].set(prefix[t]);
    for(const x of rows[t].slice(0,6))prefix[t+1][x]++;
}
const scans=scan(),best=peak(scans);
const round=x=>+x.toFixed(9);
const out={history,CAL,REPS,power,best,globalP:round(pvalue(best.score)),
    alerts:scans.filter(x=>pvalue(x.score)<=.05).map(x=>x.t)};
// Freeze each ranking for up to 26 future draws. Never use the final scan for scoring.
const pairs=[];
for(let i=0;i<45;i++)for(let j=i+1;j<45;j++)pairs.push([i,j]);
const q=1/66;
const ledger={};
for(const label of [...windows,'adaptive']){
    const blocks=[];
    for(const s of scans.slice(0,-1)){
        const w=label==='adaptive'?s.window:label,t=s.t;
        const pred=pairs.map(([i,j],k)=>{
            let n=0;
            for(let r=t-w;r<t;r++){
                const g=rows[r];
                if(g[6]!==i&&g[6]!==j&&g.includes(i)&&g.includes(j))n++;
            }
            return {i,j,k,p:q+.05*(n/w-q)};
        });
        assert(Math.abs(pred.reduce((a,x)=>a+x.p,0)-15)<1e-8);
        pred.sort((a,b)=>b.p-a.p||a.k-b.k);
        const block={t,w,loss:[],hits:[],one:[]};
        for(let r=t;r<Math.min(t+26,N);r++){
            const truth=new Set(rows[r].slice(0,6));
            let diff=0,h=0;
            for(let k=0;k<pred.length;k++){
                const {i,j,p}=pred[k],y=+(truth.has(i)&&truth.has(j));
                diff+=(p-q)*(p+q-2*y);
                if(k<10)h+=y;
                if(!k)block.one.push(y);
            }
            block.loss.push(diff/990);block.hits.push(h);
        }
        blocks.push(block);
    }
    ledger[label]=blocks;
}
const sum=a=>a.reduce((u,v)=>u+v,0);
const average=a=>sum(a)/a.length;
function interval(a){
    state=138027;
    const sims=[];
    for(let b=0;b<5000;b++){
        let total=0;
        for(let t=0;t<a.length;t+=26){
            const start=Math.floor(next()*a.length);
            for(let j=0;j<26&&t+j<a.length;j++)total+=a[(start+j)%a.length];
        }
        sims.push(total/a.length);
    }
    sims.sort((a,b)=>a-b);
    return [average(a),sims[124],sims[4874]].map(round);
}
out.forecasts={};
for(const [label,blocks] of Object.entries(ledger)){
    const loss=blocks.flatMap(x=>x.loss),hits=blocks.flatMap(x=>x.hits);
    assert.equal(loss.length,554);
    const split=[0,13].map(start=>{
        const a=blocks.flatMap(x=>x.hits.slice(start,start+13));
        return [a.length,sum(a)];
    });
    out.forecasts[label]={one:sum(blocks.flatMap(x=>x.one)),ten:sum(hits),split,
        deltaMicro:interval(loss.map(x=>x*1e6)),tenMinusExpected:interval(hits.map(x=>x-10*q)),
        chosen:windows.map(w=>blocks.filter(x=>x.w===w).length)};
}
out.adaptiveMinus312=interval(ledger.adaptive.flatMap((b,i)=>b.loss.map((v,j)=>
    1e6*(v-ledger[312][i].loss[j]))));
if(process.argv.includes('--verify'))assert.deepEqual(out,JSON.parse(read(__dirname+'/summary138.json')));
console.log(JSON.stringify(out,null,2));
