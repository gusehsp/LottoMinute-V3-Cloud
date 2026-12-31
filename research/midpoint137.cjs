// Independent higher-precision null check of the same midpoint statistic.
// Node.js, standard library only. Run from repository root.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const rows = fs.readFileSync(process.argv[2] || 'data/draws.csv','utf8')
    .trim().split(/\r?\n/).slice(1,1255);
assert.equal(rows.length,1254);
const counts = new Int32Array(45);
function statistic() {
    let s=0;
    for (let i=0;i<45;i++) s+=counts[i]*counts[i];
    return s;
}
rows.forEach((row,t)=>{
    const f=row.replaceAll('"','').split(',');
    assert.equal(Number(f[0]),t+1);
    const g=f.slice(2,8).map(Number);
    assert.equal(new Set(g).size,6);
    for (const i of g) {
        assert(Number.isInteger(i) && i>=1 && i<=45);
        counts[i-1]+=t<627?1:-1;
    }
});
const target=statistic();
assert.equal(target,9244);
let state=137927;
function next() {
    // Mulberry32
    let x=state=(state+0x6D2B79F5)|0;
    x=Math.imul(x^(x>>>15),x|1);
    x^=x+Math.imul(x^(x>>>7),x|61);
    return (x^(x>>>14))>>>0;
}
const limit=Math.floor(2**32/45)*45;
const used=new Int32Array(45);
const reps=20000;
let exceed=0;
for(let r=0;r<reps;r++){
    counts.fill(0);
    for(let t=0;t<1254;t++){
        const tag=r*1254+t+1;
        for(let k=0;k<6;){
            const u=next();
            if(u>=limit)continue;
            const i=u%45;
            if(used[i]===tag)continue;
            used[i]=tag;
            counts[i]+=t<627?1:-1;
            k++;
        }
    }
    if(statistic()>=target)exceed++;
}
const p=(exceed+1)/(reps+1);
console.log(JSON.stringify({target,reps,exceed,p,adjusted:Math.min(1,2*p)}));
assert.equal(exceed,680);
