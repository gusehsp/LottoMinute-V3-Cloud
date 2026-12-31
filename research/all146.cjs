// V14.6 exhaustive single-ticket replay, Node 24.
const fs=require('node:fs'),assert=require('node:assert/strict');
const hash=x=>require('node:crypto').createHash('sha256').update(JSON.stringify(x)).digest('hex');
const read=p=>fs.readFileSync(p,'utf8').replace(/^\uFEFF/,'');
const rows=read(process.argv[2]).trim().split(/\r?\n/).slice(1,1255).map((line,t)=>{
    const f=line.replaceAll('"','').split(',');
    assert.equal(+f[0],t+1);
    const g=f.slice(2,9).map(x=>Number(x)-1);
    assert.equal(new Set(g).size,7);
    assert(g.every(x=>Number.isInteger(x)&&x>=0&&x<45));
    return [...g.slice(0,6).sort((a,b)=>a-b),g[6]];
});
const history=hash(rows);
assert.equal(history,JSON.parse(read(__dirname+'/summary145.json')).history);
const C=Array.from({length:46},()=>Array(7).fill(0));
for(let n=0;n<=45;n++){
    C[n][0]=1;
    for(let k=1;k<=Math.min(n,6);k++) C[n][k]=C[n-1][k-1]+C[n-1][k];
}
const N=C[45][6];
assert.equal(N,8145060);
function id(g){
    let z=0;
    for(let j=0;j<6;j++)z+=C[g[j]][j+1];
    return z;
}
function decode(z){
    let x=44,g=[];
    for(let k=6;k>0;k--){
        while(C[x][k]>z)x--;
        g.unshift(x);
        z-=C[x--][k];
    }
    assert.equal(z,0);
    return g;
}
function board(){
    return {counts:new Uint16Array(N),max:0,leaders:[]};
}
const four=board(),five=board();
function add(b,z){
    const n=++b.counts[z];
    if(n>b.max){b.max=n;b.leaders.length=0;}
    if(n===b.max)b.leaders.push(z);
}
function update(draw,t){
    const other=[];
    for(let i=0;i<45;i++)if(!draw.includes(i))other.push(i);
    const verify=t===0||t===699||t===1253?new Set():null;
    let n=0,m=0;
    function visit(g,high){
        g.sort((a,b)=>a-b);
        const z=id(g);
        add(four,z);n++;
        if(high){add(five,z);m++;}
        if(verify){verify.add(z);assert.deepEqual(decode(z),g);}
    }
    visit(draw.slice(),true);
    for(let i=0;i<6;i++){
        const a=draw.filter((_,k)=>k!==i);
        for(const x of other)visit([...a,x],true);
        for(let j=0;j<i;j++){
            const b=a.filter((_,k)=>k!==j);
            for(let r=0;r<39;r++)for(let s=0;s<r;s++)visit([...b,other[r],other[s]],false);
        }
    }
    assert(n===11350&&m===235);
    if(verify)assert.equal(verify.size,n);
}
const seeds=[14601,14602,14603];
const records=[],snapshots=[];
function select(b,seed,t){
    let v=(seed*10000+t)>>>0;
    v=Math.imul(v^(v>>>16),0x7feb352d);
    v=Math.imul(v^(v>>>15),0x846ca68b);
    v=(v^(v>>>16))>>>0;
    return decode(b.leaders[Math.floor(v/4294967296*b.leaders.length)]);
}
for(let t=0;t<rows.length;t++){
    if(t>=102){
        const choices=[four,five].flatMap(b=>seeds.map(seed=>select(b,seed,t)));
        const scores=choices.map(g=>g.filter(x=>rows[t].slice(0,6).includes(x)).length);
        records.push([t+1,choices,scores]);
        if([102,700,1253].includes(t))snapshots.push([t,four.max,four.leaders.length,five.max,five.leaders.length]);
    }
    update(rows[t].slice(0,6),t);
}
const summarize=a=>({n:a.length,mean:+(a.reduce((s,x)=>s+x,0)/a.length).toFixed(6),
    hits:[3,4,5,6].map(k=>a.filter(x=>x>=k).length)});
let models={};
for(let k=0;k<6;k++){
    const h=records.map(r=>r[2][k]);
    models[(k<3?'four':'five')+seeds[k%3]]={
        full:summarize(h),early:summarize(h.slice(0,598)),test:summarize(h.slice(598)),
        events:records.filter(r=>r[2][k]>=4).map(r=>[r[0],r[2][k],r[1][k].includes(rows[r[0]-1][6])]),
        unique:new Set(records.map(r=>id(r[1][k]))).size
    };
}
const out={history,N,ledger:hash(records),snapshots,models,
    fair554:[11350,235].map(n=>554*n/N),fair1152:[11350,235].map(n=>1152*n/N)};
if(process.argv.includes('--verify'))assert.deepEqual(out,JSON.parse(read(__dirname+'/summary146.json')));
if(process.argv.includes('--ledger'))console.log(JSON.stringify(records));
else console.log(JSON.stringify(out,null,2));
