// Exact search for the maximum mixture probability of >=4 matches.
'use strict';
const fs=require('node:fs');
function solve({weights,coef,order,start}){
    const n=order.length, m=weights.length;
    const data=[];
    // Each state represents P=product, A=sum of reciprocals, B=sum of
    // pairwise reciprocal products, C=sum and D=sum of squares.
    for(let j=0;j<m;j++){
        const w=order.map(i=>weights[j][i]);
        const S=w.reduce((a,b)=>a+b,0), T=w.reduce((a,b)=>a+b*b,0);
        const suffix=new Float64Array((n+1)*35);
        for(let i=0;i<=n;i++){
            const sorted=w.slice(i).sort((a,b)=>b-a);
            let p=1,a=0,b=0,c=0,d=0;
            for(let k=0;k<=Math.min(6,n-i);k++){
                suffix.set([p,a,b,c,d],i*35+k*5);
                const v=sorted[k];
                p*=v;b+=a/v;a+=1/v;c+=v;d+=v*v;
            }
        }
        const path=new Float64Array(35);
        path[0]=1;
        data.push({w,S,T,suffix,path});
    }
    const ids=[];
    let best=-1,choice=[],nodes=0;
    function search(depth,from){
        nodes++;
        const left=6-depth,u=depth*5,h=from*35+left*5;
        let bound=0;
        for(let j=0;j<m;j++){
            const {path:x,suffix:y,S,T}=data[j];
            const p=x[u]*y[h],a=x[u+1]+y[h+1];
            const b=x[u+2]+y[h+2]+x[u+1]*y[h+1];
            const c=S-x[u+3]-y[h+3], d=T-x[u+4]-y[h+4];
            bound+=coef[j]*p*(1+a*c+b*(c*c-d)/2);
        }
        if(!left){
            if(bound>best+1e-15){best=bound;choice=ids.map(i=>order[i]).sort((a,b)=>a-b);}
            return;
        }
        // A component's best completion takes its largest available weights.
        // The sum of these component maxima bounds any common completion.
        if(bound<best-1e-15)return;
        for(let i=from;i<=n-left;i++){
            for(let j=0;j<m;j++){
                const {w,path:x}=data[j],v=w[i];
                x[u+5]=x[u]*v;x[u+6]=x[u+1]+1/v;
                x[u+7]=x[u+2]+x[u+1]/v;
                x[u+8]=x[u+3]+v;x[u+9]=x[u+4]+v*v;
            }
            ids.push(i);search(depth+1,i+1);ids.pop();
        }
    }
    search(0,0);
    return {choice,best,nodes};
}
const jobs=JSON.parse(fs.readFileSync(0,'utf8'));
console.log(JSON.stringify(jobs.map(solve)));
