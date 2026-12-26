#include <algorithm>
#include <cmath>
#include <random>
#include <iostream>
#include <iomanip>
#include <cstdint>
using namespace std;
long long C(int n,int k){long long a=1;for(int j=1;j<=k;j++)a=a*(n-j+1)/j;return a;}
int main(){
 int W[2][7][3];
 for(int b=0;b<2;b++)for(int h=0;h<=6;h++)for(int r=2;r<=4;r++)
 W[b][h][r-2]=(6-r)*C(h,r)+b*(7-r)*C(h,r-1);
 cout<<setprecision(16);
 for(int seed=-1;seed<32768;seed++){
 mt19937 g(670000+seed);uniform_int_distribution<int> randball(0,44);
 uint64_t past[1254];double acc[1245][4]={};
 for(int i=0;i<1254;i++){
 uint64_t m=0,b=0;
 for(int k=0;k<7;k++){
 int z;if(seed<0){if(!(cin>>z)||z<0||z>=45)return 2;}else z=randball(g);
 uint64_t bit=1ULL<<z;if(m&bit){if(seed<0)return 3;k--;continue;}
 if(k<6)m|=bit;else b=bit;
 }
 past[i]=m;if(i<10)continue;
 int sums[3]={};
 for(int j=0;j<i;j++){
 auto w=W[!!(b&past[j])][__builtin_popcountll(m&past[j])];
 for(int a=0;a<3;a++)sums[a]+=w[a];
 }
 double avg=0;
 for(int r=2;r<=4;r++){
 double v=10.*8145060*sums[r-2]/(6.*i*C(6,r)*C(45-r,6-r))-10;
 avg+=v;acc[i-9][r-2]=acc[i-10][r-2]+v;
 }
 acc[i-9][3]=acc[i-10][3]+avg/3;
 }
 double value[138][5]={}; int active[138][5]={};
 int edge[]={275,690,828,966,1104,1242};
 for(int p=0;p<138;p++)for(int a=138+p;a<1242;a+=138){
 if(acc[a][2]>=acc[a-138][2])continue;
 for(int j=0;j<5;j++){
 int lo=max(edge[j],a),hi=min(edge[j+1],a+138);
 if(lo<hi){value[p][j]+=acc[hi][2]-acc[lo][2];active[p][j]+=hi-lo;}
 }}
 cout<<seed<<','<<(acc[1242][2]-acc[690][2])/552;
 int fixed=0; double impact[552]={};int changes=0;
 for(int j=1;j<=4;j++){
 int best=0;long long top=-1000000000000000LL;
 for(int p=0;p<138;p++){
 double total=0;for(int k=0;k<j;k++)total+=value[p][k];
 long long score=__builtin_llrint(total/(edge[j]-275)*1e12);
 if(score>top){best=p;top=score;}
 }
 if(j==1)fixed=best;
 for(int t=edge[j];t<edge[j+1];t++){
 auto use=[&](int p){int a=t-(t-p)%138;return int(acc[a][2]<acc[a-138][2]);};
 int change=use(best)-use(fixed);
 impact[t-690]=change*(acc[t+1][2]-acc[t][2]);changes+=abs(change);
 }
 }
 cout<<','<<changes;
 double prefix[553]={};
 for(int i=0;i<552;i++)prefix[i+1]=prefix[i]+impact[i];
 auto sign=[](double z){return (z>1e-9)-(z< -1e-9);};
 int dir=sign(prefix[552]),n=0,clusters=0,last=-21,run=0,longest=0;
 double best=0;
 for(int i=0;i<532;i++){
 double left=prefix[552]-(prefix[i+21]-prefix[i]);
 if(dir*sign(left)<0){
 n++;clusters+=(i-last>=21);last=i;longest=max(longest,++run);
 best=max(best,-dir*left/531);
 }else run=0;
 if(seed==-1)cerr<<setprecision(16)<<701+i<<','<<left/531<<'\n';
 }
 cout<<','<<prefix[552]/552<<','<<dir<<','<<n<<','<<clusters<<','<<longest<<','<<best<<'\n';
 }
}
