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
 double cdf[3][7][6]={},u[6]={};
 for(int k=0;k<6;k++){
 for(int a=0;a<=k;a++)u[k]+=C(6,a)*C(39,6-a)/8145060.;
 for(int r=2;r<=4;r++)for(int h=0;h<7;h++)for(int a=0;a<=r;a++)for(int b=0;b<=6-r;b++)if(a+b<=k)
 cdf[r-2][h][k]+=double(C(h,a)*C(6-h,r-a))*C(6-a,b)*C(39-r+a,6-r-b)/(C(6,r)*C(45-r,6-r));
 }
 cout<<setprecision(16);
 for(int seed=-1;seed<16384;seed++){
 mt19937 g(670000+seed);uniform_int_distribution<int> randball(0,44);
 uint64_t past[1254];double acc[1245][4]={},gain4[2][4]={};
 for(int i=0;i<1254;i++){
 uint64_t m=0,b=0;
 for(int k=0;k<7;k++){
 int z;if(seed<0){if(!(cin>>z)||z<0||z>=45)return 2;}else z=randball(g);
 uint64_t bit=1ULL<<z;if(m&bit){if(seed<0)return 3;k--;continue;}
 if(k<6)m|=bit;else b=bit;
 }
 past[i]=m;if(i<10)continue;
 int sums[3]={},hist[7]={};
 for(int j=0;j<i;j++){
 int h=__builtin_popcountll(m&past[j]);hist[h]++;auto w=W[!!(b&past[j])][h];
 for(int a=0;a<3;a++)sums[a]+=w[a];
 }
 double avg=0;
 for(int r=2;r<=4;r++){
 double v=10.*8145060*sums[r-2]/(6.*i*C(6,r)*C(45-r,6-r))-10;
 avg+=v;acc[i-9][r-2]=acc[i-10][r-2]+v;
 }
 double delta[4]={};
 if(i>=700)for(int k=0;k<6;k++){
 double z=u[k],f[4]={};
 for(int r=0;r<3;r++){
 double a=0;for(int h=0;h<7;h++)a+=hist[h]*cdf[r][h][k];
 f[r]=.9*z+.1*a/i;f[3]+=f[r]/3;
 }
 for(int r=0;r<4;r++){double a=f[r];delta[r]+=z*z*z*z*z-a*a*a*a*a;}
 }
 if(i>=700 && i<1252)for(int r=0;r<4;r++)gain4[(i-700)/276][r]+=delta[r];
 acc[i-9][3]=acc[i-10][3]+delta[2];
 }
 double value[138][5]={}; int active[138][5]={};
 int edge[]={275,690,828,966,1104,1242};
 for(int p=0;p<138;p++)for(int a=138+p;a<1242;a+=138){
 if(acc[a][2]>=acc[a-138][2])continue;
 for(int j=0;j<5;j++){
 int lo=max(edge[j],a),hi=min(edge[j+1],a+138);
 if(lo<hi){value[p][j]+=acc[hi][2]-acc[lo][2];active[p][j]+=hi-lo;}
 }}
 cout<<seed;
 for(int h=0;h<2;h++){
 double mix=0;int lo=690+h*276,hi=lo+276;
 for(int r=0;r<3;r++){double v=(acc[hi][r]-acc[lo][r])/276;mix+=v/3;cout<<','<<v<<','<<gain4[h][r]/276;}
 cout<<','<<mix<<','<<gain4[h][3]/276;
 }
 int fixed=0;
 for(int j=1;j<=4;j++){
 int best=0;long long top=-1000000000000000LL;
 for(int p=0;p<138;p++){
 double total=0;for(int k=0;k<j;k++)total+=value[p][k];
 long long score=__builtin_llrint(total/(edge[j]-275)*1e12);
 if(score>top){best=p;top=score;}
 }
 if(j==1)fixed=best;
 for(int p:{fixed,best,116}){
 double gain=0;
 for(int t=edge[j];t<edge[j+1];t++){
 int a=t-(t-p)%138;
 if(acc[a][2]<acc[a-138][2])gain+=acc[t+1][3]-acc[t][3];
 }
 cout<<','<<value[p][j]/138<<','<<gain/138;
 }
 }
 cout<<'\n';
 }
}
