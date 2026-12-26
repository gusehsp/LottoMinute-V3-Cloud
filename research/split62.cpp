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
 for(int seed=-1;seed<16384;seed++){
 mt19937 g(650000+seed);uniform_int_distribution<int> randball(0,44);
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
 cout<<seed<<','<<(acc[1242][2]-acc[690][2])/552;
 for(int phase=0;phase<138;phase++){
 double train=0,test=0;int active=0;
 for(int a=138+phase;a<1242;a+=138){
 int lo=max(275,a),hi=min(a+138,1242);
 if(acc[a][2]<acc[a-138][2]){
 if(lo<690)train+=acc[min(hi,690)][2]-acc[lo][2];
 if(hi>690){test+=acc[hi][2]-acc[max(lo,690)][2];active+=hi-max(lo,690);}
 }
 }
 cout<<','<<train/415<<','<<test/552<<','<<active;
 }
 cout<<'\n';
 }
}
