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
 mt19937 g(557000+seed);uniform_int_distribution<int> randball(0,44);
 uint64_t past[1254];double acc[555][4]={};
 for(int i=0;i<1254;i++){
 uint64_t m=0,b=0;
 for(int k=0;k<7;k++){
 int z;if(seed<0){if(!(cin>>z)||z<0||z>=45)return 2;}else z=randball(g);
 uint64_t bit=1ULL<<z;if(m&bit){if(seed<0)return 3;k--;continue;}
 if(k<6)m|=bit;else b=bit;
 }
 past[i]=m;if(i<700)continue;
 int sums[3]={};
 for(int j=0;j<i;j++){
 auto w=W[!!(b&past[j])][__builtin_popcountll(m&past[j])];
 for(int a=0;a<3;a++)sums[a]+=w[a];
 }
 double avg=0;
 for(int r=2;r<=4;r++){
 double v=10.*8145060*sums[r-2]/(6.*i*C(6,r)*C(45-r,6-r))-10;
 avg+=v;acc[i-699][r-2]=acc[i-700][r-2]+v;
 }
 acc[i-699][3]=acc[i-700][3]+avg/3;
 }
 cout<<seed;
 for(int n=2;n<=6;n++)for(int a=0;a<4;a++){
 double lo=1e9,hi=-1e9;int s=0;
 for(int j=0;j<n;j++){int e=s+554/n+(j<554%n);double v=(acc[e][a]-acc[s][a])/(e-s);lo=min(lo,v);hi=max(hi,v);s=e;}
 cout<<','<<hi-lo;}
 cout<<'\n';
 }
}
