#include <array>
#include <cstdint>
#include <iostream>
#include <vector>
using U=uint64_t;
int main(){
 std::array<U,10> T{};
 for(auto &m:T)for(int j=0,x;j<6;j++){if(!(std::cin>>x)||x<1||x>45)return 1;m|=1ULL<<(x-1);}
 for(auto m:T)if(__builtin_popcountll(m)!=6)return 2;
 U C[46][7]={};
 for(int i=0;i<=45;i++){C[i][0]=1;if(i)for(int j=1;j<=6;j++)C[i][j]=C[i-1][j]+C[i-1][j-1];}
 std::vector<int> seen(C[45][6]);
 int n=0;
 auto id=[&](U m){int z=0;for(int k=1;k<=6;k++,m&=m-1)z+=C[__builtin_ctzll(m)][k];return z;};
 for(int x;std::cin>>x;){
  U m=1ULL<<(x-1);
  for(int j=1;j<6;j++){if(!(std::cin>>x))return 3;m|=1ULL<<(x-1);}
  if(__builtin_popcountll(m)!=6)return 4;
  ++n;seen[id(m)]++;
  for(U s=m;s;s&=s-1)for(U d=((1ULL<<45)-1)^m;d;d&=d-1)
   seen[id(m^(s&-s)^(d&-d))]++;
 }
 if(n!=1256)return 5;
 long hist[3][7]={},many[11]={},frequency[1257]={},second=0;
 for(U m=63;m<(1ULL<<45);){
  int a=0,b=0,count=0;
  for(int i=0;i<10;++i){
   int h=__builtin_popcountll(T[i]&m);int& mx=(i<5?a:b);
   if(h>mx)mx=h;
   count+=h>=3;second+=h==5;
  }
  ++hist[0][a];++hist[1][b];++hist[2][std::max(a,b)];++many[count];++frequency[seen[id(m)]];
  U x=m&-m,y=m+x;m=y|(((y^m)>>2)/x);
 }
 for(auto& row:hist){for(auto x:row)std::cout<<x<<" ";std::cout<<"\n";}
 for(auto x:many)std::cout<<x<<" ";
 std::cout<<"\n"<<second<<"\n";
 for(int k=0;k<=1256;k++)if(frequency[k])std::cout<<k<<" "<<frequency[k]<<"\n";
}
