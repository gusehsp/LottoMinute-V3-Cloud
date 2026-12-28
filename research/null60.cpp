#include <cstdint>
#include <cstdio>
#include <vector>
#include <array>
#include <cassert>
using U=uint64_t;
struct Random {
 U state;
 U next(){
  U z=(state+=0x9e3779b97f4a7c15ULL);
  z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
  z=(z^(z>>27))*0x94d049bb133111ebULL;
  return z^(z>>31);
 }
 unsigned pick(){
  uint64_t v;
  do {v=(next()>>32)*45;} while(uint32_t(v)<(uint32_t(-45)%45));
  return v>>32;
 }
};
using Row=std::array<int32_t,10>;
Row run(int id){
 Random rng{(U(id+6000000)<<32)};
 Row a{};int counts[45]={},bonus[45]={},half[45]={};
 U last=0,older=0,b=0;
 for(int t=0;t<1256;t++){
  U mask=0;int sum=0;
  for(int j=0;j<7;j++){
   unsigned n;U bit;
   do{n=rng.pick();bit=1ULL<<n;}while(mask&bit);
   if(j==6){
    a[4]+=bool(mask&b);a[5]+=bool(last&bit);a[6]+=bit==b;
    b=bit;bonus[n]++;break;
   }
   mask|=bit;counts[n]++;sum+=n+1;
   if(t<628)half[n]++;
  }
  a[2]+=__builtin_popcountll(mask&last);
  a[3]+=__builtin_popcountll(mask&older);
  a[7]+=__builtin_popcountll(mask&(mask>>1));
  a[8]+=(sum-138)*(sum-138);
  older=last;last=mask;
 }
 for(int n=0;n<45;n++){
  a[0]+=counts[n]*counts[n];a[1]+=bonus[n]*bonus[n];
  a[9]+=half[n]*(counts[n]-half[n]);
 }
 return a;
}
int main(){
 std::vector<Row> rows(1000000);
 #pragma omp parallel for schedule(static)
 for(int i=0;i<1000000;i++) rows[i]=run(i);
 assert(rows[0]==run(0)&&rows.back()==run(999999));
 return fwrite(rows.data(),sizeof(Row),rows.size(),stdout)!=rows.size();
}
