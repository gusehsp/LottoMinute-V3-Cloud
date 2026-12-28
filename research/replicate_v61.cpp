// Reuse V6.0 uniform sampler, disjoint seeds and independent block boundaries.
#define main unused_v60
#include "null60.cpp"
#undef main
using Stats=std::array<int32_t,12>;
Stats blocks(int id){
 Random rng{U(id+8100000)<<32};
 Stats row{};
 for(int k=0;k<4;k++){
  int counts[45]={}; U old=0,last=0,bonus=0;
  for(int t=0;t<314;t++){
   U mask=0;
   for(int j=0;j<7;j++){
    unsigned n;U bit;
    do{n=rng.pick();bit=1ULL<<n;}while(mask&bit);
    if(j==6){row[3*k+1]+=bit==bonus;bonus=bit;break;}
    mask|=bit;
    if(t<157)counts[n]++;else row[3*k+2]+=counts[n];
   }
   row[3*k]+=__builtin_popcountll(mask&old);
   old=last;last=mask;
  }
 }
 return row;
}
int main(){
 std::vector<Stats> r(100000);
 #pragma omp parallel for
 for(int i=0;i<100000;i++)r[i]=blocks(i);
 return fwrite(r.data(),sizeof(Stats),r.size(),stdout)!=r.size();
}
