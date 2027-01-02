#include <iostream>
#include <cstdint>
using U=uint64_t;
int main(){
 U tickets[2][10]={},table[7][7]={},details[2][45][3]={},second[2][2]={};
 for(auto &group:tickets)for(auto &mask:group)for(int i=0,x;i<6;i++){
  if(!(std::cin>>x)||x<1||x>45)return 1;
  mask|=1ULL<<(x-1);
 }
 for(U m=63;m<(1ULL<<45);){
  int best[2]={};U missing[2]={};
  for(int g=0;g<2;g++){
   for(U ticket:tickets[g]){
    int hits=__builtin_popcountll(m&ticket);
    if(hits>best[g])best[g]=hits;
    if(hits==5)missing[g]|=ticket&~m;
   }
   if(best[g]>=3)for(U b=m;b;b&=b-1)
    for(int k=3;k<=5&&k<=best[g];k++)details[g][__builtin_ctzll(b)][k-3]++;
  }
  table[best[0]][best[1]]++;
  int both=__builtin_popcountll(missing[0]&missing[1]);
  int onlya=__builtin_popcountll(missing[0])-both;
  int onlyb=__builtin_popcountll(missing[1])-both;
  second[1][1]+=both;second[1][0]+=onlya;second[0][1]+=onlyb;
  second[0][0]+=39-onlya-onlyb-both;
  U low=m&-m,high=m+low;
  m=high|(((high^m)>>2)/low);
 }
 for(auto &row:table){for(U x:row)std::cout<<x<<" ";std::cout<<"\n";}
 for(auto &row:second){for(U x:row)std::cout<<x<<" ";std::cout<<"\n";}
 for(auto &group:details)for(auto &row:group){for(U x:row)std::cout<<x<<" ";std::cout<<"\n";}
}
