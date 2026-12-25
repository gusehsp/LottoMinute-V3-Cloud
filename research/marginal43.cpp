#include <iostream>
#include <iomanip>
#include <vector>
int main(){
 int n;
 std::cout<<std::setprecision(17);
 while(std::cin>>n){
 if(n<7||n>45)return 1;
 std::vector<double> q(n),excluded(n);
 for(auto &x:q)if(!(std::cin>>x))return 2;
 double total=0; long long count=0;
 for(int a=0;a<n-5;a++)
 for(int b=a+1;b<n-4;b++)
 for(int c=b+1;c<n-3;c++)
 for(int d=c+1;d<n-2;d++)
 for(int e=d+1;e<n-1;e++){
 double s=q[a]+q[b]+q[c]+q[d]+q[e],sub=0;
 for(int f=e+1;f<n;f++){
 double t=s+q[f],w=(.9+.1*n/6*t)/(1-t);
 sub+=w;excluded[f]+=w;count++;
 }
 total+=sub;
 for(int i:{a,b,c,d,e})excluded[i]+=sub;
 }
 std::cout<<count;
 for(int i=0;i<n;i++){
 double inclusion=.9*6/n+.1*(q[i]+(1-q[i])*5/(n-1));
 std::cout<<" "<<.9*(1-inclusion)/(n-6)+.1*q[i]*(total-excluded[i])/count;
 }
 std::cout<<"\n";
 }
}
