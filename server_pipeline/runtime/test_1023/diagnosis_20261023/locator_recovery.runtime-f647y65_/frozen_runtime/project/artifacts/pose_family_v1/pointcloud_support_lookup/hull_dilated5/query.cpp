#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <vector>
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
static bool inside_closed(double x,double y,const double* v,int64_t n){
 const double f=64.*std::numeric_limits<double>::epsilon();
 double lx=v[0],hx=v[0],ly=v[1],hy=v[1],scale=std::max({1.,std::abs(x),std::abs(y)});
 for(int64_t i=0;i<n;++i){lx=std::min(lx,v[2*i]);hx=std::max(hx,v[2*i]);ly=std::min(ly,v[2*i+1]);hy=std::max(hy,v[2*i+1]);scale=std::max({scale,std::abs(v[2*i]),std::abs(v[2*i+1])});}
 double ct=f*scale;if(x<lx-ct||x>hx+ct||y<ly-ct||y>hy+ct)return false;
 if(n==1)return std::abs(x-v[0])<=ct&&std::abs(y-v[1])<=ct;
 for(int64_t i=0;i<(n==2?1:n);++i){int64_t j=(i+1)%n;double dx=v[2*j]-v[2*i],dy=v[2*j+1]-v[2*i+1];double a=dx*(y-v[2*i+1]),b=dy*(x-v[2*i]),cross=a-b,tol=f*std::max(1.,std::abs(a)+std::abs(b));if(n==2?std::abs(cross)>tol:cross < -tol)return false;}
 return true;
}
static bool inside(double x,double y,const double* v,int64_t n){
 if(inside_closed(x,y,v,n))return true;
 const double f=64.*std::numeric_limits<double>::epsilon();
 double lx=v[0],hx=v[0],ly=v[1],hy=v[1],scale=std::max({1.,std::abs(x),std::abs(y)});
 for(int64_t i=0;i<n;++i){lx=std::min(lx,v[2*i]);hx=std::max(hx,v[2*i]);ly=std::min(ly,v[2*i+1]);hy=std::max(hy,v[2*i+1]);scale=std::max({scale,std::abs(v[2*i]),std::abs(v[2*i+1])});}
 const double slack=f*scale;if(x<lx-5.-slack||x>hx+5.+slack||y<ly-5.-slack||y>hy+5.+slack)return false;
 const int64_t edges=n>2?n:1;
 for(int64_t i=0;i<edges;++i){int64_t j=n==1?i:(i+1)%n;double dx=v[2*j]-v[2*i],dy=v[2*j+1]-v[2*i+1];double vx=x-v[2*i],vy=y-v[2*i+1],len=dx*dx+dy*dy;double t=len>0?std::max(0.,std::min(1.,(vx*dx+vy*dy)/len)):0.;double ex=vx-t*dx,ey=vy-t*dy,d2=ex*ex+ey*ey;if(d2<=25.+f*std::max(25.,std::abs(ex*ex)+std::abs(ey*ey)))return true;}
 return false;
}
extern "C" int dilated_hull_contains(double x,double y,const double*v,int64_t n){return inside(x,y,v,n);}
extern "C" int64_t query_dilated_hulls(const double* obs,const uint8_t* ot,int m,int robust,
 const double* hxy,const int64_t* hoff,const int64_t* foff,const uint8_t* st,const int32_t* sf,
 const int64_t* coff,const uint32_t* cs,double h,int gx,int gy,int nx,int ny,
 int32_t* out,double* stats){
 auto begin=Clock::now();std::fill(stats,stats+8,0.);if(m<4)return 0;int required=robust?std::max(4,m-3):m;
 std::vector<std::vector<int32_t>> fs(m);std::vector<int64_t> keys(m,-1);int cells=nx*ny;
 for(int j=0;j<m;++j){double xx=std::floor(obs[2*j]/h)-gx,yy=std::floor(obs[2*j+1]/h)-gy;if(xx<0||xx>=nx||yy<0||yy>=ny)continue;int c=(ot[j]-1)*cells+(int)yy*nx+(int)xx;keys[j]=c;int32_t last=-1;
  for(int64_t p=coff[c];p<coff[c+1];++p){int32_t f=sf[cs[p]];if(f!=last){fs[j].push_back(f);last=f;}}
  stats[6]+=coff[c+1]-coff[c];
 }
 std::vector<int32_t> candidates;
 if(robust){std::map<int32_t,int> votes;for(auto&a:fs)for(auto f:a)++votes[f];for(auto [f,n]:votes)if(n>=required)candidates.push_back(f);}
 else{std::sort(fs.begin(),fs.end(),[](const auto&a,const auto&b){return a.size()<b.size();});candidates=fs[0];for(int j=1;j<m&&!candidates.empty();++j){std::vector<int32_t> tmp;tmp.reserve(candidates.size());std::set_intersection(candidates.begin(),candidates.end(),fs[j].begin(),fs[j].end(),std::back_inserter(tmp));candidates.swap(tmp);}}
 auto indexed=Clock::now();stats[0]=ms(begin,indexed);stats[4]=candidates.size();int64_t returns=0;
 int observed[3]={0,0,0};for(int i=0;i<m;++i)++observed[ot[i]];
 for(int32_t f:candidates){int64_t lo=foff[f],hi=foff[f+1];int K=hi-lo;if(K>63)return -1;int ct[3]={0,0,0};for(int64_t s=lo;s<hi;++s)++ct[st[s]];if(std::min(ct[1],observed[1])+std::min(ct[2],observed[2])<required)continue;
  auto exactstart=Clock::now();std::vector<uint64_t> edges(m,0);int nonempty=0;
  for(int j=0;j<m;++j){if(keys[j]<0)continue;int64_t c=keys[j];const uint32_t*a=cs+coff[c],*b=cs+coff[c+1];a=std::lower_bound(a,b,(uint32_t)lo);for(;a!=b&&*a<hi;++a){int64_t s=*a;if(st[s]!=ot[j])continue;++stats[5];if(inside(obs[2*j],obs[2*j+1],hxy+2*hoff[s],hoff[s+1]-hoff[s]))edges[j]|=uint64_t(1)<<(s-lo);}if(edges[j])++nonempty;}
  auto exactend=Clock::now();stats[1]+=ms(exactstart,exactend);if(nonempty<required)continue;
  auto matchstart=Clock::now();std::vector<int> owner(K,-1),order(m);for(int j=0;j<m;++j)order[j]=j;std::sort(order.begin(),order.end(),[&](int a,int b){return __builtin_popcountll(edges[a])<__builtin_popcountll(edges[b]);});
  std::function<bool(int,uint64_t&)> aug=[&](int j,uint64_t&seen){uint64_t avail=edges[j]&~seen;while(avail){int s=__builtin_ctzll(avail);uint64_t bit=uint64_t(1)<<s;avail&=~bit;if(seen&bit)continue;seen|=bit;if(owner[s]<0||aug(owner[s],seen)){owner[s]=j;return true;}}return false;};
  int matched=0;for(auto j:order){uint64_t seen=0;if(aug(j,seen))++matched;}auto matchend=Clock::now();stats[2]+=ms(matchstart,matchend);++stats[7];if(matched>=required)out[returns++]=f;
 }
 stats[3]=ms(begin,Clock::now());return returns;
}
