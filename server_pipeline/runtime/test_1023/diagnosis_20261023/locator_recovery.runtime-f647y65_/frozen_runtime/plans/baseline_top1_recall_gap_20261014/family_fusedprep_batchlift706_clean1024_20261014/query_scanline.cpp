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
struct Bounds {double lx,hx,ly,hy,scale;};
static Bounds bounds(double x,double y,const double* v,int64_t n){
 double lx=v[0],hx=v[0],ly=v[1],hy=v[1],scale=std::max({1.,std::abs(x),std::abs(y)});
 for(int64_t i=0;i<n;++i){lx=std::min(lx,v[2*i]);hx=std::max(hx,v[2*i]);ly=std::min(ly,v[2*i+1]);hy=std::max(hy,v[2*i+1]);scale=std::max({scale,std::abs(v[2*i]),std::abs(v[2*i+1])});}
 return {lx,hx,ly,hy,scale};
}
static bool inside_closed(double x,double y,const double* v,int64_t n,const Bounds& z){
 const double f=64.*std::numeric_limits<double>::epsilon();
 const double lx=z.lx,hx=z.hx,ly=z.ly,hy=z.hy,scale=z.scale;
 double ct=f*scale;if(x<lx-ct||x>hx+ct||y<ly-ct||y>hy+ct)return false;
 if(n==1)return std::abs(x-v[0])<=ct&&std::abs(y-v[1])<=ct;
 for(int64_t i=0;i<(n==2?1:n);++i){int64_t j=(i+1)%n;double dx=v[2*j]-v[2*i],dy=v[2*j+1]-v[2*i+1];double a=dx*(y-v[2*i+1]),b=dy*(x-v[2*i]),cross=a-b,tol=f*std::max(1.,std::abs(a)+std::abs(b));if(n==2?std::abs(cross)>tol:cross < -tol)return false;}
 return true;
}
static bool inside(double x,double y,const double* v,int64_t n){
 const Bounds z=bounds(x,y,v,n);
 if(inside_closed(x,y,v,n,z))return true;
 const double f=64.*std::numeric_limits<double>::epsilon();
 const double lx=z.lx,hx=z.hx,ly=z.ly,hy=z.hy,scale=z.scale;
 const double slack=f*scale;if(x<lx-5.-slack||x>hx+5.+slack||y<ly-5.-slack||y>hy+5.+slack)return false;
 const int64_t edges=n>2?n:1;
 for(int64_t i=0;i<edges;++i){int64_t j=n==1?i:(i+1)%n;double dx=v[2*j]-v[2*i],dy=v[2*j+1]-v[2*i+1];double vx=x-v[2*i],vy=y-v[2*i+1],len=dx*dx+dy*dy;double t=len>0?std::max(0.,std::min(1.,(vx*dx+vy*dy)/len)):0.;double ex=vx-t*dx,ey=vy-t*dy,d2=ex*ex+ey*ey;if(d2<=25.+f*std::max(25.,std::abs(ex*ex)+std::abs(ey*ey)))return true;}
 return false;
}
extern "C" int dilated_hull_contains(double x,double y,const double*v,int64_t n){return inside(x,y,v,n);}

// Coarse family candidates only. All lists and family slot intervals are sorted.
static const uint32_t* advance_ge(const uint32_t* a,const uint32_t* z,uint32_t value){
 if(a==z || *a>=value)return a;
 size_t n=z-a, step=1;
 while(step<n && a[step]<value){if(step>n/2){step=n;break;}step*=2;}
 size_t lo=step/2+1;
 // If the final step was capped to n, previous exponential lower bound can
 // be smaller than n/2. Starting at a is safe and keeps search exact.
 if(step==n)lo=0;
 return std::lower_bound(a+lo,a+std::min(n,step+1),value);
}
static std::vector<int32_t> strict_candidates(int m,const int64_t* keys,const int64_t* foff,const int32_t* sf,const int64_t* coff,const uint32_t* cs,int64_t* work=nullptr){
 std::vector<int> order(m);for(int j=0;j<m;++j)order[j]=j;
 auto size=[&](int j)->int64_t{return keys[j]<0?0:coff[keys[j]+1]-coff[keys[j]];};
 std::stable_sort(order.begin(),order.end(),[&](int a,int b){return size(a)<size(b);});
 std::vector<int32_t> candidates;if(m==0||size(order[0])==0)return candidates;
 int64_t c=keys[order[0]];int32_t last=-1;
 if(work){work[0]=coff[c+1]-coff[c];work[1]=0;work[2]=1;}
 for(int64_t p=coff[c];p<coff[c+1];++p){int32_t f=sf[cs[p]];if(f!=last){candidates.push_back(f);last=f;}}
 for(int oi=1;oi<m&&!candidates.empty();++oi){
  c=keys[order[oi]];const uint32_t* a=cs+coff[c];const uint32_t* z=cs+coff[c+1];
  std::vector<int32_t> next;next.reserve(candidates.size());
  if(work)++work[2];
  for(int32_t f:candidates){
   if(work)++work[1];
   a=advance_ge(a,z,(uint32_t)foff[f]);if(a==z)break;
   if(*a<(uint32_t)foff[f+1])next.push_back(f);
  }
  candidates.swap(next);
 }
 return candidates;
}
extern "C" int64_t coarse_optimized(int m,const int64_t*keys,const int64_t*foff,const int32_t*sf,const int64_t*coff,const uint32_t*cs,int32_t*out,int64_t*work){
 if(work)std::fill(work,work+3,0);auto v=strict_candidates(m,keys,foff,sf,coff,cs,work);std::copy(v.begin(),v.end(),out);return v.size();
}
extern "C" int64_t coarse_reference(int m,const int64_t*keys,const int64_t*foff,const int32_t*sf,const int64_t*coff,const uint32_t*cs,int32_t*out,int64_t*work){
 std::vector<std::vector<int32_t>> fs(m);if(m==0)return 0;
 for(int j=0;j<m;++j){if(keys[j]<0)continue;int64_t c=keys[j];int32_t last=-1;for(int64_t p=coff[c];p<coff[c+1];++p){int32_t f=sf[cs[p]];if(f!=last){fs[j].push_back(f);last=f;}}}
 std::sort(fs.begin(),fs.end(),[](const auto&a,const auto&b){return a.size()<b.size();});auto v=fs[0];
 for(int j=1;j<m&&!v.empty();++j){std::vector<int32_t> t;t.reserve(v.size());std::set_intersection(v.begin(),v.end(),fs[j].begin(),fs[j].end(),std::back_inserter(t));v.swap(t);}
 std::copy(v.begin(),v.end(),out);return v.size();
}

extern "C" int64_t query_dilated_hulls(const double* obs,const uint8_t* ot,int m,int robust,
 const double* hxy,const int64_t* hoff,const int64_t* foff,const uint8_t* st,const int32_t* sf,
 const int64_t* coff,const uint32_t* cs,double h,int gx,int gy,int nx,int ny,
 int32_t* out,double* stats){
 auto begin=Clock::now();std::fill(stats,stats+8,0.);if(m<4)return 0;int required=robust?std::max(4,m-3):m;

 std::vector<int64_t> keys(m,-1);int cells=nx*ny;
 for(int j=0;j<m;++j){double xx=std::floor(obs[2*j]/h)-gx,yy=std::floor(obs[2*j+1]/h)-gy;if(xx<0||xx>=nx||yy<0||yy>=ny)continue;int c=(ot[j]-1)*cells+(int)yy*nx+(int)xx;keys[j]=c;stats[6]+=coff[c+1]-coff[c];}
 std::vector<int32_t> candidates;
 if(!robust){candidates=strict_candidates(m,keys.data(),foff,sf,coff,cs);}
 else{
  std::vector<std::vector<int32_t>> fs(m);
  for(int j=0;j<m;++j){if(keys[j]<0)continue;int64_t c=keys[j];int32_t last=-1;for(int64_t p=coff[c];p<coff[c+1];++p){int32_t f=sf[cs[p]];if(f!=last){fs[j].push_back(f);last=f;}}}
  std::map<int32_t,int> votes;for(auto&a:fs)for(auto f:a)++votes[f];for(auto [f,n]:votes)if(n>=required)candidates.push_back(f);
 }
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


#include <queue>
#include <cstring>
static int cover128(int a,int b,int* out){int n=0;a+=128;b+=129;while(a<b){if(a&1)out[n++]=a++;if(b&1)out[n++]=--b;a/=2;b/=2;}return n;}
static int path128(int a,int* out){int n=0;for(a+=128;a;a/=2)out[n++]=a;return n;}
static int key_tree(int ty,int x,int y){return ((ty-1)*256+y)*256+x;}
extern "C" int count_rects(int64_t lo,int64_t hi,const uint32_t* ids,const int64_t* ho,const double* xy,const uint8_t* ty,uint8_t* rect,int64_t* counts,int64_t* diff){
 for(int64_t ii=lo;ii<hi;ii++){int64_t s=ids?ids[ii]:ii;int64_t begin=ho[s],end=ho[s+1];if(begin>=end)return 1;double lx=xy[2*begin],hx=lx,ly=xy[2*begin+1],hy=ly;for(int64_t j=begin+1;j<end;j++){lx=std::min(lx,xy[2*j]);hx=std::max(hx,xy[2*j]);ly=std::min(ly,xy[2*j+1]);hy=std::max(hy,xy[2*j+1]);}
 int a=std::max(0,(int)std::floor((lx-5.)/2.)-22-1),b=std::min(115,(int)std::floor((hx+5.)/2.)-22+1),c=std::max(0,(int)std::floor((ly-5.)/2.)-22-1),d=std::min(115,(int)std::floor((hy+5.)/2.)-22+1);if(a>b||c>d||ty[s]<1||ty[s]>2)return 2;
 rect[4*s]=a;rect[4*s+1]=b;rect[4*s+2]=c;rect[4*s+3]=d;int X[16],Y[16],nx=cover128(a,b,X),ny=cover128(c,d,Y);for(int y=0;y<ny;y++)for(int x=0;x<nx;x++)counts[key_tree(ty[s],X[x],Y[y])]++;
 int64_t* df=diff+(ty[s]-1)*117*117;df[c*117+a]++;df[c*117+b+1]--;df[(d+1)*117+a]--;df[(d+1)*117+b+1]++;
 }return 0;
}
extern "C" void fill_rects(int64_t lo,int64_t hi,const uint32_t*ids,const uint8_t*ty,const uint8_t*rect,int64_t*cur,uint32_t*out){
 for(int64_t ii=lo;ii<hi;ii++){uint32_t s=ids?ids[ii]:ii;int X[16],Y[16];const uint8_t*r=rect+4LL*s;int nx=cover128(r[0],r[1],X),ny=cover128(r[2],r[3],Y);for(int y=0;y<ny;y++)for(int x=0;x<nx;x++){int k=key_tree(ty[s],X[x],Y[y]);out[cur[k]++]=s;}}
}
extern "C" void fill_dense(int64_t n,const uint32_t*ids,const uint8_t*ty,const uint8_t*rect,int64_t*cur,uint32_t*out){
 for(int64_t ii=0;ii<n;ii++){uint32_t s=ids[ii];const uint8_t*r=rect+4LL*s;for(int y=r[2];y<=r[3];y++)for(int x=r[0];x<=r[1];x++)out[cur[(ty[s]-1)*116*116+y*116+x]++]=s;}
}
struct Span{const uint32_t*a,*b;};
static int spans(int c,const int64_t*off,const uint32_t*data,Span* out){int ty=c/(116*116)+1,cell=c%(116*116),x=cell%116,y=cell/116;int X[8],Y[8],nx=path128(x,X),ny=path128(y,Y),n=0;for(int yi=0;yi<ny;yi++)for(int xi=0;xi<nx;xi++){int k=key_tree(ty,X[xi],Y[yi]);if(off[k]<off[k+1])out[n++]={data+off[k],data+off[k+1]};}return n;}
extern "C" int64_t verify_cell(int c,const int64_t*off,const uint32_t*data,const uint32_t*expect,int64_t n){
 Span z[64];int k=spans(c,off,data,z);int64_t count=0;std::priority_queue<uint64_t,std::vector<uint64_t>,std::greater<uint64_t>> q;
 for(int i=0;i<k;i++){count+=z[i].b-z[i].a;q.push((uint64_t(*z[i].a)<<32)|i);}if(count!=n)return -1;
 for(int64_t i=0;i<n;i++){uint64_t v=q.top();q.pop();if((uint32_t)(v>>32)!=expect[i])return i+1;uint32_t j=v;if(++z[j].a!=z[j].b)q.push((uint64_t(*z[j].a)<<32)|j);}return 0;
}
static bool slot_rect_hit(int c,int64_t s,const uint8_t*st,const uint8_t*rect){if(c<0)return false;int ty=c/(116*116)+1,cell=c%(116*116),x=cell%116,y=cell/116;const uint8_t*r=rect+4*s;return st[s]==ty&&r[0]<=x&&x<=r[1]&&r[2]<=y&&y<=r[3];}
static std::vector<int32_t> cell_families(int c,int F,const int32_t*sf,const int64_t*to,const uint32_t*td){
 std::vector<int32_t> out;if(c<0)return out;std::vector<uint64_t> bits((F+63)/64,0);Span z[64];int k=spans(c,to,td,z);for(int i=0;i<k;i++)for(auto p=z[i].a;p!=z[i].b;p++){int f=sf[*p];bits[f>>6]|=uint64_t(1)<<(f&63);}
 for(int i=0;i<(int)bits.size();i++){uint64_t b=bits[i];while(b){int j=__builtin_ctzll(b);out.push_back(i*64+j);b&=b-1;}}return out;
}
static std::vector<int32_t> tree_candidates(int m,int robust,const int64_t*keys,int F,const int64_t*foff,const uint8_t*st,const int32_t*sf,const int64_t*coff,const uint8_t*rect,const int64_t*to,const uint32_t*td){
 if(robust){std::vector<int> votes(F,0);for(int j=0;j<m;j++)for(int f:cell_families(keys[j],F,sf,to,td))votes[f]++;std::vector<int32_t> out;int required=std::max(4,m-3);for(int f=0;f<F;f++)if(votes[f]>=required)out.push_back(f);return out;}
 std::vector<int> order(m);for(int j=0;j<m;j++)order[j]=j;auto size=[&](int j)->int64_t{return keys[j]<0?0:coff[keys[j]+1]-coff[keys[j]];};std::stable_sort(order.begin(),order.end(),[&](int a,int b){return size(a)<size(b);});if(m==0||size(order[0])==0)return {};
 auto out=cell_families(keys[order[0]],F,sf,to,td);for(int oi=1;oi<m&&!out.empty();oi++){std::vector<int32_t> next;next.reserve(out.size());int c=keys[order[oi]];for(int f:out){bool hit=false;for(int64_t s=foff[f];s<foff[f+1];s++)if(slot_rect_hit(c,s,st,rect)){hit=true;break;}if(hit)next.push_back(f);}out.swap(next);}return out;
}
extern "C" int64_t coarse_tree(int m,int robust,const int64_t*keys,int F,const int64_t*foff,const uint8_t*st,const int32_t*sf,const int64_t*coff,const uint8_t*rect,const int64_t*to,const uint32_t*td,int32_t*out){auto v=tree_candidates(m,robust,keys,F,foff,st,sf,coff,rect,to,td);std::copy(v.begin(),v.end(),out);return v.size();}

extern "C" int64_t query_scanline(const double* obs,const uint8_t* ot,int m,int robust,
 const double* hxy,const int64_t* hoff,const int64_t* foff,const uint8_t* st,const int32_t* sf,
 const int64_t* coff,const uint8_t* rect,const int64_t* to,const uint32_t* td,int F,double h,int gx,int gy,int nx,int ny,
 int32_t* out,double* stats){
 auto begin=Clock::now();std::fill(stats,stats+8,0.);if(m<4)return 0;int required=robust?std::max(4,m-3):m;

 std::vector<int64_t> keys(m,-1);int cells=nx*ny;
 for(int j=0;j<m;++j){double xx=std::floor(obs[2*j]/h)-gx,yy=std::floor(obs[2*j+1]/h)-gy;if(xx<0||xx>=nx||yy<0||yy>=ny)continue;int c=(ot[j]-1)*cells+(int)yy*nx+(int)xx;keys[j]=c;stats[6]+=coff[c+1]-coff[c];}
 std::vector<int32_t> candidates=tree_candidates(m,robust,keys.data(),F,foff,st,sf,coff,rect,to,td);
 auto indexed=Clock::now();stats[0]=ms(begin,indexed);stats[4]=candidates.size();int64_t returns=0;
 int observed[3]={0,0,0};for(int i=0;i<m;++i)++observed[ot[i]];
 for(int32_t f:candidates){int64_t lo=foff[f],hi=foff[f+1];int K=hi-lo;if(K>63)return -1;int ct[3]={0,0,0};for(int64_t s=lo;s<hi;++s)++ct[st[s]];if(std::min(ct[1],observed[1])+std::min(ct[2],observed[2])<required)continue;
  auto exactstart=Clock::now();std::vector<uint64_t> edges(m,0);int nonempty=0;
  for(int j=0;j<m;++j){if(keys[j]<0)continue;int64_t c=keys[j];for(int64_t s=lo;s<hi;++s){if(!slot_rect_hit(c,s,st,rect))continue;++stats[5];if(inside(obs[2*j],obs[2*j+1],hxy+2*hoff[s],hoff[s+1]-hoff[s]))edges[j]|=uint64_t(1)<<(s-lo);}if(edges[j])++nonempty;}
  auto exactend=Clock::now();stats[1]+=ms(exactstart,exactend);if(nonempty<required)continue;
  auto matchstart=Clock::now();std::vector<int> owner(K,-1),order(m);for(int j=0;j<m;++j)order[j]=j;std::sort(order.begin(),order.end(),[&](int a,int b){return __builtin_popcountll(edges[a])<__builtin_popcountll(edges[b]);});
  std::function<bool(int,uint64_t&)> aug=[&](int j,uint64_t&seen){uint64_t avail=edges[j]&~seen;while(avail){int s=__builtin_ctzll(avail);uint64_t bit=uint64_t(1)<<s;avail&=~bit;if(seen&bit)continue;seen|=bit;if(owner[s]<0||aug(owner[s],seen)){owner[s]=j;return true;}}return false;};
  int matched=0;for(auto j:order){uint64_t seen=0;if(aug(j,seen))++matched;}auto matchend=Clock::now();stats[2]+=ms(matchstart,matchend);++stats[7];if(matched>=required)out[returns++]=f;
 }
 stats[3]=ms(begin,Clock::now());return returns;
}
