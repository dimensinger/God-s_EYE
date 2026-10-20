#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
#include <tuple>
#include <vector>
using Node=std::tuple<double,int64_t,int64_t,int64_t,int64_t,int64_t>;
using Hit=std::tuple<double,uint64_t,int64_t>;
constexpr int64_t LEAVES=262144;
constexpr double EPS=64*2.220446049250313080847263336181640625e-16;
static double lower(const double*q,const double*b,int depth,int x,int y,int z){
 int ix[4]={x,x,y,z}; double v=0;
 for(int j=0;j<4;++j){double lo=b[((depth*64+ix[j])*2)*4+j],hi=b[((depth*64+ix[j])*2+1)*4+j]; double d=std::max(std::max(lo-q[j],q[j]-hi),0.0);v=v+d*d;}
 return std::max(0.0,std::nextafter(v-EPS*std::max(1.0,v),-INFINITY));
}
extern "C" int query(const uint8_t*records,const int64_t*off,const double*b,const double*q,int64_t code,int64_t k,int64_t nb,int64_t cb,int64_t eb,int64_t*ids,double*dd,uint64_t*keys,int64_t*vis,int64_t*stats,double*front){
 try{
 std::priority_queue<Node,std::vector<Node>,std::greater<Node>> heap;std::vector<Hit> hits;hits.reserve(k);int64_t root=code*LEAVES,nodes=0,cells=0,entries=0,nvis=0;int reason=0;
 if(off[root+LEAVES]>off[root])heap.emplace(lower(q,b,0,0,0,0),0,0,0,0,0);
 while(!heap.empty()){
  if((int64_t)hits.size()>=k && std::get<0>(heap.top())>std::get<0>(hits.back()))break;
  if(nodes>=nb){reason=1;break;}
  Node node=heap.top();heap.pop();++nodes;auto [lb,depth,prefix,x,y,z]=node;int rem=18-3*depth;int64_t lo=root+(prefix<<rem),hi=lo+(1LL<<rem),beg=off[lo],end=off[hi];
  if(depth==6){
   if(cells>=cb){reason=2;heap.push(node);break;}++cells;int64_t take=std::min(eb-entries,end-beg);
   for(int64_t a=beg;a<beg+take;a+=65536){int64_t stop=std::min(a+65536,beg+take);vis[nvis*2]=a;vis[nvis*2+1]=stop;++nvis;
    for(int64_t i=a;i<stop;++i){const uint8_t*r=records+i*24;float ff[4];uint32_t member;std::memcpy(ff,r,16);std::memcpy(&member,r+16,4);double d=0;for(int j=0;j<4;++j){double v=(double)ff[j]-q[j];d=d+v*v;}
     uint64_t aa[3]={r[20],r[21],r[22]};std::sort(aa,aa+3);uint64_t key=((uint64_t)member<<13)|((aa[0]*100+aa[1]*10+aa[2])<<3)|r[23];Hit h(d,key,i);
     auto pos=std::lower_bound(hits.begin(),hits.end(),h);if((int64_t)hits.size()<k){hits.insert(pos,h);}else if(pos!=hits.end()){hits.insert(pos,h);hits.pop_back();}
    }
   }
   entries+=take;if(take<end-beg){reason=3;heap.push(node);break;}
  }else{int extent=64>>(depth+1);for(int child=0;child<8;++child){int xx=x+((child>>2)&1)*extent,yy=y+((child>>1)&1)*extent,zz=z+(child&1)*extent;int64_t pre=prefix*8+child;int rr=18-3*(depth+1);int64_t a=root+(pre<<rr),stop=a+(1LL<<rr);double lb2=lower(q,b,depth+1,xx,yy,zz);if(off[stop]>off[a] && !((int64_t)hits.size()>=k && lb2>std::get<0>(hits.back())))heap.emplace(lb2,depth+1,pre,xx,yy,zz);}}
 }
 for(size_t i=0;i<hits.size();++i){dd[i]=std::get<0>(hits[i]);keys[i]=std::get<1>(hits[i]);ids[i]=std::get<2>(hits[i]);}
 stats[0]=hits.size();stats[1]=reason;stats[2]=nodes;stats[3]=cells;stats[4]=entries;stats[5]=nvis;stats[6]=!heap.empty();*front=heap.empty()?0:std::get<0>(heap.top());return 0;
 }catch(...){return -1;}
}
