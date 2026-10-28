#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>
using I=std::int64_t;
static thread_local std::string error;
struct Search {
 std::vector<double> priority;
 std::vector<I> family,member,triangle,entry;
 std::vector<int> heap,phase,mi,fi,need,per_family;
 std::vector<unsigned char> seen;
 std::vector<I> confirmed;
 int pending=-1, evaluations=0, families_seen=0, limit=0,target=0,new_before=0;
 int reason=0, certified=0;
 bool active=false;
 Search(int n,const double* lb,const I* f,const I* m,const I* t,const I* e):priority(lb,lb+n),family(f,f+n),member(m,m+n),triangle(t,t+n),entry(e,e+n),phase(n,0),mi(n),fi(n) {
  std::vector<I> ms=member,fs=family;
  std::sort(ms.begin(),ms.end());ms.erase(std::unique(ms.begin(),ms.end()),ms.end());
  std::sort(fs.begin(),fs.end());fs.erase(std::unique(fs.begin(),fs.end()),fs.end());
  seen.assign(ms.size(),0);need.assign(fs.size(),0);per_family.assign(fs.size(),0);
  std::vector<std::pair<I,I>> fm;fm.reserve(n);heap.reserve(n);
  for(int j=0;j<n;++j){
   if(!std::isfinite(priority[j]))throw std::invalid_argument("Nonfinite lower bound");
   mi[j]=std::lower_bound(ms.begin(),ms.end(),member[j])-ms.begin();
   fi[j]=std::lower_bound(fs.begin(),fs.end(),family[j])-fs.begin();
   fm.emplace_back(family[j],member[j]);heap.push_back(j);
  }
  std::sort(fm.begin(),fm.end());fm.erase(std::unique(fm.begin(),fm.end()),fm.end());
  for(auto p:fm){int k=std::lower_bound(fs.begin(),fs.end(),p.first)-fs.begin();need[k]=std::min(2,need[k]+1);}
  auto cmp=[this](int a,int b){return less(b,a);};std::make_heap(heap.begin(),heap.end(),cmp);
 }
 bool less(int a,int b)const {
  if(priority[a]!=priority[b])return priority[a]<priority[b];
  if(family[a]!=family[b])return family[a]<family[b];
  if(member[a]!=member[b])return member[a]<member[b];
  if(triangle[a]!=triangle[b])return triangle[a]<triangle[b];
  if(entry[a]!=entry[b])return entry[a]<entry[b];
  if(phase[a]!=phase[b])return phase[a]<phase[b];
  return a<b;
 }
 int pop(){auto cmp=[this](int a,int b){return less(b,a);};std::pop_heap(heap.begin(),heap.end(),cmp);int j=heap.back();heap.pop_back();return j;}
 void push(int j){heap.push_back(j);auto cmp=[this](int a,int b){return less(b,a);};std::push_heap(heap.begin(),heap.end(),cmp);}
 void begin(int l,int t){if(active||pending!=-1)throw std::logic_error("Search is already advancing");if(l<0||l>64||t<1||t>16)throw std::invalid_argument("Invalid budget or target");limit=l;target=t;new_before=evaluations;reason=0;certified=0;active=true;}
 int finish(){if(heap.empty()){certified=1;reason=3;}active=false;return -1;}
 int next(){
  if(!active||pending!=-1)throw std::logic_error("Invalid search continuation");
  while(!heap.empty()){
   int j=pop();if(seen[mi[j]])continue;
   if(phase[j]==0){
    if(evaluations>=limit){push(j);reason=1;return finish();}
    pending=j;return j;
   }
   seen[mi[j]]=1;confirmed.push_back(j);
   int f=fi[j];if(per_family[f]++==0)++families_seen;
   bool done=families_seen>=target;
   if(!done && (int)need.size()<target){done=true;for(std::size_t k=0;k<need.size();++k)if(per_family[k]<need[k]){done=false;break;}}
   if(done){certified=1;reason=2;return finish();}
  }
  return finish();
 }
 void submit(int j,double score){if(j!=pending||j<0||phase[j]!=0)throw std::logic_error("Unexpected exact result");if(!std::isfinite(score)||priority[j]>score)throw std::invalid_argument("Invalid exact score");priority[j]=score;phase[j]=1;++evaluations;pending=-1;push(j);}
};
extern "C" {
const char* ph_error(){return error.c_str();}
void* ph_create(int n,const double*lb,const I*f,const I*m,const I*t,const I*e){try{error.clear();if(n<0||n>4096)throw std::invalid_argument("Invalid pool size");return new Search(n,lb,f,m,t,e);}catch(const std::exception&x){error=x.what();return nullptr;}}
void ph_destroy(void*p){delete static_cast<Search*>(p);}
int ph_begin(void*p,int l,int t){try{static_cast<Search*>(p)->begin(l,t);return 0;}catch(const std::exception&x){error=x.what();return -1;}}
int ph_next(void*p){try{return static_cast<Search*>(p)->next();}catch(const std::exception&x){error=x.what();return -2;}}
int ph_submit(void*p,int j,double s){try{static_cast<Search*>(p)->submit(j,s);return 0;}catch(const std::exception&x){error=x.what();return -1;}}
int ph_status(void*p,I*out){auto&s=*static_cast<Search*>(p);out[0]=s.reason;out[1]=s.certified;out[2]=s.evaluations;out[3]=s.evaluations-s.new_before;out[4]=s.confirmed.size();out[5]=s.heap.size();return 0;}
int ph_confirmed(void*p,I*out){auto&s=*static_cast<Search*>(p);std::copy(s.confirmed.begin(),s.confirmed.end(),out);return s.confirmed.size();}
int ph_admit(int streams,const I*offsets,const I*triangles,const I*entries,int cap,I*out_tri,I*out_entry){
 try{if(streams<0||cap<0||cap>4096)throw std::invalid_argument("Invalid admission bounds");std::vector<I>cursor(streams,0);int count=0;bool added=true;while(count<cap&&added){added=false;for(int z=0;z<streams;++z){I len=offsets[z+1]-offsets[z];if(len<0)throw std::invalid_argument("Invalid stream offsets");if(cursor[z]>=len)continue;out_tri[count]=triangles[z];out_entry[count]=entries[offsets[z]+cursor[z]++];++count;added=true;if(count>=cap)break;}}return count;}catch(const std::exception&x){error=x.what();return -1;}
}
}
