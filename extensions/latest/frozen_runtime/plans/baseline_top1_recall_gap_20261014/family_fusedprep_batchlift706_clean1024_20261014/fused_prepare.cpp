#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
using I=std::int64_t;
static thread_local std::string err;
// NumPy float64 pairwise reduction tree for small contiguous last-axis inputs.
static double smallsum(const double* a,int n){
 if(n<8){double r=-0.0;for(int i=0;i<n;++i)r+=a[i];return r;}
 double r0=a[0],r1=a[1],r2=a[2],r3=a[3],r4=a[4],r5=a[5],r6=a[6],r7=a[7];
 int i=8;for(;i<n-(n%8);i+=8){r0+=a[i];r1+=a[i+1];r2+=a[i+2];r3+=a[i+3];r4+=a[i+4];r5+=a[i+5];r6+=a[i+6];r7+=a[i+7];}
 double r=((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7));for(;i<n;++i)r+=a[i];return r;
}
extern "C" const char* fused_error(){return err.c_str();}
extern "C" int fused_prepare(
 int streams,const I* offsets,const I* stream_tri,const I* stream_entries,
 const unsigned char* records,I record_count,const std::int32_t* local_map,I global_count,
 const double* points,const unsigned char* typed_counts,const std::int32_t* families,I ref_count,
 const double* obs,const I* kinds,int n,const I* obs_tri,I triangle_count,int cap,
 I* out_tri,I* out_entry,std::uint32_t* out_member,std::int32_t* out_family,
 double* scales,double* translations,double* full_raw,double* dummy_raw,I* out_counts,
 unsigned char* bounded,unsigned char* full_card,unsigned char* dummy_card,
 unsigned char* full_ok,unsigned char* dummy_ok){
 err.clear();if(n<4||n>64||cap<0||cap>4096||streams<0){err="Unsupported dimensions";return -1;}
 I observed[2]={0,0};for(int r=0;r<n;++r){if(kinds[r]<0||kinds[r]>1){err="Invalid observation type";return -1;}++observed[kinds[r]];}
 std::vector<I> cursor(streams,0);int h=0;bool added=true;
 while(h<cap&&added){added=false;for(int z=0;z<streams;++z){
  I len=offsets[z+1]-offsets[z];if(len<0){err="Invalid stream offsets";return -1;}if(cursor[z]>=len)continue;
  I tri=stream_tri[z],entry=stream_entries[offsets[z]+cursor[z]++];
  if(tri<0||tri>=triangle_count||entry<0||entry>=record_count){err="Invalid triangle/entry";return -1;}
  const unsigned char* rec=records+entry*24;std::uint32_t member;std::memcpy(&member,rec+16,4);
  if(member>=(std::uint64_t)global_count){err="Invalid global member";return -1;}
  I local=local_map[member];if(local<0||local>=ref_count){err="Member outside reference set";return -1;}
  const double* xy=points+local*20;int c0=typed_counts[local*2],c1=typed_counts[local*2+1],m=c0+c1;
  if(m>10){err="Invalid member counts";return -1;}
  double a[6],b[6],am[2],bm[2],aa[6],products[6],squares[6];
  for(int k=0;k<3;++k){I ac=rec[20+k],bc=obs_tri[tri*3+k];if(ac>=m||bc<0||bc>=n){err="Invalid anchor";return -1;}for(int d=0;d<2;++d){a[k*2+d]=xy[ac*2+d];b[k*2+d]=obs[bc*2+d];}}
  for(int d=0;d<2;++d){am[d]=((a[d]+a[2+d])+a[4+d])/3.0;bm[d]=((b[d]+b[2+d])+b[4+d])/3.0;}
  for(int k=0;k<6;++k){aa[k]=a[k]-am[k%2];products[k]=aa[k]*(b[k]-bm[k%2]);squares[k]=aa[k]*aa[k];}
  double den=smallsum(squares,6);if(den<1e-12)den=1e-12;
  double scale=smallsum(products,6)/den;double tt[2]={bm[0]-scale*am[0],bm[1]-scale*am[1]};
  double nearest[64],sorted[64];
  for(int r=0;r<n;++r){double best=std::numeric_limits<double>::infinity();int start=kinds[r]==0?0:c0,stop=kinds[r]==0?c0:m;for(int c=start;c<stop;++c){double px=scale*xy[c*2]+tt[0],py=scale*xy[c*2+1]+tt[1];double dx=obs[r*2]-px,dy=obs[r*2+1]-py;double value=dx*dx+dy*dy;if(std::isnan(value)||value<best)best=value;}nearest[r]=best;sorted[r]=best;}
  // Distances are nonnegative; keep equal values stable and put NaN last like NumPy sort.
  for(int i=1;i<n;++i){double v=sorted[i];int j=i;while(j>0&&!std::isnan(v)&&(std::isnan(sorted[j-1])||v<sorted[j-1])){sorted[j]=sorted[j-1];--j;}sorted[j]=v;}
  double raw=smallsum(nearest,n)/n;double dr=smallsum(sorted,n-1)/(n-1);
  double sx=tt[0]+(scale-1)*160,sy=tt[1]+(scale-1)*160;
  double maxshift=std::isnan(sx)||std::isnan(sy)?std::numeric_limits<double>::quiet_NaN():std::max(std::abs(sx),std::abs(sy));
  bool bound=scale>=.4&&scale<=1.3&&maxshift<=50;I deficit=std::max<I>(observed[0]-c0,0)+std::max<I>(observed[1]-c1,0);
  out_tri[h]=tri;out_entry[h]=entry;out_member[h]=member;out_family[h]=families[local];scales[h]=scale;translations[h*2]=tt[0];translations[h*2+1]=tt[1];full_raw[h]=raw;dummy_raw[h]=dr;out_counts[h*2]=c0;out_counts[h*2+1]=c1;bounded[h]=bound;full_card[h]=deficit==0;dummy_card[h]=deficit<=1;full_ok[h]=bound&&deficit==0&&std::isfinite(raw);dummy_ok[h]=bound&&deficit<=1&&n>=5&&std::isfinite(dr);
  ++h;added=true;if(h>=cap)break;
 }}return h;
}
