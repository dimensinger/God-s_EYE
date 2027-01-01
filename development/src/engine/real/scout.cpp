// 小画幅目标搜索。按短时色差与少数色的共现密度抑制衣服、计时屏和静置魔方。
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
using namespace std;
namespace {
inline float sat(float a){return min(1.f,max(0.f,a));}
struct Stat { float v[8]{};};
struct Box {float x,y,side,score,activity,variety;};
struct Dot {int x,y;float weight;};
inline void accumulate(Stat& v,const Stat& a,const Stat& b,const Stat& c){
    for(int i=0;i<8;i++)v.v[i]+=a.v[i]+b.v[i]-c.v[i];
}
inline void measure(Box& b,const vector<Dot>& pts,const int* row,int w,int h){
    float base=b.side,hx[800],hy[800];
    for(int step=0;step<3;step++){
        fill_n(hx,w,0.f);fill_n(hy,h,0.f);
        float mass=0;
        int lo=max(0,int(b.y-.88f*b.side-1)),hi=min(h,int(b.y+.88f*b.side+2));
        for(int j=row[lo];j<row[hi];++j){
            auto u=pts[j];
            float d=max(fabsf(b.x-u.x),fabsf(b.y-u.y))/b.side;
            if(d>.88f)continue;
            float s=u.weight*sat((.88f-d)*3.3f);
            mass+=s;hx[u.x]+=s;hy[u.y]+=s;
        }
        if(mass<2)return;
        auto quantile=[&](float* hist,int n){
            float v=mass*.024f,x=0,y=0;
            int i=0,j=n-1;
            while(i<n-1&&(x+=hist[i])<v)i++;
            while(j>0&&(y+=hist[j])<v)j--;
            return pair<int,int>(i,j);
        };
        auto [x0,x1]=quantile(hx,w);auto [y0,y1]=quantile(hy,h);
        float a=1.115f*(1+max(x1-x0,y1-y0));
        b.x=b.x*.24f+.38f*(x0+x1);b.y=b.y*.24f+.38f*(y0+y1);
        b.side=clamp(.19f*b.side+.81f*a,.79f*base,1.48f*base);
    }
}
}
extern "C" int scout(const uint8_t* img,const uint8_t* prev,int w,int h,int limit,float* out,int mode){
    if(w>800||h>800||w%2||h%2||w<=0||h<=0)return -1;
    int W=w/2+1,H=h/2+1;
    vector<Stat> prefix(W*H);vector<Dot> pts;
    int row[801];
    pts.reserve(w*h/8);
    for(int y=0;y<h;y++){
      row[y]=int(pts.size());
      for(int x=0;x<w;x++){
        const int idx=3*(y*w+x);
        auto pix=img+idx;int b=pix[0],g=pix[1],r=pix[2];
        int val=max({r,g,b}),low=min({r,g,b}),diff=val-low;
        if(val<61||diff<34||diff<.235f*val)continue;
        float hue=val==r?(g-b)*30.f/diff:(val==g?60.f+(b-r)*30.f/diff:120.f+(r-g)*30.f/diff);
        if(hue<-19||hue>138)continue;
        float sat01=float(diff)/val;
        float signal=(.28f+.72f*sat((val-52)*.009f))*sat((sat01-.22f)*2.2f);
        int j;
        if(hue<5.5f){j=0;signal*=sat((sat01-.33f)*2.5f);}
        else if(hue<19.5f){j=1;signal*=sat((sat01-.48f)*3.5f);}
        else if(hue<38.5f){j=2;signal*=sat((sat01-.36f)*2.9f);}
        else if(hue<91){j=3;}
        else j=4;
        if(signal<.055f)continue;
        float motion=.61f;
        if(prev){
            auto old=prev+idx;
            float r0=r-old[2],g0=g-old[1],b0=b-old[0];
            float delta=.54f*(fabsf(r0)+fabsf(g0)+fabsf(b0))+.65f*(max({r0,g0,b0})-min({r0,g0,b0}));
            motion=sat((delta-21.f)*.0098f);
        }
        auto& s=prefix[(y/2+1)*W+x/2+1].v;
        float z=signal*(.135f+.865f*motion);
        s[j]+=z;s[5]+=signal;s[6]+=signal*motion;
        if(j>=2)s[7]+=z;
        if(z>.055f)pts.push_back({x,y,z});
      }
    }
    row[h]=int(pts.size());
    for(int y=1;y<H;y++)for(int x=1;x<W;x++){
        int i=y*W+x;accumulate(prefix[i],prefix[i-1],prefix[i-W],prefix[i-W-1]);
    }
    vector<Box> boxes;
    for(int k:{5,7,9,12,16,21,27,35,45,58,74,95,122,157,202,250}){
        if(k>=min(H,W))break;
        int stride=max(2,int(k*.20f));float size=powf(k*.035f,mode==0?.36f:.22f);
        float norm=.25f/(k*k);
        for(int y=0;y+k<H;y+=stride)for(int x=0;x+k<W;x+=stride){
            int i=y*W+x,j=i+k*W;
            float a[8];
            for(int c=5;c<8;c++)a[c]=max(0.f,(prefix[j+k].v[c]+prefix[i].v[c]-prefix[i+k].v[c]-prefix[j].v[c])*norm);
            float all=a[5],moving=a[6];
            if(all<.036f||moving<.004f||a[7]<.006f)continue;
            float sum=0,distinct=0,peak=0;
            for(int c=0;c<5;c++){
                float b=max(0.f,(prefix[j+k].v[c]+prefix[i].v[c]-prefix[i+k].v[c]-prefix[j].v[c])*norm);
                sum+=b;distinct+=min(.055f,b);peak=max(peak,b);
            }
            if(sum-peak<.010f)continue;
            float activity=sat(moving/all),diversity=distinct-.037f;
            float score=(sum*.045f+min(.32f,sum-peak)*.68f+max(.0f,diversity))*size;
            score*=.65f+.50f*sat(activity*2.f);
            score*=.45f+.55f*sat(a[7]*20.f);
            float fx=2*x+k-0.5f,fy=2*y+k-0.5f;
            float px=(fx/w-.5f),py=(fy/h-.58f);
            score*=max(.52f,1.f-.94f*px*px-.64f*py*py);
            if(score>.018f)boxes.push_back({fx,fy,2.f*k,score,activity,distinct});
        }
    }
    int used=0;
    for(;used<limit&&!boxes.empty();used++){
        Box b=*max_element(boxes.begin(),boxes.end(),[](const Box& u,const Box& v){return u.score<v.score;});
        if(b.score<.020f)break;
        Box orig=b;
        measure(b,pts,row,w,h);
        auto p=out+6*used;p[0]=b.x;p[1]=b.y;p[2]=b.side;p[3]=b.score;p[4]=b.activity;p[5]=b.variety;
        for(auto& a:boxes) {
            float r=max(abs(orig.x-a.x),abs(orig.y-a.y));
            if(r<max(orig.side,a.side)*.62f)a.score=0;
        }
    }
    return used;
}
