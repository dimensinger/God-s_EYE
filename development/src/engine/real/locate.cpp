// 多尺度色彩共现和相邻帧运动，只从 BGR 像素产生候选框。
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;
namespace {
constexpr int K=6;
struct V {float x[K]{};};
struct Box {float x,y,w,s;};
struct Pixel {int x,y;float w;};
float sat(float v){return clamp(v,0.f,1.f);}
void refine(Box& box,const vector<Pixel>& pts,const int* row,int w,int h){
    float x=box.x,y=box.y,a=box.w;
    // 截断直方图，削弱边缘的杂色和反光。
    float hx[720],hy[720];
    for(int i=0;i<3;i++){
        fill_n(hx,w,0);fill_n(hy,h,0);
        float m=0;
        // 像素按行插入。只看包围正方形相交的行，边界留一个像素给浮点舍入。
        int lo=max(0,int(y-.78f*a-1)),hi=min(h,int(y+.78f*a+2));
        for(int j=row[lo];j<row[hi];++j){
            auto p=pts[j];
            float r=max(abs(x-p.x),abs(y-p.y))/a;
            if(r>.78f)continue;
            float d=p.w*sat((.78f-r)*5.f);
            hx[p.x]+=d;hy[p.y]+=d;m+=d;
        }
        if(m<4)return;
        auto bounds=[&](float *z,int n){
            int j=0,k=n-1; float p=0,q=0;
            while(j<n-1 && (p+=z[j])<m*.017f)++j;
            while(k>0 && (q+=z[k])<m*.017f)--k;
            return pair<int,int>{j,k};
        };
        auto [l,r]=bounds(hx,w);auto [u,b]=bounds(hy,h);
        float d=(max(r-l,b-u)+1)*1.132f;
        x=x*.20f+.40f*(l+r);y=y*.20f+.40f*(u+b);
        a=clamp(.22f*a+.78f*d,.64f*box.w,1.38f*box.w);
    }
    box.x=x;box.y=y;box.w=a;
}
}
extern "C" int locate(const uint8_t *img,const uint8_t *prev,int w,int h,int limit,float *out){
    if(w>720||h>720||w%4||h%4)return -1;
    const int W=w/4+1,H=h/4+1;
    vector<V> p(H*W);vector<Pixel> pts;pts.reserve(w*h/4);
    int row[721];
    for(int y=0;y<h;y++){
      row[y]=int(pts.size());
      for(int x=0;x<w;x++){
        int idx=3*(y*w+x);
        auto q=img+idx;
        int b=q[0],g=q[1],r=q[2];
        int high=max({r,g,b}),low=min({r,g,b}),d=high-low;
        if(d<30||d*3<high||high<55)continue;
        float hue=high==r?(g-b)*30.f/d:high==g?60+(b-r)*30.f/d:120+(r-g)*30.f/d;
        float rel=float(d)/high;
        int c;float weight=sat((rel-.28f)*2.6f)*(.25f+.75f*sat((high-60)*.009f));
        if(hue<-21)continue;
        if(hue<6){c=0;weight*=sat((rel-.40f)*3.3f);}
        else if(hue<20){c=1;weight*=sat((rel-.625f)*4.5f);}
        else if(hue<37){c=2;weight*=sat((rel-.43f)*3.2f);}
        else if(hue<86){c=3;}
        else if(hue<132){c=4;}
        else continue;
        if(weight<.055f)continue;
        float mv=0;
        if(prev){
            auto z=prev+idx;
            mv=sat((abs(r-z[2])+abs(g-z[1])+abs(b-z[0])-25)/102.f);
        }
        auto &v=p[(y/4+1)*W+(x/4+1)];
        v.x[c]+=weight;v.x[5]+=weight*mv;
        pts.push_back({x,y,weight});
      }
    }
    row[h]=int(pts.size());
    auto integral=[&](int i){for(int k=0;k<K;k++)p[i].x[k]+=p[i-1].x[k]+p[i-W].x[k]-p[i-W-1].x[k];};
    for(int y=1;y<H;y++)for(int x=1;x<W;x++)integral(y*W+x);
    vector<Box> options;
    for(int k:{4,5,7,10,14,19,26,35,47,63,82,104}){
        if(k>min(H-1,W-1))break;
        int stride=max(1,k/6); float s0=1.f/(16*k*k);float sf=powf(k*.07f,.42f);
        for(int y=0;y+k<H;y+=stride)for(int x=0;x+k<W;x+=stride){
            int i=y*W+x;
            float v[6],sum=0,mx=0;
            for(int j=0;j<5;j++){
                v[j]=max(0.f,(p[i+k*W+k].x[j]+p[i].x[j]-p[i+k*W].x[j]-p[i+k].x[j])*s0);
                sum+=v[j];mx=max(mx,v[j]);
            }
            if(sum<.048f||sum-mx<.015f)continue;
            v[5]=max(0.f,(p[i+k*W+k].x[5]+p[i].x[5]-p[i+k*W].x[5]-p[i+k].x[5])*s0);
            float n=0;for(int j=0;j<5;j++)n+=min(.063f,v[j]);
            float merit=(.19f*sum+.34f*(sum-mx)+n)*sat((n-.06f)*10.f);
            float fx=(x+.5f*k)*4.f,fy=(y+.5f*k)*4.f;
            float xx=fx/w-.5f,yy=fy/h-.56f;
            merit*=sf*(1-.74f*xx*xx-.68f*yy*yy);
            merit*=.75f+.65f*min(1.f,v[5]/(.1f+sum));
            if(merit>.022f)options.push_back({fx,fy,float(k*4),merit});
        }
    }
    int used=0;
    for(;used<limit && options.size();used++){
        Box next=*max_element(options.begin(),options.end(),[](auto a,auto b){return a.s<b.s;});
        if(next.s<.021f)break;
        refine(next,pts,row,w,h);
        auto q=out+used*4;
        q[0]=next.x;q[1]=next.y;q[2]=next.w;q[3]=next.s;
        for(auto &a:options){
            float dist=max(abs(a.x-next.x),abs(a.y-next.y));
            if(dist<max(a.w,next.w)*.62f && min(a.w,next.w)>.32f*max(a.w,next.w))a.s=0;
        }
    }
    return used;
}
extern "C" void box_dynamics(const uint8_t* x,const uint8_t* before,int w,int h,int n,const float* q,float* out){
    for(int k=0;k<n;++k){
        float cx=q[k*4],cy=q[k*4+1],size=q[k*4+2],motion=0,texture=0;
        int count=0;
        for(int y=max(1,int(cy-.58*size));y<min(h,int(cy+.58*size));y+=2){
            for(int i=max(1,int(cx-.58*size));i<min(w,int(cx+.58*size));i+=2){
                int p=3*(w*y+i);int delta=0,grad=0;
                for(int j=p;j<p+3;j++){
                    delta+=abs(x[j]-before[j]);
                    grad+=abs(x[j]-x[j-3])+abs(x[j]-x[j-3*w]);
                }
                motion+=sat((delta-26)*.011f);texture+=sat((grad-35)*.007f);count++;
            }
        }
        out[2*k]=motion/max(1,count);out[2*k+1]=texture/max(1,count);
    }
}
