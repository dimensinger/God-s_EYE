#pragma once
// 只接受神经网络张量与本批次输入，不接触任何打乱、动作或成绩记录。
#include "beam.h"
#include <cstdlib>
using namespace std;
using namespace real;
namespace {
constexpr int W=48, S=W*W, D=22, H=192, limit=7200;
using RGB=array<float,3>;
using Camera=array<float,14>;
int rounded(float x){return int(nearbyintf(x));}
float sigmoid(float v){return 1.f/(1.f+expf(-clamp(v,-20.f,20.f)));}
float delta(const RGB& x,const RGB& y){
    return sq(x[0]-y[0])+sq(x[1]-y[1])+sq(x[2]-y[2]);
}
template<int K> void normalize(const float *p,float *out){
    float top=p[0],z=0;
    for(int i=1;i<K;i++)top=max(top,p[i*S]);
    for(int i=0;i<K;i++){out[i]=expf(p[i*S]-top);z+=out[i];}
    for(int i=0;i<K;i++)out[i]/=z;
}
void median_rgb(const uint8_t* rgba,float x,float y,uint8_t* out){
    constexpr int dx[]={0,2,0,-2,0,1,-1,1,-1},dy[]={0,0,2,0,-2,1,-1,-1,1};
    uint8_t patch[3][9];
    for(int j=0;j<9;j++){
        int u=clamp(rounded(x+dx[j]),0,H-1),v=clamp(rounded(y+dy[j]),0,H-1);
        for(int c=0;c<3;c++)patch[c][j]=rgba[4*(v*H+u)+c];
    }
    for(int c=0;c<3;c++){
        nth_element(patch[c],patch[c]+4,patch[c]+9);out[c]=patch[c][4];
    }
}
}
extern "C" int unpack_grid(const float *p,const uint8_t *rgba,float *matrix,uint8_t *tiles,uint8_t *surface){
    // 对齐 infer_grid.py，保留低置信度格心、颜色、几何和 7 类稠密表面。
    memset(matrix,0,W*D*sizeof(float));memset(tiles,0,W*3);
    for(int i=0;i<29*S;i++)if(!isfinite(p[i]))return -1;
    int ids[S],n=0;
    for(int i=0;i<S;i++){
        float h=p[i];
        if(h>logf(.135f/.865f)){
            int x=i%W,y=i/W;bool peak=true;
            for(int a=max(0,y-1);a<=min(W-1,y+1);a++)
                for(int b=max(0,x-1);b<=min(W-1,x+1);b++)
                    if(p[a*W+b]>h)peak=false;
            if(peak)ids[n++]=i;
        }
        float q[7];normalize<7>(p+i+22*S,q);
        for(int j=0;j<7;j++)surface[i+j*S]=uint8_t(rounded(255.f*q[j]));
    }
    if(n>W){
        partial_sort(ids,ids+W,ids+n,[&](int a,int b){return p[a]>p[b];});
        n=W;
    }
    for(int j=0;j<n;j++){
        int i=ids[j];float* m=matrix+j*D;
        m[0]=sigmoid(p[i]);m[1]=(i%W+.5f+p[i+S])*4-.5f;m[2]=(i/W+.5f+p[i+2*S])*4-.5f;
        if(m[1]<-24||m[1]>216||m[2]<-24||m[2]>216)return -1;
        normalize<6>(p+3*S+i,m+3);
        for(int k=9;k<21;k++)m[k]=p[k*S+i];
        m[21]=sigmoid(p[21*S+i]);
        median_rgb(rgba,m[1],m[2],tiles+3*j);
    }
    return n;
}

namespace {
constexpr RGB colors[6]={{1,.992,.975},{1,.053,.14},{.105,1,.33},{.976,1,.06},{1,.428,.046},{.08,.4,1}};
constexpr RGB scale0[6]={{.19,.16,.19},{.14,.116,.22},{.23,.14,.23},{.17,.14,.21},{.12,.128,.18},{.24,.21,.12}};
float quantile(vector<float> v,float q=.5f){
    if(v.empty())return 0;
    float k=q*(v.size()-1);
    auto it=v.begin()+int(k);
    nth_element(v.begin(),it,v.end());
    float x=*it;
    if(k>int(k))x+=(*min_element(it+1,v.end())-x)*(k-int(k));
    return x;
}
RGB median(const vector<RGB>& pts,const RGB* ref=nullptr,float dist=100.f,bool spread=false){
    vector<float> v[3];RGB p;
    for(auto& x:pts)if(!ref||delta(*ref,x)<=dist)
        for(int c=0;c<3;c++)v[c].push_back(spread?abs(x[c]-(*ref)[c]):x[c]);
    for(int c=0;c<3;c++)p[c]=quantile(std::move(v[c]));
    return p;
}
RGB unit(const uint8_t* p){
    RGB y{float(p[0]),float(p[1]),float(p[2])};
    float s=max({45.f,y[0],y[1],y[2]});for(float& v:y)v/=s;return y;
}
// 单段无监督标定，以当前网络的高置信结果作锚。各录像之间不共享颜色统计。
void recolor(float *matrix,const uint8_t *patches,int n,float alpha){
    if(alpha<=0)return;
    vector<RGB> group[6];RGB mu[6],sigma[6];
    for(int i=0;i<n*W;i++){
        float *m=matrix+i*D;
        if(m[0]<=.5f)continue;
        int j=max_element(m+3,m+9)-(m+3);
        auto p=patches+i*3;
        if(m[3+j]>.69f&&max({p[0],p[1],p[2]})>58)group[j].push_back(unit(p));
    }
    for(int j=0;j<6;j++){
        mu[j]=colors[j];sigma[j]=scale0[j];auto& pts=group[j];
        if(pts.size()<12)continue;
        RGB b=median(pts);if(delta(b,mu[j])>.98f*.98f)continue;
        for(int h=0;h<2;h++){
            vector<float> d;d.reserve(pts.size());
            for(auto& p:pts)d.push_back(delta(b,p));
            b=median(pts,&b,max(.01f,quantile(std::move(d),.70f)));
        }
        mu[j]=b;sigma[j]=median(pts,&b,100,true);
        for(float& x:sigma[j])x=clamp(x*1.48f,.08f,.16f);
    }
    for(auto pair:{array<int,2>{1,4},{0,3},{2,3},{4,3}})
        if(delta(mu[pair[0]],mu[pair[1]])<sq(.123f))
            for(int j:pair)for(int c=0;c<3;c++)mu[j][c]=.62f*mu[j][c]+.38f*colors[j][c];
    for(int i=0;i<n*W;i++){
        float *m=matrix+i*D;if(m[0]<=.13f)continue;
        auto x=unit(patches+i*3);float a[6],total=0,high=0;
        for(int j=0;j<6;j++){
            float d=0;for(int k=0;k<3;k++)d+=sq((x[k]-mu[j][k])/(.6f*sigma[j][k]+.062f));
            a[j]=expf(-.5f*d);total+=a[j];high=max(high,a[j]);
        }
        float weight=alpha*high/(high+.055f);
        for(int j=0;j<6;j++)m[3+j]=m[3+j]*(1-weight)+weight*a[j]/max(total,1e-7f);
    }
}
}
