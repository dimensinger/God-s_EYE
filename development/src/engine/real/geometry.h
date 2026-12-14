#pragma once
// 机身坐标与颜色均沿用 URFDLB。相机列向量把三条正轴变换到屏幕右、下、朝向相机的基底。
#include "../backend/physics.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>
#include <numeric>
#include <cstdint>
#include <utility>
namespace real {
using namespace std;
constexpr float PI=3.141592653589793f;
inline float sq(float x){return x*x;}
inline float sat(float x){return clamp(x,0.f,1.f);}
struct V{
    float x=0,y=0,z=0;
    V()=default;
    V(float a,float b,float c):x(a),y(b),z(c){}
    V(const float* v):x(v[0]),y(v[1]),z(v[2]){}
    float dot(V a)const{return x*a.x+y*a.y+z*a.z;}
    V cross(V a)const{return {y*a.z-z*a.y,z*a.x-x*a.z,x*a.y-y*a.x};}
    V operator+(V p)const{return {x+p.x,y+p.y,z+p.z};}
    V operator-(V p)const{return {x-p.x,y-p.y,z-p.z};}
    V operator*(float a)const{return {x*a,y*a,z*a};}
    V operator-()const{return {-x,-y,-z};}
    float norm2()const{return dot(*this);}
    V unit()const{return (*this)*(1/sqrtf(norm2()+1e-15f));}
    void save(float *d)const{d[0]=x;d[1]=y;d[2]=z;}
};
inline V rot(V p,V axis,float c,float s){return p*c+axis.cross(p)*s+axis*((1-c)*axis.dot(p));}
struct R {
    V x={1,0,0},y={0,-1,0},z={0,0,1};
    V act(V p)const{return x*p.x+y*p.y+z*p.z;}
    V back(V p)const{return {x.dot(p),y.dot(p),z.dot(p)};}
    float dot(R q)const{return x.dot(q.x)+y.dot(q.y)+z.dot(q.z);}
    V diff(R target)const{return (x.cross(target.x)+y.cross(target.y)+z.cross(target.z))*.5f;}
    void plus(V a){
        float w=sqrtf(a.norm2());
        if(w<1e-8f)return;
        V n=a*(1.f/w);float c=cosf(w),s=sinf(w);
        x=rot(x,n,c,s);y=rot(y,n,c,s);z=rot(z,n,c,s);
    }
    R operator*(R b)const{return {act(b.x),act(b.y),act(b.z)};}
    void save(float *p)const{x.save(p);y.save(p+3);z.save(p+6);}
    R nearest(const R& target)const{
        // 在绝对值最大的一对轴上对齐法向，再比较剩余的四个旋角。
        V v[3]={x,y,z};
        float best=-10;R found;
        for(int i=0;i<3;i++){
            V a=v[i],b=v[(i+1)%3],c=v[(i+2)%3];
            for(float f:{1.f,-1.f}){
                V d=c*f;
                float m=d.dot(target.z);
                if(m+2.f<=best)continue;
                float q=a.dot(target.x)+b.dot(target.y)*f;
                float t=b.dot(target.x)-a.dot(target.y)*f;
                if(m+abs(q)>best){
                    best=m+abs(q);float k=copysignf(1,q);
                    found={a*k,b*(k*f),d};
                }
                if(m+abs(t)>best){
                    best=m+abs(t);float k=copysignf(1,t);
                    found={b*k,a*(-k*f),d};
                }
            }
        }
        return found;
    }
};
struct Cam {
    R r;
    float x=95.5f,y=95.5f,s=27.f,rho=.05f;
    V screen(V a)const{
        float g=s/(1-rho*a.z);
        return {x+a.x*g,y+a.y*g,a.z};
    }
    void save(float*p)const{r.save(p);p[9]=x;p[10]=y;p[11]=s;p[12]=rho;}
    void restore(const float*p){r={V(p),V(p+3),V(p+6)};x=p[9];y=p[10];s=p[11];rho=p[12];}
};
inline V unflat(float u,float v,V n){
    float z=-n.x*u-n.y*v;
    return {u+n.x*z/(1+n.z),v+n.y*z/(1+n.z),z};
}
struct Observation {
    float prob,x,y,c[6],bx,by,log_s,rho,inc,center,weight,scale,sharp;
    V n,tan;
    R r;
    Observation(const float*p):prob(p[0]),x(p[1]),y(p[2]),bx(x+p[9]*60),by(y+p[10]*60),
        log_s(p[11]),rho(p[12]/12+.0625f),inc(p[20]),center(p[21]){
        copy_n(p+3,6,c);
        scale=27.f*expf(clamp(log_s,-.8f,.7f));
        n=V(p+13);n.z=max(.05f,n.z);n=n.unit();
        sharp=min(1.f,sqrtf(sq(p[16])+sq(p[17])));
        weight=sat((prob-.055f)*1.52f)*(.65f+.35f*sharp);
        float a=atan2f(p[17],p[16])*.25f;
        V u=unflat(cosf(a),sinf(a),n);
        r={u,u.cross(n),n};
        tan=unflat(p[18],p[19],n);
    }
};
using Frame=vector<Observation>;
inline Cam seed(const Frame& f){
    Cam c;float wx=0,wy=0,ls=0,depth=0,den=0;
    for(auto& a:f){
        float w=a.weight;
        den+=w;wx+=a.bx*w;wy+=a.by*w;ls+=a.log_s*w;depth+=a.rho*w;
    }
    if(den>1e-6){
        c.x=wx/den;c.y=wy/den;c.s=clamp(27*expf(ls/den),12.f,49.f);c.rho=clamp(depth/den,.004f,.16f);
    }
    return c;
}
struct Match {
    int slot=-1;
    float dist2=1e8f,loss=1e8f;
};
struct Slot {
    V p,n,t,z;
    float incidence;
};
struct Shape {
    Slot pt[54];
    int vis[54],num=0;
    void make(const Cam& c,int face=-1,float angle=0){
        num=0;
        float co=cosf(angle),sn=sinf(angle);V a=face>=0?V(normal[9*face]):V();
        for(int i=0;i<54;i++){
            V n(normal[i]),p=V(points[i])-n*.005f;
            if(face>=0 && p.dot(a)>.5f){p=rot(p,a,co,sn);n=rot(n,a,co,sn);}
            n=c.r.act(n);p=c.r.act(p);
            float w=n.z-1.495f*c.rho;
            pt[i]={p,n,p-n*1.495f,c.screen(p),w};
            if(w>.045f)vis[num++]=i;
        }
    }
    Match closest(const Observation& o,float inv,float geom=1.f)const{
        Match found;
        for(int j=0;j<num;++j){
            int i=vis[j];auto& a=pt[i];
            float d=sq(a.z.x-o.x)+sq(a.z.y-o.y);
            float l=d*inv;
            if(l>=min(found.loss,17.f))continue;
            l+=geom*(7.f*(1.f-o.n.dot(a.n))+2.25f*(o.tan-a.t).norm2()+1.1f*(i%9==4?1-o.center:o.center));
            if(l<found.loss)found={i,d,l};
        }
        return found;
    }
};
template<int N> struct Normal {
    float A[N][N+1]{};
    void obs(const float *j,float y,float w){
        for(int i=0;i<N;i++){
            float b=w*j[i];
            for(int k=i;k<N;k++)A[i][k]+=b*j[k];
            A[i][N]+=b*y;
        }
    }
    void prior(int i,float y,float w){A[i][i]+=w;A[i][N]+=w*y;}
    array<float,N> solve(){
        array<float,N> x;
        for(int i=0;i<N;i++){
            float d=1.f/max(1e-6f,A[i][i]);
            for(int k=i+1;k<N;k++){
                float w=d*A[i][k];
                for(int j=k;j<=N;j++)A[k][j]-=w*A[i][j];
            }
        }
        for(int i=N-1;i>=0;i--){
            float u=A[i][N];for(int j=i+1;j<N;j++)u-=x[j]*A[i][j];
            x[i]=u/max(1e-6f,A[i][i]);
        }
        return x;
    }
};
struct Fit {
    Cam camera;
    float fit=-1e6;
};
inline void align(R& pose,const Frame& frame,int steps){
    for(int j=0;j<steps;++j){
        V delta;
        float w=0;
        for(auto &o:frame){
            R q=o.r.nearest(pose);
            float d=max(0.f,3-pose.dot(q));
            float a=o.weight*o.sharp/sq(1+d*(j==0?3:9));
            w+=a;delta=delta+pose.diff(q)*a;
        }
        if(w>1e-5)pose.plus(delta*(1.f/w));
    }
}
struct FitContext {
    const Frame& frame;Cam prior;
    FitContext(const Frame& a):frame(a),prior(seed(frame)){}
    float fit(Cam& cam,int steps=6)const{
        // 位姿增量为屏幕三维旋转、平移/格宽、log 尺度、逆深度。
        Shape sh;float total=0;
        for(int it=0;it<steps;it++){
            sh.make(cam);
            float sigma=(it==0?.36f:it==1?.245f:it==2?.185f:.124f);
            float inv=1.f/sq(sigma*cam.s);
            float info=0;
            total=0;
            Normal<7> e;
            for(auto &o:frame){
                auto match=sh.closest(o,inv,it<2?1.25f:.85f);
                if(match.slot<0||match.loss>14)continue;
                auto &a=sh.pt[match.slot];
                float w=o.weight*sat(.4f+1.5f*a.incidence)/sq(1.f+.30f*match.loss);
                total+=o.weight*max(0.f,1.f-match.loss*.155f);
                info+=w;
                if(it+1==steps)continue;
                float d=1.f/(1.f-cam.rho*a.p.z);
                float x=a.p.x,y=a.p.y,z=a.p.z,k=cam.rho*d;
                float jx[]={d*x*k*y,d*(z-x*x*k),-d*y,1,0,x*d,d*d*x*z};
                float jy[]={d*(-z+y*y*k),-d*y*k*x,d*x,0,1,y*d,d*d*y*z};
                e.obs(jx,(o.x-a.z.x)/cam.s,w);
                e.obs(jy,(o.y-a.z.y)/cam.s,w);
                // 对正平面的平行投影，法向估计缓解平移与俯仰的退化。
                float normal=.12f*w;
                auto rot=a.n.cross(o.n);
                e.prior(0,rot.x,normal);e.prior(1,rot.y,normal);e.prior(2,rot.z,normal*.45f);
            }
            if(it+1==steps)break;
            float weight=.15f+.015f*min(info,12.f);
            for(int i=0;i<3;i++)e.prior(i,0,.17f);
            e.prior(3,(prior.x-cam.x)/cam.s,weight);
            e.prior(4,(prior.y-cam.y)/cam.s,weight);
            e.prior(5,logf(prior.s/cam.s),weight*3.f);
            e.prior(6,prior.rho-cam.rho,7.5f);
            auto z=e.solve();
            V a{z[0],z[1],z[2]};
            if(a.norm2()>.12f)a=a.unit()*.34f;
            cam.r.plus(a);
            cam.x+=cam.s*z[3];cam.y+=cam.s*z[4];
            cam.s=clamp(cam.s*expf(z[5]),12.f,50.f);
            cam.rho=clamp(cam.rho+z[6],.001f,.168f);
        }
        return total;
    }
    vector<Fit> proposals()const{
        if(frame.empty())return {{Cam(),0}};
        vector<int> ids(frame.size());iota(ids.begin(),ids.end(),0);
        sort(ids.begin(),ids.end(),[&](int i,int j){
            return frame[i].weight*frame[i].sharp>frame[j].weight*frame[j].sharp;});
        vector<Fit> peaks;
        for(int i:ids){
            auto& o=frame[i];
            if(o.weight<.095f&&!peaks.empty())continue;
            Cam c=prior;c.r=o.r;
            bool close=false;
            for(auto& b:peaks)if(c.r.dot(b.camera.r.nearest(c.r))>2.89f){close=true;break;}
            if(close)continue;
            align(c.r,frame,4);
            for(auto& b:peaks)if(c.r.dot(b.camera.r.nearest(c.r))>2.971f){close=true;break;}
            if(close)continue;
            float score=fit(c,6);
            peaks.push_back({c,score});
            if(peaks.size()>=5)break;
        }
        sort(peaks.begin(),peaks.end(),[](auto&a,auto&b){return a.fit>b.fit;});
        if(peaks.size()>3)peaks.resize(3);
        return peaks;
    }
};
}
