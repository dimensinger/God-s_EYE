#pragma once
#include "geometry.h"
namespace real {
using namespace std;
// 拟合是局部相机，暂时不使用任何初态、色序和手法信息。
using Clip=vector<Frame>;
inline Clip read_data(const float* m,int T,int W){
    Clip rows(T);
    for(int i=0;i<T;i++){
        rows[i].reserve(22);
        for(int j=0;j<W;j++,m+=22)if(m[0]>.13f)rows[i].emplace_back(m);
    }
    return rows;
}
inline float separation(const Cam& a,const Cam& b){
    float t=max(0.f,3-a.r.dot(b.r.nearest(a.r)));
    return t+.6f*sq(logf(a.s/b.s))+.026f*(sq((a.x-b.x)/a.s)+sq((a.y-b.y)/a.s));
}
inline Cam propagate(Cam c,const Cam& c0,const Cam& target){
    c.x+=clamp(target.x-c0.x,-14.f,14.f)*.8f;
    c.y+=clamp(target.y-c0.y,-14.f,14.f)*.8f;
    c.s+=clamp(target.s-c0.s,-3.f,3.f)*.67f;
    return c;
}
inline vector<Fit> path(const Clip& rows,float fps,int passes=1){
    int T=rows.size();
    vector<vector<Fit>> all(T);vector<Cam> priors(T);
    for(int t=0;t<T;t++){
        FitContext ctx(rows[t]);priors[t]=ctx.prior;
        all[t]=ctx.proposals();
    }
    for(int sign:{1,-1})if(passes){
        int last=sign==1?0:T-1;
        Cam base=all[last][0].camera;
        for(int t=last+sign;t>=0&&t<T;t+=sign){
            FitContext ctx(rows[t]);
            Cam c=propagate(base,priors[last],priors[t]);
            Fit best=all[t][0];
            auto merit=[&](const Fit& f){return f.fit-3.f*(1.f-expf(-7.f*separation(c,f.camera)));};
            for(auto& f:all[t])if(merit(f)>merit(best))best=f;
            if(separation(best.camera,c)>.006f||best.fit<6.f){
                Cam tmp=c;float sc=rows[t].empty()?0:ctx.fit(tmp,5);
                Fit other{tmp,sc};
                if(merit(other)>merit(best))best=other;
                all[t].push_back(other);
            }
            base=best.camera;
            if(best.fit<.65)base=c;
            last=t;
        }
    }
    vector<array<int,6>> back(T);
    float prev[6]{},cost[6]{};
    for(int t=0;t<T;t++){
        float lowest=1e9;
        for(int j=0;j<int(all[t].size());j++){
            auto& p=all[t][j];
            float m=1e9;
            if(t)for(int k=0;k<int(all[t-1].size());k++){
                auto& q=all[t-1][k];
                float u=separation(p.camera,q.camera);
                float v=prev[k]+3.0f*(1.f-expf(-min(13.f,fps*.23f)*u))+.48f*min(1.f,5.f*u);
                if(v<m){m=v;back[t][j]=k;}
            }
            cost[j]=(t?m:0.f)-p.fit;
            lowest=min(lowest,cost[j]);
        }
        for(int j=0;j<int(all[t].size());j++)prev[j]=cost[j]-lowest;
    }
    int k=min_element(prev,prev+all[T-1].size())-prev;
    vector<Fit> path(T);
    for(int t=T-1;t>=0;t--){
        path[t]=all[t][k];
        if(t)k=back[t][k];
    }
    // 先让相邻相机尽量同向。低质量区间按两侧姿态作球面近似。
    int anchor=-1;
    for(int t=0;t<T;t++)if(path[t].fit>=1.65f||t==T-1){
        Cam& c=path[t].camera;
        if(anchor>=0){
            Cam z=path[anchor].camera;
            c.r=c.r.nearest(z.r);
            for(int i=anchor+1;i<t;i++){
                float w=float(i-anchor)/(t-anchor);
                Cam q=z;q.r.plus(q.r.diff(c.r)*w);
                q.x+=w*(c.x-z.x);q.y+=w*(c.y-z.y);q.s+=w*(c.s-z.s);q.rho+=w*(c.rho-z.rho);
                path[i].camera=q;
            }
        }else for(int i=0;i<t;i++)path[i].camera=c;
        anchor=t;
    }
    return path;
}
inline vector<Fit> smooth(const vector<Fit>& poses,float hz,float smooth_ms){
    int T=poses.size();vector<Fit> out=poses;
    if(smooth_ms<=0)return out;
    float s=max(.7f,hz*smooth_ms/1000);
    int width=min(15,int(2.6f*s+.5f));
    for(int t=0;t<T;t++){
        auto& c=out[t].camera;
        float w=0,x=0,y=0,z=0,rho=0;V dr;
        for(int u=max(0,t-width);u<=min(T-1,t+width);u++){
            auto& q=poses[u].camera;
            float a=(.07f+sat(poses[u].fit*.14f))*expf(-.5f*sq((u-t)/s));
            if(t!=u)a/=1.f+separation(c,q)*sat(poses[t].fit*.23f)*12.f;
            w+=a;x+=q.x*a;y+=q.y*a;z+=q.s*a;rho+=q.rho*a;
            dr=dr+c.r.diff(q.r)*a;
        }
        float f=.70f-.45f*sat(poses[t].fit/6.f);
        c.x+=(x/w-c.x)*f;c.y+=(y/w-c.y)*f;
        c.s+=(z/w-c.s)*.68f;c.rho+=(rho/w-c.rho)*.94f;
        c.r.plus(dr*((f+.25f)/w));
    }
    return out;
}
struct Surface {
    const uint8_t* p;
    void read(float x,float y,float* value)const{
        x=(x-1.5f)*.25f;y=(y-1.5f)*.25f;
        if(!p||x<0||y<0||x>=47||y>=47){fill_n(value,6,0.f);return;}
        int ix=int(x),iy=int(y);float a=x-ix,b=y-iy;
        auto pix=p+48*iy+ix;
        for(int k=0;k<6;k++,pix+=48*48){
            value[k]=((1-b)*((1-a)*pix[0]+a*pix[1])+b*((1-a)*pix[48]+a*pix[49]))/255.f;
        }
    }
};
struct Evidence {
    float v[54][6]{};
    float confidence()const{
        float total=0;for(int i=0;i<54;i++)total+=*max_element(v[i],v[i]+6);
        return total;
    }
};
static_assert(sizeof(Evidence)==54*6*sizeof(float));
struct FitScore {
    float good=0,coverage=0,center=0;
    int inliers=0;
};
inline FitScore evaluate(const Shape& sh,const Frame& frame,const Cam& cam,Surface map,Evidence& dst,float dense=0.42f){
    float strength[54]={};const Observation* picked[54]={};
    float inv=1.f/sq(.157f*cam.s);
    FitScore score;
    for(auto& o:frame){
        Match a=sh.closest(o,inv,.68f);
        int j=a.slot;
        if(j<0||a.loss>=12)continue;
        auto& s=sh.pt[j];
        float w=sat((o.prob-.09f)*1.55f)*sat(.47f+1.56f*s.incidence)/(1.f+.36f*a.loss);
        if(w>strength[j]){strength[j]=w;picked[j]=&o;}
    }
    for(int h=0;h<sh.num;h++){
        int j=sh.vis[h];auto& a=sh.pt[j];
        auto o=picked[j];
        float w=strength[j],*out=dst.v[j];
        score.good+=w;score.inliers+=w>.36f;
        bool center=j%9==4;
        if(o){
            float f=center?.30f+.86f*o->center:1-.47f*o->center;
            for(int k=0;k<6;k++)out[k]=f*w*o->c[k];
            if(center)score.center+=f*w;
        }
        if(dense>0 && a.incidence>.12f){
            float pix[6];map.read(a.z.x,a.z.y,pix);
            float d=dense*sat(2.35f*(a.incidence-.10f))*(1.f-.35f*w);
            float top=*max_element(pix,pix+6);
            d*=sat(1.6f*top-.38f);
            for(int k=0;k<6;k++)out[k]+=d*pix[k];
        }
        score.coverage+=*max_element(out,out+6);
    }
    return score;
}
}
