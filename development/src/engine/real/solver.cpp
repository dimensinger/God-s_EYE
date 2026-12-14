#include "track.h"
using namespace real;
extern "C" void track_local(const float *matrix,int T,int W,float fps,float smooth_ms,int passes,float *output){
    auto rows=read_data(matrix,T,W);
    auto cams=smooth(path(rows,fps,passes),fps,smooth_ms);
    for(int i=0;i<T;i++){
        cams[i].camera.save(output+i*14);
        output[i*14+13]=cams[i].fit;
    }
}
extern "C" void measure_local(const float *matrix,int T,int W,const float* cam,const uint8_t* map,float dense,Evidence *out,float *stats){
    auto rows=read_data(matrix,T,W);
    for(int i=0;i<T;i++){
        Cam c;c.restore(cam+i*14);
        Shape sh;sh.make(c);
        auto value=evaluate(sh,rows[i],c,{map?map+i*7*2304:nullptr},out[i],dense);
        float w=.14f+.86f*sat((value.good+cam[i*14+13]*.75f-.9f)*.185f);
        for(auto& slot:out[i].v)for(auto& a:slot)a*=w;
        stats[i*4]=value.good;stats[i*4+1]=value.coverage;stats[i*4+2]=value.center;stats[i*4+3]=value.inliers;
    }
}
#include "beam.h"
extern "C" void search_path(const uint8_t* init,const uint8_t* final,const Evidence* ev,int T,
                        const float* param,const float* bonus,int* events,float* cost){
    State initial,end;copy_n(init,54,initial.data());copy_n(final,54,end.data());
    Options opt{int(param[0]),param[1],param[2],param[3],param[4],param[5],param[6],param[8],param[9],int(param[10]),min(5,int(param[11])),param[12],param[13]};
    auto sol=decode(initial,end,ev,T,opt,bonus,param[7]>0);
    for(auto a:{&sol.front,&sol.back,&sol.joined}){
        *events++=int(a->size());
        for(auto& v:*a){*events++=v.time;*events++=v.move;}
    }
    cost[0]=sol.f;cost[1]=sol.b;cost[2]=sol.score;cost[3]=sol.joint;
}
// 活动层预测置换只对共同可见的格子计分。无证据时余量为 0。
extern "C" void pair_color(const Evidence *img,int n,int radius,float *out){
    if(radius<=0)return;
    for(int t=0;t<n;t++){
        Evidence left{},right{};float wl[54]{},wr[54]{};
        for(int j=0;j<radius;j++){
            auto& a=img[max(0,t-1-j)];auto& b=img[min(n-1,t+j)];
            for(int i=0;i<54;i++)
                for(int k=0;k<6;k++){
                    left.v[i][k]+=a.v[i][k];right.v[i][k]+=b.v[i][k];
                }
        }
        for(int i=0;i<54;i++){
            for(int k=0;k<6;k++){wl[i]+=left.v[i][k];wr[i]+=right.v[i][k];}
        }
        auto matched=[&](int i,int j){
            float hit=0;
            for(int k=0;k<6;k++)hit+=left.v[i][k]*right.v[j][k];
            return (hit-.40f*wl[i]*wr[j])/(max(wl[i],wr[j])+radius*.16f)/radius;
        };
        float idle[54];
        for(int i=0;i<54;i++)idle[i]=matched(i,i);
        out[19*t]=0;
        for(int m=1;m<19;m++){
            float a=0;
            for(int i=0;i<54;i++)if(perm[m][i]!=i)a+=matched(perm[m][i],i)-idle[i];
            out[19*t+m]=a;
        }
    }
}
#include "warp.h"
extern "C" void align_sequences(const uint8_t* init,const Evidence* ev,int n,const uint8_t* codes,int count,int len,
                                const float* params,float* values,int* stamps,const int* guide){
    State s;copy_n(init,54,s.data());
    Warp warp(ev,n,params[0],params[1],params[2],int(params[3]));
    for(int j=0;j<count;j++){
        int l=len;
        while(l&&codes[l-1]==0)l--;
        warp.align(s,codes,l,params[4],int(params[5]),params[6],values,stamps,guide?guide+j*len:nullptr,int(params[7]));
        values+=2;stamps+=len;codes+=len;
    }
}
