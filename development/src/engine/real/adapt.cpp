#include "bridge.h"
using namespace real;
extern "C" void stack_phase(const uint8_t* states,int n,int top,float* out){
    State p;
    for(int i=0;i<n;i++){
        copy_n(states+i*54,54,p.begin());
        auto h=layouts().measure(p,top);
        *out++=h.progress;*out++=h.top;*out++=h.cross;*out++=h.pairs;*out++=h.oriented;
    }
}
extern "C" int guided_path(const uint8_t* init,const Evidence* ev,int T,const float* param,const float* bonus,const float* optical,int *events,float* stats){
    State initial;copy_n(init,54,initial.begin());
    Options opt{int(param[0]),param[1],param[2],param[3],param[4],param[5],param[6],param[8],param[9],int(param[10]),int(param[11]),param[12],param[13]};
    Guide guide{param[14],param[15],param[16],param[17],int(param[18]),int(param[19]),int(param[20]),int(param[21])};
    bool reverse=param[7]>0;
    Compass search(ev,T,opt,guide,bonus);
    if(optical)search.image_prior(optical,int(param[22]));
    search.run(initial,final_state(),reverse);
    int n=0;
    auto put=[&](const Plan& p,int type){
        if(int(p.history.size())>T+1)return;
        *stats++=p.score;*stats++=type;*stats++=p.cut;*stats++=p.stage;
        *events++=int(p.history.size());
        for(auto a:p.history){*events++=a.time;*events++=a.move;}
        n++;
    };
    put({search.gap.trace(search.forward,T-1,0,1),search.forward[T-1][0].cost,T-1,-1},0);
    if(reverse){
        auto met=search.join();
        if(met.cut>=0)put(met,1);
        else if(guide.bridge){
            auto bridged=Seam(search).run();
            if(bridged.cut>=0)put(bridged,2);
        }
    }
    for(auto& p:search.prefixes())put(p,3);
    return n;
}
