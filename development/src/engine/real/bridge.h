#pragma once
#include "phase.h"
namespace real {
// 对短遮挡做局部双向拼接。只从两端已经在视频里跟踪到的状态各走至多两步。
// 时间和中间状态均用同一帧级观测核对，不允许从任意打乱直接补出一条通解。
struct Seam {
    struct JumpState {State s;int row,next;uint8_t a,b;};
    struct Match {int t=0,other=0,left=-1,right=-1;Actions middle;float value=1e30f;};
    Compass& c;
    vector<int> index;
    vector<JumpState> pool;
    Match best;
    int cap;
    Seam(Compass& c_):c(c_),cap(c.guide.bridge){
        int n=32;while(n<cap*512)n*=2;
        index.assign(n,-1);pool.reserve(cap*280);
    }
    template <typename Accept>
    static void sides(const Layer& from,int cap,Accept fn){
        for(int i=0;i<min(cap,int(from.size()));i++){
            auto& p=from[i];
            if(p.cost>from[0].cost+10)continue;
            fn(p.state,i,0,0);
            for(int a=1;a<=18;a++){
                if(p.last&&face(a)==face(p.last))continue;
                State s=turn(p.state,a);
                fn(s,i,a,0);
                for(int b=1;b<=18;b++){
                    if(face(a)==face(b)||(axis(a)==axis(b)&&face(a)>face(b)))continue;
                    fn(turn(s,b),i,a,b);
                }
            }
        }
    }
    void test(int t,int u,int i,int j,int a,int b,int d,int e){
        auto& left=c.forward[t][i];auto& right=c.back[u][j];
        if(left.time<1||right.time<1)return;
        int moves[5]{},n=0;
        for(int m:{a,b,inv(e),inv(d)})if(m){
            if(n>0&&face(m)==face(moves[n]))return;
            moves[++n]=m;
        }
        if(n>u-t)return;
        float pair=left.cost+right.cost;
        if(pair>best.value+15.f)return;
        State states[5];states[0]=left.state;
        for(int k=1;k<=n;k++)states[k]=turn(states[k-1],moves[k]);
        if(states[n]!=right.state)return;
        float dp[5]{0.f,1e10f,1e10f,1e10f,1e10f};
        int prev[5]{left.time,0,0,0,0},when[5][5]{};
        for(int q=t+1;q<=u;q++){
            for(int k=n;k>=0;k--){
                if(k>0){
                    float v=dp[k-1]+c.base.penalty(moves[k],q,k==1?left.last:moves[k-1],prev[k-1]);
                    if(c.bonus)v-=c.bonus[19*q+moves[k]];
                    if(v<dp[k]){
                        dp[k]=v;prev[k]=q;
                        for(int x=1;x<k;x++)when[k][x]=when[k-1][x];
                        when[k][k]=q;
                    }
                }
                if(q!=u)dp[k]+=c.obs[q].error(states[k]);
            }
        }
        float val=dp[n]+pair+c.base.penalty(right.last,right.time,n?moves[n]:left.last,prev[n])-c.base.penalty(right.last,right.time,0,0);
        if(val>=best.value)return;
        best={t,u,i,j,{},val};
        for(int k=1;k<=n;k++)best.middle.push_back({when[n][k],moves[k]});
    }
    Plan run(){
        if(!cap)return {{},0,-1,-1};
        int span=clamp(c.guide.span?c.guide.span:int(round(.315*c.opt.fps)),4,35);
        int stride=max(1,span/4);
        for(int t=3;t+span+4<c.T;t+=stride){
            int u=t+span;
            if(c.obs[t].mass+c.obs[u].mass<3.f)continue;
            pool.clear();fill(index.begin(),index.end(),-1);
            sides(c.forward[t],cap,[&](const auto& s,int i,int a,int b){
                int h=hash_state(s)&(index.size()-1);
                pool.push_back({s,i,index[h],uint8_t(a),uint8_t(b)});
                index[h]=int(pool.size())-1;
            });
            sides(c.back[u],cap,[&](const auto& s,int j,int d,int e){
                int h=hash_state(s)&(index.size()-1);
                for(int k=index[h];k>=0;k=pool[k].next){
                    auto& l=pool[k];
                    if(l.s==s)test(t,u,l.row,j,l.a,l.b,d,e);
                }
            });
        }
        if(best.left<0)return {{},0,-1,-1};
        auto a=c.gap.trace(c.forward,best.t,best.left,1);
        auto b=c.gap.trace(c.back,best.other,best.right,-1);
        if(a.size()<2||b.size()<2)return {{},0,-1,-1};
        a.insert(a.end(),best.middle.begin(),best.middle.end());
        a.insert(a.end(),b.begin(),b.end());
        return {std::move(a),best.value,best.t,int(best.middle.size())};
    }
};
}
