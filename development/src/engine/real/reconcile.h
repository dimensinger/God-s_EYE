#pragma once
#include "beam.h"
namespace real::reconcile {
// 两端各自沿影像走到中间，不要求先找到能复原的路径。只用来检验朝向和物理贴纸对应。
// 任何颜色更新都来自真实可见格子；路径预期颜色不写入证据，遮挡不产生额外质量。
struct Trace {
    State ids,colors;
    explicit Trace(State s):colors(s){iota(ids.begin(),ids.end(),0);}
    void move(int m){ids=turn(ids,m);colors=turn(colors,m);}
};
inline vector<Trace> track(State start,const Actions& steps,int n,bool reverse){
    vector<Trace> rows(n,Trace(start));
    Trace q(start);
    int pos=reverse?int(steps.size())-1:0;
    for(int i=0;i<n;i++){
        int t=reverse?n-1-i:i;
        if(reverse){
            while(pos>=0&&steps[pos].time>t)q.move(inv(steps[pos--].move));
        }else{
            while(pos<int(steps.size())&&steps[pos].time<=t)q.move(steps[pos++].move);
        }
        rows[t]=q;
    }
    return rows;
}
inline bool warm(int c){return c==1||c==4;}
struct Direction {
    int v=-1;
    float fit=-1.f,margin=0;
};
inline Direction check(const Evidence& e,const State& physical){
    float mass=0;
    int known[54],count=0;
    for(int i=0;i<54;i++){
        const float* p=e.v[i];
        float w=max(max(p[0],p[2]),max(p[3],p[5]));
        if(w<.075f||w<p[1]+p[4])continue;
        known[count++]=i;mass+=w;
    }
    if(mass<2.5f||count<4)return {};
    float best=-1,second=-1;
    int view=-1;
    for(int v=0;v<24;v++){
        float score=0;
        for(int j=0;j<count;j++){
            int i=known[j],c=physical[views[v][i]];
            if(!warm(c))score+=e.v[i][c];
        }
        if(score>best){second=best;best=score;view=v;}
        else second=max(second,score);
    }
    return {view,best/mass,(best-second)/mass};
}
struct Vote {int t,slot;float orange,weight;};
inline void adjust(Evidence* e,int n,float hz,const vector<Trace>& a,const vector<Trace>& b,int step,float* stats){
    // 同一个朝向必须能同时解释双向状态。局部校正保留各格的颜色分布和原本的权重。
    vector<vector<Vote>> groups(54*54);
    for(int t=0;t<n;t++){
        auto& f=a[t/step];auto& r=b[t/step];
        Direction left=check(e[t],f.colors),right=check(e[t],r.colors);
        if(left.v<0||left.v!=right.v||min(left.fit,right.fit)<.68f||min(left.margin,right.margin)<.13f)continue;
        stats[0]++;
        const auto& p=views[left.v];
        if(p[0]!=0||p[1]!=1){
            Evidence copy=e[t];
            float was=0,now=0;
            for(int i=4;i<54;i+=9){
                was+=copy.v[i][i/9];now+=copy.v[i][p[i]/9];
            }
            if(was>now+.24f)continue;
            for(int i=0;i<54;i++)copy_n(copy.v[i],6,e[t].v[p[i]]);
            stats[1]++;
        }
        for(int j=0;j<54;j++){
            auto* q=e[t].v[j];
            float w=q[1]+q[4];
            if(w<.1f||w<2.f*(q[0]+q[2]+q[3]+q[5]))continue;
            int group=f.ids[j]*54+r.ids[j];
            groups[group].push_back({t,j,q[4]/w,w});
        }
    }
    const int radius=max(2,int(nearbyintf(hz*.18f)));
    for(auto& group:groups){
        int left=0,right=0;
        for(auto& v:group){
            while(group[left].t<v.t-radius)left++;
            while(right<int(group.size())&&group[right].t<=v.t+radius)right++;
            float den=0,orange=0;
            int votes=0;
            for(int i=left;i<right;i++){
                const Vote& a=group[i];
                if(a.t==v.t||a.weight<.25f)continue;
                float w=a.weight*(1.f-.5f*abs(v.t-a.t)/radius);
                orange+=w*a.orange;den+=w;votes++;
            }
            if(votes<2||den<.65f)continue;
            float prob=orange/den;
            if(fabsf(prob-.5f)<.28f||fabsf(prob-v.orange)<.08f)continue;
            float mix=min(.68f,den/(den+2.f*v.weight));
            float next=v.orange+mix*(prob-v.orange);
            float* q=e[v.t].v[v.slot];
            q[4]=v.weight*next;q[1]=v.weight-q[4];
            stats[2]++;stats[3]+=(v.orange>.5f)!=(next>.5f);
        }
    }
}
}
