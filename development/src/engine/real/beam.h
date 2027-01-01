#pragma once
#include "track.h"
#include <limits>
namespace real {
using State=array<uint8_t,54>;
inline int inv(int m){return m?m+2-2*((m-1)%3):0;}
inline int axis(int m){return ((m-1)/3)%3;}
inline int face(int m){return (m-1)/3;}
inline State final_state(){State a;for(int i=0;i<54;i++)a[i]=i/9;return a;}
inline State turn(const State& a,int m){
    State d;
    for(int i=0;i<54;i++)d[i]=a[perm[m][i]];
    return d;
}
inline uint32_t hash_state(const State& a){
    // 哈希只用于去重；命中还须完整比对 54 格。
    uint64_t b[7]{};memcpy(b,a.data(),54);
    uint64_t h=b[0]*0x243F6A8885A308D3ull+b[1]*0x13198A2E03707345ull+b[2]*0xA4093822299F31D1ull+b[3]*0x082EFA98EC4E6C89ull
        +b[4]*0x452821E638D01377ull+b[5]*0xBE5466CF34E90C6Dull+b[6]*0xC0AC29B7C97C50DDull;
    return (h>>32)^(h>>17)^h;
}
struct Cell {
    float loss[6];
    uint8_t source[19];
};
struct Alternative {
    float penalty;
    uint8_t id;
    bool operator<(const Alternative& other)const{
        return penalty<other.penalty||(penalty==other.penalty&&id<other.id);
    }
};
struct Signal {
    Cell cells[48];int n=0;
    float mass=0,soft=0;
    Alternative variants[24];
    int charts=0;
    Signal(const Evidence& e,float soften=0,float variant=0,int maximum=0,float cent=1.5){
        soft=soften;
        vector<pair<float,int>> visible;
        for(int i=0;i<54;i++)if(i%9!=4){
            float w=*max_element(e.v[i],e.v[i]+6);
            if(w>.024f)visible.emplace_back(-w,i);
        }
        sort(visible.begin(),visible.end());
        for(auto [minus,i]:visible){
            Cell& a=cells[n++];
            for(int m=0;m<19;m++)a.source[m]=perm[m][i];
            for(int k=0;k<6;k++)a.loss[k]=-minus-e.v[i][k];
            mass-=minus;
        }
        if(maximum>0){
            float base=0;
            for(int i=4;i<54;i+=9)base+=e.v[i][i/9];
            for(int v=0;v<24;v++){
                int moved=0,opposite=0;
                float agree=0;
                for(int i=4;i<54;i+=9){
                    int j=views[v][i];
                    moved+=i!=j;opposite+=(abs(i-j)==27);
                    agree+=e.v[i][j/9];
                }
                if(!moved)continue;
                float prior=variant*(moved==4&&!opposite?1.f:(opposite?2.6f:2.f));
                variants[charts++]={prior+cent*(base-agree),uint8_t(v)};
            }
            sort(variants,variants+charts);charts=min(maximum,charts);
        }
    }
    float error(const State& s,int m=0)const{
        float sum=0;
        for(int j=0;j<n;j++)sum+=cells[j].loss[s[cells[j].source[m]]];
        for(int i=0;i<charts;i++){
            float tmp=variants[i].penalty;
            if(tmp>=sum)break;
            const auto* chart=views[variants[i].id];
            for(int j=0;j<n;j++){
                const auto& a=cells[j];
                tmp+=a.loss[s[perm[m][chart[a.source[0]]]]];
                if(tmp>=sum)break;
            }
            sum=min(tmp,sum);
        }
        return soft>0?sum/(1+max(0.f,sum)*soft):sum;
    }
};
struct Step {int time,move;};
// 同一观测在一层束里会被每个状态的 19 种动作重复读取。
// 先组合视角和动作的置换，内环只需读一张表。分数按原格子顺序相加。
struct ScoreTable {
    const Signal* source=nullptr;
    uint8_t at[24][19][48];
    float loss[48][6];
    int n,charts;
    void load(const Signal& s){
        if(source==&s)return;
        source=&s;n=s.n;charts=s.charts;
        for(int j=0;j<n;j++)copy_n(s.cells[j].loss,6,loss[j]);
        for(int v=0;v<=charts;v++){
            const uint8_t* map=v?views[s.variants[v-1].id]:perm[0];
            for(int m=0;m<19;m++){
                auto* pos=at[v][m];
                for(int j=0;j<n;j++)pos[j]=perm[m][map[s.cells[j].source[0]]];
            }
        }
    }
    float floor()const{return charts?min(0.f,source->variants[0].penalty):0.f;}
    float error(const State& s,int move)const{
        const uint8_t* pos=at[0][move];
        float sum=0;
        for(int j=0;j<n;j++)sum+=loss[j][s[pos[j]]];
        for(int i=0;i<charts;i++){
            float tmp=source->variants[i].penalty;
            if(tmp>=sum)break;
            pos=at[i+1][move];
            // 各项非负，落后时提前结束不会错过较低的候选。
            for(int j=0;j<n;j++){
                tmp+=loss[j][s[pos[j]]];
                if(tmp>=sum)break;
            }
            if(tmp<sum)sum=tmp;
        }
        const float soft=source->soft;
        return soft>0?sum/(1+max(0.f,sum)*soft):sum;
    }
};
using Actions=vector<Step>;
struct BeamNode {
    State state;
    uint8_t move,last;
    int parent,time;
    float cost;
};
using Layer=vector<BeamNode>;
struct Proposal {
    float rank,cost;
    int parent,move;
    bool operator<(const Proposal& a)const{
        return rank<a.rank||(rank==a.rank&&(parent<a.parent||(parent==a.parent&&move<a.move)));
    }
};
struct Options {
    int width=128;
    float fps=30,cost=3.6f,double_cost=1,sep=.074f,look=1,soft=.056f,variant=.56f,cent=1.58f;
    int variants=0,jump=0;float exit=6.5f,jumpCost=.83f;
};
struct Pass {
    Options opt;
    // 只为当前帧和两帧前瞻保留索引，不随整段帧数增长。
    ScoreTable scores[3];
    const ScoreTable& table(const vector<Signal>& obs,int i){
        auto& s=scores[i%3];
        s.load(obs[i]);
        return s;
    }
    vector<Proposal> candidates;
    vector<int> tab;
    Pass(Options o):opt(o){
        candidates.reserve(opt.width*19);
        int cap=32;
        while(cap<opt.width*3)cap*=2;
        tab.assign(cap,-1);
    }
    float penalty(int m,int time,int last,int last_time)const{
        if(!m)return 0;
        float base=opt.cost+(m%3==2?opt.double_cost:0);
        if(!last)return base;
        int gap=abs(time-last_time);
        float u=gap/max(.1f,opt.sep*opt.fps);
        if(face(m)==face(last))base+=opt.cost*max(0.f,1.12f-.47f*u);
        if(axis(m)!=axis(last))base+=opt.cost*.97f*sq(max(0.f,1.f-u));
        return base;
    }
    void expand(const Layer& prev,Layer& cur,int t,int dir,const vector<Signal>& obs,const float *bonus){
        int T=obs.size();
        int before=t+(dir==-1),next=t+dir;
        const auto& row=table(obs,t);
        const auto* after=(next>=0&&next<T&&opt.look>0?&table(obs,next):nullptr);
        candidates.clear();
        // prev 的状态已去重。如果层已满，所有不转动的方案本身就是 width 个不同的下一状态。
        // 仅在严格劣于其中最差者时剔除。相等时仍交给原来的 parent/move 顺序决定。
        float limit=prev.size()==size_t(opt.width)?-numeric_limits<float>::infinity():numeric_limits<float>::infinity();
        for(int j=0;j<int(prev.size());j++){
            const auto& p=prev[j];
            float cost=p.cost+row.error(p.state,0);
            float rank=cost;
            if(after)rank+=after->error(p.state,0)*opt.look;
            candidates.push_back({rank,cost,j,0});
            limit=max(limit,rank);
        }
        const float nextFloor=after?after->floor()*opt.look:0.f;
        if(before<T)
        for(int j=0;j<int(prev.size());j++){
            const BeamNode& p=prev[j];
            for(int m=1;m<19;m++){
                float base=p.cost+penalty(m,before,p.last,p.time);
                if(bonus)base-=bonus[before*19+(dir==1?m:inv(m))];
                float cost=base+row.error(p.state,m);
                if(cost+nextFloor>limit)continue;
                float rank=cost;
                if(after)rank+=after->error(p.state,m)*opt.look;
                if(rank>limit)continue;
                candidates.push_back({rank,cost,j,m});
            }
        }
        cur.clear();cur.reserve(opt.width);
        int cnt=min<int>(candidates.size(),opt.width+opt.width/2+8);
        auto begin=candidates.begin(),end=candidates.end();
        if(cnt<int(candidates.size()))nth_element(begin,begin+cnt,end);
        sort(begin,begin+cnt);
        fill(tab.begin(),tab.end(),-1);
        for(int i=0;i<int(candidates.size())&&int(cur.size())<opt.width;i++){
            if(i==cnt)sort(begin+cnt,end);
            auto& a=candidates[i];auto& p=prev[a.parent];
            int m=a.move;
            State c=m?turn(p.state,m):p.state;
            int h=hash_state(c)&(tab.size()-1);
            while(tab[h]>=0&&cur[tab[h]].state!=c)h=(h+1)&(tab.size()-1);
            if(tab[h]>=0)continue;
            tab[h]=cur.size();
            cur.push_back({c,uint8_t(m),uint8_t(m?m:p.last),a.parent,m?before:p.time,a.cost});
        }
    }
};
struct Solution {
    Actions front,back,joined;
    int joint=-1;
    float f=0,b=0,score=1e9;
};
#include "gap_detail.h"
inline Layer root(const State& s){return {{s,0,0,-1,-10000,0.f}};}
inline Solution decode(const State& initial,const State& terminal,const Evidence *ev,int T,Options options,const float* bonus,bool reverse){
    Pass search(options);
    vector<Signal> obs;obs.reserve(T);
    for(int t=0;t<T;++t)obs.emplace_back(ev[t],options.soft,options.variant,options.variants,options.cent);
    vector<Layer> f(T),b(reverse?T:0);
    Layer start=root(initial),end=root(terminal);
    GapSearch gap(obs,ev,options,bonus);
    for(int t=0;t<T;++t){
        search.expand(t?f[t-1]:start,f[t],t,1,obs,bonus);
        gap.augment(f,t,1);
    }
    Solution out;
    out.front=gap.trace(f,T-1,0,1);out.f=f[T-1][0].cost;
    if(!reverse)return out;
    // 只连接两个方向确实经过的相同状态。未相遇就保留原始前向路径。
    auto& table=search.tab;int mask=table.size()-1;
    int best_i=-1,best_j=-1;
    for(int t=T-1;t>=0;--t){
        search.expand(t+1<T?b[t+1]:end,b[t],t,-1,obs,bonus);
        gap.augment(b,t,-1);
        auto& p=f[t];auto& q=b[t];
        fill(table.begin(),table.end(),-1);
        for(int i=0;i<int(p.size());i++){
            int h=hash_state(p[i].state)&mask;
            while(table[h]>=0)h=(h+1)&mask;
            table[h]=i;
        }
        for(int j=0;j<int(q.size());j++){
            int h=hash_state(q[j].state)&mask;
            while(table[h]>=0&&p[table[h]].state!=q[j].state)h=(h+1)&mask;
            if(table[h]<0)continue;
            int i=table[h];
            float cost=p[i].cost+q[j].cost-obs[t].error(q[j].state);
            if(p[i].last&&q[j].last)
                cost+=search.penalty(q[j].last,q[j].time,p[i].last,p[i].time)-search.penalty(q[j].last,q[j].time,0,0);
            if(cost<out.score){out.score=cost;out.joint=t;best_i=i;best_j=j;}
        }
    }
    out.back=gap.trace(b,0,0,-1);out.b=b[0][0].cost;
    if(out.joint>=0){
        out.joined=gap.trace(f,out.joint,best_i,1);
        auto rhs=gap.trace(b,out.joint,best_j,-1);
        out.joined.insert(out.joined.end(),rhs.begin(),rhs.end());
    }
    return out;
}
}
