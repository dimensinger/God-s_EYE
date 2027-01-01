#pragma once
#include "beam.h"
#include "charts.h"
#include <cassert>
#include <map>
#include <optional>
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif
namespace real {
// 从公开三阶几何生成 6 种底色下的棱块、角块和槽位。每个掩码都是贴纸的集合。
using Bits=uint64_t;
struct Blocks {
    struct Layout {
        Bits edges[4]{},corners[4]{},middle[4]{},lower=0,up=0;
        int count=0;
    } face[6];
    static int coord(int i,int j){return lround(points[i][j]-.5f*normal[i][j]);}
    static int component(int i,int f){
        int s=0;
        for(int j=0;j<3;j++)s+=coord(i,j)*int(normal[f*9][j]);
        return s;
    }
    static Bits block(int f,int a,int b=-1,bool joint=false){
        Bits bits=0;
        for(int i=0;i<54;i++){
            if(component(i,f)!=(joint?0:-1)||component(i,a)!=1)continue;
            if(b>=0){
                if(component(i,b)!=1)continue;
            }else if(abs(coord(i,0))+abs(coord(i,1))+abs(coord(i,2))!=2)continue;
            bits|=Bits(1)<<i;
        }
        return bits;
    }
    Blocks(){
        for(int f=0;f<6;f++){
            auto& d=face[f];
            for(int i=0;i<54;i++){
                if(component(i,f)<=0)d.lower|=Bits(1)<<i;
                if(i/9==f)d.up|=Bits(1)<<i;
            }
            int edge=0;
            for(int a=0;a<6;a++)if(a%3!=f%3){
                d.edges[edge++]=block(f,a);
                for(int b=a+1;b<6;b++)if(b%3!=a%3&&b%3!=f%3){
                    d.middle[d.count]=block(f,a,b,true);
                    d.corners[d.count++]=block(f,a,b);
                }
            }
        }
    }
    // 返回在固定机身坐标中与标准终态相同的贴纸位。相机转动不能改变此指标。
    static Bits matches(const State& s){
#if defined(__wasm_simd128__)
        constexpr auto goal=[](){
            State q{};
            for(int i=0;i<54;i++)q[i]=i/9;
            return q;
        }();
        auto mask=[&](int i)->Bits{
            auto raw=wasm_v128_load(s.data()+i);
            return wasm_i8x16_bitmask(wasm_i8x16_eq(raw,wasm_v128_load(goal.data()+i)));
        };
        // 末段回移 10 字节，重合处按位或，避免读取第 54 格之外的内存。
        return mask(0)|(mask(16)<<16)|(mask(32)<<32)|(mask(38)<<38);
#else
        Bits bits=0;
        for(int j=0;j<6;j++){
            int u=j*9;
            for(int k=0;k<9;k++)bits|=Bits(s[u+k]==j)<<(u+k);
        }
        return bits;
#endif
    }
    struct Stage {
        float progress=0;int top=-1,cross=0,pairs=0;bool oriented=false;
    };
    Stage measure(const State& s,int lock=-1)const{
        Bits bad=~matches(s);Stage best;
        for(int f=0;f<6;f++){
            if(lock>=0&&lock!=f)continue;
            auto& d=face[f];
            int a=0,b=0,c=0;
            for(int j=0;j<4;j++){
                a+=!(d.edges[j]&bad);
                int e=!(d.middle[j]&bad),p=!(d.corners[j]&bad);
                b+=e*p;c+=e+p;
            }
            float h=1.21f*a+1.49f*b+.23f*c+.55f*(a==4)+.53f*(a==4&&b==4);
            bool oriented=!(bad&d.up);
            if(h>best.progress)best={h,f,a,b,oriented};
        }
        return best;
    }
};
inline const Blocks& layouts(){static Blocks index;return index;}
struct Guide {
    float phase=0,drift=0,hand=0,tempo=0;
    int top=-1,entries=12,bridge=0,span=0;
};
struct Plan {
    Actions history;
    float score=0;
    int cut=0,stage=-1;
};
struct Window {
    int t,parent,top;float rank;
};
struct Compass {
    Pass base;
    Options opt;
    Guide guide;
    vector<Signal> obs;
    const Evidence* ev;
    const float* bonus;
    GapSearch gap;
    int T;
    map<State,Window> endings;
    int optics=0;
    const float* prior=nullptr;
    vector<uint8_t> previous,scratch;
    void image_prior(const float* a,int k){
        prior=a;optics=k;
    }
    void remember(const Layer& beam,int t,int dir){
        if(!prior)return;
        auto src=prior+(dir<0?T:0)*600+t*600;
        Projector p(obs[t],src,optics);
        scratch.resize(beam.size());
        for(int j=0;j<int(beam.size());j++){
            int idx=beam[j].parent;
            int v=idx>=0&&idx<int(previous.size())?previous[idx]:24;
            p.error(beam[j].state,0,v,&scratch[j]);
        }
        previous.swap(scratch);
    }
    vector<Layer> forward,back;
    Compass(const Evidence* images,int n,Options params,Guide g,const float* b):
        base(params),opt(params),guide(g),ev(images),bonus(b),gap(obs,ev,opt,bonus),T(n),forward(n),back(n){
        obs.reserve(T);
        for(int t=0;t<T;++t)obs.emplace_back(images[t],opt.soft,opt.variant,opt.variants,opt.cent);
    }
    float wrist(const Blocks::Stage& h,int m,int last,int dir,int gap)const{
        if(!m||!last||h.top<0||guide.hand<=0)return 0;
        int top=h.top;
        if(h.cross<2&&h.pairs<1)return 0;
        float p=0;
        if(face(m)==(top+3)%6&&axis(m)!=axis(last))p+=.6f;
        if(face(m)==top)p-=.29f;
        if(face(m)==top&&face(last)!=top)p-=.11f;
        if(face(last)==top&&face(m)!=top)p-=.08f;
        if(axis(m)!=axis(last)&&face(m)!=top&&face(last)!=top)p+=.20f;
        if(dir<0&&h.cross+h.pairs>=8)p*=.15f;
        if(!gap)p=0;
        return guide.hand*p;
    }
    void step(const Layer& prev,Layer& cur,int t,int dir){
        if(!prior&&((guide.phase==0&&guide.drift==0&&guide.hand==0&&guide.tempo==0)||dir<0)){
            base.expand(prev,cur,t,dir,obs,bonus);return;
        }
        const auto& block=layouts();
        std::optional<Projector> projector;
        if(prior)projector.emplace(obs[t],prior+((dir<0?T:0)+t)*600,optics);
        auto& raw=base.candidates;
        raw.clear();
        int next=t+dir,before=t+(dir<0);
        const auto& now=base.table(obs,t);
        const auto* after=next>=0&&next<T&&opt.look>0?&base.table(obs,next):nullptr;
        const auto* far=(next+dir>=0&&next+dir<T&&guide.tempo>0)?&base.table(obs,next+dir):nullptr;
        for(int j=0;j<int(prev.size());j++){
            auto& p=prev[j];auto state=block.measure(p.state,guide.top);
            int view=previous.empty()?24:previous[j];
            for(int m=0;m<19;m++){
                if(m&&before==T)continue;
                float cost=p.cost+base.penalty(m,before,p.last,p.time);
                if(m&&bonus)cost-=bonus[before*19+(dir>0?m:inv(m))];
                if(m)cost+=wrist(state,m,p.last,dir,abs(before-p.time));
                cost+=projector?projector->error(p.state,m,view):now.error(p.state,m);
                float rank=cost;
                if(after&&opt.look>0)rank+=after->error(p.state,m)*opt.look;
                if(far&&guide.tempo>0)rank+=far->error(p.state,m)*guide.tempo;
                raw.push_back({rank,cost,j,m});
            }
        }
        // 先以图像保留足够宽的队列。每个候选只计算一次阶段，避免把停顿累计为进度。
        int n=min(int(raw.size()),opt.width*7+32);
        if(n<int(raw.size()))nth_element(raw.begin(),raw.begin()+n,raw.end());
        auto& tab=base.tab;
        for(int i=0;i<n;i++){
            auto& r=raw[i];int m=r.move;
            auto& p=prev[r.parent];
            State s=m?turn(p.state,m):p.state;
            float value=dir>0?block.measure(s,guide.top).progress:0.f;
            r.cost-=guide.drift*value/opt.fps;
            r.rank-=guide.phase*value+guide.drift*value/opt.fps;
        }
        int cnt=min(n,2*opt.width+4);
        auto first=raw.begin();
        if(cnt<n)nth_element(first,first+cnt,first+n);
        sort(first,first+cnt);fill(tab.begin(),tab.end(),-1);
        cur.clear();cur.reserve(opt.width);
        for(int i=0;i<n&&int(cur.size())<opt.width;i++){
            if(i==cnt)sort(first+cnt,first+n);
            auto& r=raw[i];int m=r.move;auto& p=prev[r.parent];
            State s=m?turn(p.state,m):p.state;
            int h=hash_state(s)&(tab.size()-1);
            while(tab[h]>=0&&cur[tab[h]].state!=s)h=(h+1)&(tab.size()-1);
            if(tab[h]>=0)continue;
            tab[h]=int(cur.size());
            cur.push_back({s,uint8_t(m),uint8_t(m?m:p.last),r.parent,m?before:p.time,r.cost});
        }
    }
    void observe(int t){
        if(!guide.entries||t<9||t>=T-2)return;
        const auto& p=forward[t];
        auto goal=final_state();
        for(int i=0;i<int(p.size());i++){
            if(p[i].state==goal)continue;
            auto h=layouts().measure(p[i].state,guide.top);
            if(h.cross<4||h.pairs<4)continue;
            float r=p[i].cost-p[0].cost+float(i)/opt.width;
            if(r>opt.cost*6.f+9)continue;
            auto k=endings.find(p[i].state);
            if(k==endings.end()||r+.0001f<k->second.rank)
                endings[p[i].state]={t,i,h.top,r};
        }
    }
    vector<Plan> prefixes()const{
        vector<Window> order;
        for(auto& it:endings)order.push_back(it.second);
        sort(order.begin(),order.end(),[](const Window& a,const Window& b){
            if(a.rank!=b.rank)return (a.rank) < (b.rank);
            return a.t!=b.t?a.t<b.t:a.parent<b.parent;
        });
        vector<Plan> out;
        for(auto a:order){
            if(int(out.size())>=guide.entries)break;
            auto steps=gap.trace(forward,a.t,a.parent,1);
            if(steps.size()<10)continue;
            out.push_back({std::move(steps),a.rank,a.t,a.top});
        }
        return out;
    }
    void run(const State& initial,const State& end,bool reverse){
        Layer seed=root(initial),sink=root(end);
        for(int t=0;t<T;t++){
            step(t?forward[t-1]:seed,forward[t],t,1);
            gap.augment(forward,t,1);observe(t);remember(forward[t],t,1);
        }
        if(!reverse)return;
        previous.clear();
        for(int t=T-1;t>=0;t--){
            step(t+1<T?back[t+1]:sink,back[t],t,-1);
            gap.augment(back,t,-1);remember(back[t],t,-1);
        }
    }
    Plan join(){
        auto& tab=base.tab;int mask=tab.size()-1;
        float best=1e30;int ti=-1,pi=-1,qi=-1;
        for(int t=T-1;t>=0;--t){
            auto& p=forward[t];auto& q=back[t];
            fill(tab.begin(),tab.end(),-1);
            for(int i=0;i<int(p.size());i++){
                int h=hash_state(p[i].state)&mask;
                while(tab[h]>=0)h=(h+1)&mask;
                tab[h]=i;
            }
            for(int j=0;j<int(q.size());j++){
                int h=hash_state(q[j].state)&mask;
                while(tab[h]>=0&&p[tab[h]].state!=q[j].state)h=(h+1)&mask;
                if(tab[h]<0)continue;
                int i=tab[h];float a=p[i].cost+q[j].cost-obs[t].error(q[j].state);
                if(p[i].last&&q[j].last)a+=base.penalty(q[j].last,q[j].time,p[i].last,p[i].time)-base.penalty(q[j].last,q[j].time,0,0);
                if(a<best){best=a;ti=t;pi=i;qi=j;}
            }
        }
        if(ti<0)return {{},0,-1,-1};
        auto a=gap.trace(forward,ti,pi,1);auto b=gap.trace(back,ti,qi,-1);
        a.insert(a.end(),b.begin(),b.end());
        return {std::move(a),best,ti,-1};
    }
};
}
