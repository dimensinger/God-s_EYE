#pragma once
// 仅从画面已达到的 F2L / OLL 状态出发，按公开的末层手法重打分。绝不允许画外补全。
#include "warp.h"
#include <map>
#include <set>
#include <tuple>

namespace tail {
using namespace std;
using namespace real;
using Codes=vector<uint8_t>;
using Lookup=map<State,vector<Codes>>;
Lookup oll,pll;

Codes collapse(const Codes& raw){
    vector<array<int,3>> stack;
    for(int m:raw){
        if(!m)continue;
        int j=1+face(m)/3;
        if(stack.empty()||stack.back()[0]!=axis(m))stack.push_back({axis(m),0,0});
        auto& a=stack.back();
        a[j]=(a[j]+m-3*face(m))%4;
        if(a[1]==0&&a[2]==0)stack.pop_back();
    }
    Codes v;
    for(auto a:stack)for(int i=0;i<2;i++)if(a[1+i])v.push_back(3*a[0]+9*i+a[1+i]);
    return v;
}
int prefix(const Codes& a,const Codes& b){
    int j=0;while(j<int(min(a.size(),b.size()))&&a[j]==b[j])j++;return j;
}
struct Stage{int j;State cube;int top;bool oriented;};
vector<Stage> suffix(State s,const Actions& path){
    vector<Stage> rows;
    if(path.size()<11)return rows;
    bool seen[6][2]{};
    for(int j=1;j<=int(path.size());j++){
        s=turn(s,path[j-1].move);
        int left=int(path.size())-j;
        if(j<10||left>46||s==final_state())continue;
        for(int top=0;top<6;top++){
            bool oriented=true,ready=true;
            for(int i=0;i<54;i++)if(s[i]!=i/9){
                if(i/9==top)oriented=false;
                if(V(points[i]).dot(V(normal[9*top]))<=.5f){ready=false;break;}
            }
            if(ready&&(!oriented||left<=27)&&!seen[top][oriented]){
                seen[top][oriented]=true;rows.push_back({j,s,top,oriented});
            }
        }
    }
    return rows;
}
vector<Codes> algorithms(const State& s,int top,bool oriented){
    int u=0;while(u<24&&views[u][4]/9!=top)u++;
    if(u==24)return {};
    int f[6],inv[6];State key;
    for(int i=0;i<6;i++){f[i]=views[u][9*i+4]/9;inv[f[i]]=i;}
    for(int j=0;j<54;j++){
        int c=inv[s[views[u][j]]];key[j]=oriented?c:int(c==0);
    }
    if(oriented&&key==final_state())return {Codes{}};
    auto& table=oriented?pll:oll;
    auto found=table.find(key);
    if(found==table.end()){
        if(oriented)for(int m=1;m<=3;m++)if(turn(key,m)==final_state())return {Codes{uint8_t(3*top+m)}};
        return {};
    }
    auto rows=found->second;
    for(auto& seq:rows)for(auto& m:seq)m+=3*(f[face(m)]-face(m));
    return rows;
}
vector<Codes> candidates(const Stage& st,const Codes& observed){
    set<Codes> options;
    for(auto& a:algorithms(st.cube,st.top,st.oriented)){
        if(st.oriented){if(a.size()>=3)options.insert(a);continue;}
        State mid=st.cube;for(int m:a)mid=turn(mid,m);
        for(auto& b:algorithms(mid,st.top,true)){
            Codes c=a;c.insert(c.end(),b.begin(),b.end());c=collapse(c);
            if(c.size()>=3)options.insert(std::move(c));
        }
    }
    vector<Codes> q(options.begin(),options.end());
    auto key=[&](const Codes& v){
        return make_tuple(-prefix(v,observed),abs(int(v.size())-int(observed.size())),v.size());
    };
    stable_sort(q.begin(),q.end(),[&](const Codes& a,const Codes& b){return key(a)<key(b);});
    if(q.size()>256)q.resize(256);
    return q;
}

Actions fit(const State& initial,const Actions& path,const Evidence* ev,int n,float hz,float* info){
    auto stages=suffix(initial,path);
    if(stages.empty())return {};
    // 已录到一条唯一可辨认的 PLL 前缀，但摄像头在算法途中停止。这种情况单独视为不完整。
    if(n-1-path.back().time<=max(4.f,.56f*hz)){
        set<Codes> endings;
        for(auto st:stages)if(st.oriented){
            Codes q;for(int i=st.j;i<int(path.size());i++)q.push_back(path[i].move);
            auto obs=collapse(q);if(obs.size()<6)continue;
            for(auto& seq:algorithms(st.cube,st.top,true)){
                int d=int(seq.size())-int(obs.size());
                if(d>0&&d<=min(7,int(obs.size()))&&prefix(seq,obs)==int(obs.size()))
                    endings.emplace(seq.begin()+obs.size(),seq.end());
            }
        }
        if(endings.size()==1)return {};
    }
    int tried=0;
    for(auto it=stages.rbegin();it!=stages.rend();++it){
        const auto& stage=*it;int j=stage.j;
        if(!stage.oriented&&any_of(stages.begin(),stages.end(),[=](const Stage& a){return a.oriented&&a.j>j;}))continue;
        int start=path[j-1].time,duration=n-start;
        if(duration<3||duration>hz*20||int(path.size())-j<2)continue;
        Codes raw;for(int i=j;i<int(path.size());i++)raw.push_back(path[i].move);
        Codes obs=collapse(raw);
        auto list=candidates(stage,obs);
        if(list.empty())continue;
        int k=max(1,int(nearbyintf(hz/32))),count=(duration+k-1)/k;
        vector<Evidence> packed(count);
        for(int i=0;i<duration;i++)for(int f=0;f<54;f++)for(int c=0;c<6;c++)
            packed[i/k].v[f][c]+=ev[start+i].v[f][c]/k;
        float mass=0;for(auto& e:packed)mass+=e.confidence();
        Warp warp(packed.data(),count,.065f,.65f,2.1f,5);
        struct Match{float rank,loss;int ix;vector<int> times;};
        auto align=[&](const Codes& v,vector<int>& t){
            float values[2];t.resize(v.size());
            return warp.align(stage.cube,v.data(),int(v.size()),2.5f,0,4.3f,values,t.data());
        };
        vector<int> times;
        float base=align(raw,times);
        vector<Match> result;
        for(int i=0;i<int(list.size());i++){
            auto& seq=list[i];int length=seq.size();
            if(length>duration*16/hz+2||length<max(3.f,float(obs.size())*.4f))continue;
            float cost=align(seq,times);
            if(cost>=1e8f||times.front()<0||times.back()>=count)continue;
            if(length>5&&(times.back()-times.front())*k<(length-2)*hz/19)continue;
            result.push_back({cost+2.4f*length,cost,i,times});
        }
        stable_sort(result.begin(),result.end(),[](const Match& a,const Match& b){return a.rank < b.rank;});
        for(auto& match:result){
            if(++tried>5)return {};
            auto& seq=list[match.ix];
            float delta=match.loss-base,ratio=match.loss/max(1.f,mass);
            float margin=-delta+2.4f*(int(obs.size())-int(seq.size()));
            int matched=prefix(obs,seq);
            if(ratio>.235f||!((delta<-.2f&&margin>=-6)||(matched>=5&&delta<3.5f)))continue;
            if(mass*k<max(36.f,float(seq.size())*5))continue;
            Actions out(path.begin(),path.begin()+j);
            for(int i=0;i<int(seq.size());i++)out.push_back({start+k*match.times[i],seq[i]});
            info[4]=j;info[5]=matched;info[6]=ratio;
            return out;
        }
    }
    return {};
}
} // namespace tail

extern "C" int load_bank(const uint8_t* bytes,int count){
    // 发行构建仅由已校验的公开公式表生成。键值为 54 个颜色（PLL）或 54 个顶色掩码（OLL）。
    tail::oll.clear();tail::pll.clear();
    int at=0,loaded=0;
    while(at<count){
        if(at+57>count)return -1;
        auto& table=bytes[at++]?tail::pll:tail::oll;
        real::State key;copy_n(bytes+at,54,key.begin());at+=54;
        int n=bytes[at]+256*int(bytes[at+1]);at+=2;
        auto& list=table[key];
        for(int k=0;k<n;k++){
            if(at>=count)return -1;
            int len=bytes[at++];
            if(len<1||len>60||at+len>count)return -1;
            for(int j=0;j<len;j++)if(bytes[at+j]<1||bytes[at+j]>18)return -1;
            list.emplace_back(bytes+at,bytes+at+len);at+=len;loaded++;
        }
    }
    return loaded;
}
