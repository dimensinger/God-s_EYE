#pragma once
#include "beam.h"
namespace real {
// 每个束节点选定与它的色序和上一步相容的机身朝向，而非固定整段所有节点共用的唯一机身朝向。
struct Projector {
    using List=array<Alternative,24>;
    array<List,25> options;
    int maxviews;
    const Signal& row;
    Projector(const Signal& signal,const float* source,int k):maxviews(k),row(signal){
        for(int i=0;i<25;i++){
            auto& a=options[i];
            for(int j=0;j<24;j++)a[j]={*source++,uint8_t(j)};
            sort(a.begin(),a.end());
        }
    }
    float error(const State& s,int m,int prev,uint8_t* id=nullptr)const{
        const auto* a=options[prev].data();
        float best=1e20f;int view=0;
        for(int i=0;i<maxviews;i++){
            float loss=a[i].penalty;
            if(loss>=best)break;
            auto const& ctr=views[a[i].id];
            for(int j=0;j<row.n;j++){
                auto& pt=row.cells[j];
                loss+=pt.loss[s[perm[m][ctr[pt.source[0]]]]];
                if(loss>=best)break;
            }
            if(loss<best){view=a[i].id;best=loss;}
        }
        if(id)*id=view;
        return best/(1.f+row.soft*best);
    }
};
}
