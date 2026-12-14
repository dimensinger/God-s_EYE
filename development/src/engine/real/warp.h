#pragma once
#include "beam.h"
namespace real {
// 固定一个路径假设，重估每一步的时间。起止缀可以在画外，必须另行计数。
struct Warp {
    vector<Signal> signal;
    int n;
    Warp(const Evidence* e,int T,float smooth,float variant,float cent,int k):n(T){
        signal.reserve(T);
        for(int t=0;t<T;t++)signal.emplace_back(e[t],smooth,variant,k,cent);
    }
    float align(const State& init,const uint8_t* codes,int L,float gap,int missed,float tail,float* value,int *times,
                const int* guide=nullptr,int radius=999999)const{
        vector<State> states(L+1);states[0]=init;
        for(int i=0;i<L;i++)states[i+1]=turn(states[i],codes[i]);
        vector<float> prev(L+1,1e9),curr(L+1);
        vector<int> parent(n*(L+1),-1);
        prev[0]=0;
        for(int t=0;t<n;t++){
            for(int i=0;i<=L;i++){
                if(guide&&((i>0&&t<guide[i-1]-radius)||(i<L&&t>=guide[i]+radius))){
                    curr[i]=1e9;continue;
                }
                int k=i;
                float b=prev[i];
                if(i&&prev[i-1]<b){b=prev[i-1];k=i-1;}
                if(i>1&&prev[i-2]+gap<b){b=prev[i-2]+gap;k=i-2;}
                curr[i]=b<1e8?b+signal[t].error(states[i]):1e9;
                parent[t*(L+1)+i]=k;
            }
            prev.swap(curr);
        }
        int j=L;
        float best=prev[L];
        for(int i=max(0,L-missed);i<L;i++){
            float v=prev[i]+(L-i)*tail;
            if(v<best){best=v;j=i;}
        }
        value[0]=best;value[1]=L-j;
        if(best>=1e8){fill_n(times,L,-1);return best;}
        for(int i=j;i<L;i++)times[i]=n;
        for(int t=n-1;t>=0&&j;--t){
            int before=parent[t*(L+1)+j];if(before<0){value[0]=1e9;return 1e9;}
            while(j>before)times[--j]=t;
        }
        return best;
    }
};
}
