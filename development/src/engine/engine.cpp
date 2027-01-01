// 时序模块只看到匿名观测、采样率和公开初态，无文件、成绩库或联网接口。
#include "grid.h"
#include "tail.h"
#include "real/reconcile.h"
extern "C" {
void track_local(const float*, int, int, float, float, int, float*);
void measure_local(const float*, int, int, const float*, const uint8_t*, float, Evidence*, float*);
void pair_color(const Evidence*, int, int, float*);
int guided_path(const uint8_t*, const Evidence*, int, const float*, const float*, const float*, int*, float*);
}
namespace {
using Chart=array<int,54>;
using Charts=array<Chart,48>;
Charts mappings(){
    Charts a{};
    for(int i=0;i<54;i++){
        int j=0;
        while(j<54 && (points[i][0]!=-points[j][0]||points[i][1]!=points[j][1]||points[i][2]!=points[j][2]))j++;
        if(j==54)abort();
        for(int u=0;u<24;u++){a[u][i]=views[u][i];a[24+u][i]=views[u][j];}
    }
    return a;
}
const Charts& maps(){static const Charts m=mappings();return m;}
float score(const Evidence& e,const State& s,const Chart& a){
    float w=0;for(int i=0;i<54;i++)w+=e.v[i][s[a[i]]];return w;
}
float compat(const Evidence& e,const State& s){
    float w=0;for(int i=0;i<54;i++)w+=e.v[i][s[i]];return w;
}
template<class Fn> float smooth_at(int t,int n,int r,Fn f){
    double z=0;for(int i=t-r;i<=t+r;i++)z+=f(clamp(i,0,n-1));return float(z/(2*r+1));
}
// 两条互斥镜像假设，各自用 24 种朝向做维特比解码。
vector<int> orientation(const Camera* cam,const Evidence* e,const State& initial,int n,float hz,float penalty) {
    const auto& transforms=maps();
    int start=min(n,max(10,rounded(.33f*n))),w=max(1,rounded(hz*.048f));
    vector<float> mass(n),jump(n);
    vector<array<float,48>> centers(n),prefix(start);
    for(int t=0;t<n;t++){
        mass[t]=e[t].confidence();
        for(int u=0;u<48;u++){
            auto& a=transforms[u];float sc=0;
            for(int i=4;i<54;i+=9)sc+=e[t].v[i][a[i]/9];
            centers[t][u]=sc;
            if(t<start)prefix[t][u]=score(e[t],initial,a);
        }
        if(t){
            float speed=3-inner_product(cam[t].begin(),cam[t].begin()+9,cam[t-1].begin(),0.f);
            float vis=min(cam[t][13],cam[t-1][13]);
            jump[t]=penalty*clamp(.42f+.16f*vis-.92f*max(0.f,speed),.19f,1.1f)*clamp(hz/36.f,.83f,1.5f);
        }
    }
    float best=-1e20f;vector<int> view(n);
    for(int k:{0,24}){
        vector<float> strength(start,-1e9f);
        float peak=-1e9f;int pivot=0;
        for(int t=0;t<start;t++){
            for(int u=k;u<k+24;u++){
                float match=smooth_at(t,start,w,[&](int j){return prefix[j][u]-.60f*mass[j];});
                strength[t]=max(strength[t],match);
            }
            if(strength[t]-.70f*t/start>strength[pivot]-.70f*pivot/start)pivot=t;
            peak=max(peak,strength[t]);
        }
        if(peak>.24f)for(int t=0;t<start;t++)if(strength[t]>max(.8f,peak*.53f)){pivot=t;break;}
        vector<array<int,24>> back(n);
        array<float,24> cost{};
        for(int t=0;t<n;t++){
            int p=max_element(cost.begin(),cost.end())-cost.begin();
            float ref=cost[p]-jump[t];
            for(int i=0;i<24;i++){
                back[t][i]=cost[i]<ref?p:i;
                float obs=centers[t][k+i];
                if(t<start&&abs(t-pivot)<=w)obs+=.58f*(prefix[t][k+i]-mass[t]);
                cost[i]=max(cost[i],ref)+obs;
            }
        }
        int p=max_element(cost.begin(),cost.end())-cost.begin();
        if(cost[p]+2.4f*peak>best){
            best=cost[p]+2.4f*peak;
            for(int t=n-1;t>=0;t--){view[t]=k+p;p=back[t][p];}
        }
    }
    return view;
}

bool valid(const uint8_t *s,int n,float hz){
    if(n<1||n>limit||!isfinite(hz)||hz<5||hz>125)return false;
    int count[6]={};
    for(int i=0;i<54;i++)if(s[i]>5||(i%9==4&&s[i]!=i/9)||++count[s[i]]>9)return false;
    return true;
}
pair<int,int> window(const Evidence* e,int n,const State& initial,float hz,int trim){
    State sol=final_state();
    if(!trim)return {0,n};
    vector<float> w(n),a(n),b(n);
    for(int t=0;t<n;t++){
        w[t]=e[t].confidence();a[t]=compat(e[t],initial);b[t]=compat(e[t],sol);
    }
    int r=max(1,rounded(hz*(trim==1?.063f:.032f)));
    auto avg=[&](const vector<float>& v,int t){return smooth_at(t,n,r,[&](int i){return v[i];});};
    int lo=0,hi=n;
    if(trim==1){
        int last=-1;
        for(int i=0;i<int(min(float(n),max(.45f*n,.9f*hz)));i++){
            float d=avg(w,i);
            if(d>5&&avg(a,i)>.835f*d){
                if(last>=0&&i-last>hz*.77f)break;
                last=i;
            }
        }
        lo=max(0,last-max(3,rounded(.14f*hz)));
    }else{
        float acc=0,peak=0;
        for(int i=0;i<rounded(.69f*n);i++){
            float d=avg(w,i);
            acc+=clamp((avg(a,i)/max(d,.1f)-.72f)*4.2f,-1.f,1.f)*sat((d-1)/7);
            if(acc>peak){peak=acc;lo=i+1;}
        }
        lo=peak<1.35f||lo<.12f*hz?0:max(0,lo-int(.26f*hz));
        float tail=0;int count=0,first=0;
        for(int i=0;i<rounded(.40f*n);i++){
            int t=n-1-i;float d=avg(w,t),c=avg(b,t)/max(d,.1f);
            if(c>.935f&&d>6){if(!count)first=i;count++;}
            if(!count&&c<.6f)tail+=d;
        }
        if(count>=max(3.f,hz*.10f)&&tail<hz*.9f)hi=min(n,n-first+int(hz*.16f));
    }
    if(sol==initial)lo=0;
    if(hi<=lo)return {0,n};
    return {lo,hi};
}
vector<float> motion(const vector<Evidence>& e,float hz,float weight,float still){
    if(weight==0)return {};
    int n=e.size();
    vector<float> a(19*n),b(19*n);
    pair_color(e.data(),n,max(1,rounded(hz*.078f)),a.data());
    pair_color(e.data(),n,max(1,rounded(hz*.038f)),b.data());
    for(int i=0;i<n;i++){
        auto v=&a[i*19];float area=0;
        for(int j=1;j<19;j++){
            float gain=.55f*v[j]+.45f*b[i*19+j];area=max(area,gain);v[j]=weight*min(gain,3.f);
        }
        v[0]=0;for(int j=1;j<19;j++)v[j]-=still*max(0.f,1.f-area*.45f);
    }
    return a;
}
}

extern "C" int fit_clip(const float* matrix,const uint8_t* tiles,const uint8_t* surface,int n,float hz,
                         float alpha,float dense,float ms,float* camera,Evidence* local){
    if(n<1||n>limit||!isfinite(hz)||hz<5||hz>125)return -1;
    vector<float> m(matrix,matrix+n*W*D),stats(n*4);
    recolor(m.data(),tiles,n,alpha);
    track_local(m.data(),n,W,hz,ms,1,camera);
    for(int i=0;i<n*14;i++)if(!isfinite(camera[i]))return -2;
    fill_n(local,n,Evidence{});
    measure_local(m.data(),n,W,camera,surface,dense,local,stats.data());
    return 0;
}
// 同一批取景重试多种平滑尺度时，只做一次重标定和逐帧姿态拟合。
// 存储区由调用者按本次解算分配，不保留跨录像状态。保留原入口兼容已发布的内核。
extern "C" int prepare_clip(float* matrix,const uint8_t* tiles,int n,float hz,float alpha,float* raw){
    if(n<1||n>limit||!isfinite(hz)||hz<5||hz>125)return -1;
    recolor(matrix,tiles,n,alpha);
    track_local(matrix,n,W,hz,0.f,1,raw);
    for(int i=0;i<n*14;i++)if(!isfinite(raw[i]))return -2;
    return 0;
}
extern "C" int smooth_clip(const float* matrix,const uint8_t* surface,const float* raw,int n,float hz,
                            float dense,float ms,float* camera,Evidence* local){
    if(n<1||n>limit||!isfinite(hz)||hz<5||hz>125)return -1;
    vector<Fit> poses(n);
    for(int i=0;i<n;i++){
        poses[i].camera.restore(raw+14*i);
        poses[i].fit=raw[14*i+13];
    }
    const auto fitted=smooth(poses,hz,ms);
    for(int i=0;i<n;i++){
        fitted[i].camera.save(camera+14*i);
        camera[14*i+13]=fitted[i].fit;
    }
    for(int i=0;i<n*14;i++)if(!isfinite(camera[i]))return -2;
    vector<float> stats(n*4);
    fill_n(local,n,Evidence{});
    measure_local(matrix,n,W,camera,surface,dense,local,stats.data());
    return 0;
}
extern "C" int orient_clip(const uint8_t* initial,const Camera* camera,const Evidence* local,
                            int n,float hz,float penalty,Evidence* world,float* summary){
    if(!valid(initial,n,hz))return -1;
    State start;copy_n(initial,54,start.begin());
    auto ids=orientation(camera,local,start,n,hz,penalty);
    const auto& a=maps();
    vector<float> mass,similarity;
    for(int t=0;t<n;t++)for(int i=0;i<54;i++)
        copy_n(local[t].v[i],6,world[t].v[a[ids[t]][i]]);
    auto [lo,hi]=window(world,n,start,hz,2);
    int lag=max(1,rounded(hz*.13f)),empty=0;
    for(int i=lo;i<hi;i++){
        mass.push_back(world[i].confidence());if(mass.back()<3)empty++;
        if(i<lo+lag)continue;
        float ab=0,aa=0,bb=0;
        for(int j=0;j<54;j++)for(int c=0;c<6;c++){
            float x=world[i].v[j][c],y=world[i-lag].v[j][c];ab+=x*y;aa+=x*x;bb+=y*y;
        }
        similarity.push_back(ab/max(1.f,sqrtf(aa*bb)));
    }
    summary[0]=quantile(std::move(similarity));summary[1]=quantile(std::move(mass));
    summary[2]=float(empty)/max(1,hi-lo);summary[3]=lo;summary[4]=hi;
    return ids[0]>=24?1:0;
}

// 仅对原有路径全部失败的普通复查使用。这里不输出动作，最后仍须由 search_clip 独立验收。
extern "C" int reconcile_clip(const uint8_t* initial,Evidence* world,int n,float hz,float* stats){
    if(!valid(initial,n,hz)||n<4)return -1;
    fill_n(stats,8,0.f);
    const int k=max(1,rounded(hz/32)),len=(n+k-1)/k;
    if(len<4)return 0;
    State s;copy_n(initial,54,s.begin());
    vector<Evidence> obs(len);
    for(int i=0;i<n;i++)for(int j=0;j<54;j++)for(int c=0;c<6;c++)
        obs[i/k].v[j][c]+=world[i].v[j][c]/k;
    // 弱化红橙在初次建轨时的区分度，防止用同一个误判证明自己。
    for(auto& row:obs)for(auto& q:row.v){
        float d=.28f*(q[1]-q[4]);q[1]-=d;q[4]+=d;
    }
    const bool fast=hz<45;
    Options options{32,hz/k,fast?2.35f:3.7f,fast?.50f:1.f,fast?.057f:.077f,1.f,.05f,.54f,1.7f,3,0};
    auto bonus=motion(obs,hz/k,.43f,.23f);
    auto paths=decode(s,final_state(),obs.data(),len,options,bonus.data(),true);
    auto a=reconcile::track(s,paths.front,len,false);
    auto b=reconcile::track(final_state(),paths.back,len,true);
    reconcile::adjust(world,n,hz,a,b,k,stats);
    return 0;
}
// 读取一个固定大小的参数数组。调用者从编译时的方案列表中挑选，不从影片或导入数据读取。
extern "C" int search_clip(const uint8_t* initial,const Evidence* e,int n,float hz,
                            const float* cfg,int* events,float* stats){
    if(!valid(initial,n,hz)||n<4)return -1;
    State s;copy_n(initial,54,s.begin());
    State target=final_state();
    float p[23];copy_n(cfg,23,p);
    int k=cfg[24]?int(cfg[24]):max(1,rounded(hz/32));
    if(k<1||k>6)return -1;
    const auto range=window(e,n,s,hz,int(cfg[23]));
    int a=range.first,b=range.second;
    int len=(b-a+k-1)/k;
    if(len<4)return 0;
    p[0]=min(p[0],float(1500000/len));p[1]=hz/k;
    if(p[0]<1||p[0]>1024||p[10]<0||p[10]>23||p[11]<0||p[11]>5)return -1;
    vector<Evidence> seq(len);
    for(int i=a;i<b;i++){
        auto& row=seq[(i-a)/k];
        for(int j=0;j<54;j++)for(int c=0;c<6;c++)row.v[j][c]+=e[i].v[j][c]/k;
    }
    auto bonus=motion(seq,p[1],cfg[25],cfg[26]);
    const float* prior=bonus.empty()?nullptr:bonus.data();
    // 后端必须产出逐帧路径。只有将相同 54 格逐步转至复原、且有足够实际可见帧才算通过。
    auto inspect=[&](const Actions& path,int method){
        if(path.empty()||int(path.size())>n+1)return 0;
        State q=s;int m=0,prev=-1;
        for(auto action:path){
            if(action.move<1||action.move>18||action.time<prev||action.time>=len)return 0;
            q=turn(q,action.move);prev=action.time;
            events[1+2*m]=a+k*action.time;events[2+2*m]=action.move;m++;
        }
        events[0]=m;
        if(q!=target)return 0;
        int start=events[1],end=events[2*m-1],good=0;
        if(end-start<(m-3)*hz/23)return 0;
        float mass=0;
        for(int t=start;t<=end;t++){
            float z=e[t].confidence();mass+=z;if(z>2)good++;
        }
        if(good<min(8,max(2,m))||good<.65f*m||mass<min(45.f,8.f*m)||mass<m*5.8f)return 0;
        stats[0]=mass/(end-start+1);stats[1]=a;stats[2]=b;stats[3]=k;
        return method;
    };
    events[0]=0;
    if(p[14]>0){
        // 关闭离线公式候选，仅允许阶段搜索提供的完整前向、相遇或短缺口路径。
        p[19]=0;
        vector<int> packed(2*(2*len+3));float scores[8]{};
        int count=guided_path(initial,seq.data(),len,p,prior,nullptr,packed.data(),scores);
        int pos=0;
        for(int i=0;i<count&&i<2;i++){
            int size=packed[pos++];if(size<0||size>len+1)return -1;
            Actions list;list.reserve(size);
            for(int j=0;j<size;j++,pos+=2)list.push_back({packed[pos],packed[pos+1]});
            int result=inspect(list,1+int(scores[i*4+1]));
            if(result)return result;
        }
    }else{
        Options o{int(p[0]),p[1],p[2],p[3],p[4],p[5],p[6],p[8],p[9],int(p[10]),int(p[11]),p[12],p[13]};
        auto r=decode(s,target,seq.data(),len,o,prior,true);
        if(r.joint>=0)return inspect(r.joined,2);
        if(int result=inspect(r.front,1))return result;
        if(!tail::pll.empty()&&r.front.size()>=11){
            auto full=r.front;
            for(auto& step:full)step.time=a+k*step.time;
            auto matched=tail::fit(s,full,e,n,hz,stats);
            if(!matched.empty()){
                // 末层可能切换了步幅，转为原视频帧做最后校验。
                stats[7]=k;k=1;a=0;len=n;
                return inspect(matched,4);
            }
        }
    }
    return 0;
}
// 只给出画面观测和打乱的相容程度。没有确凿矛盾时由上层保留“未确认”。
extern "C" int frame_match(const uint8_t* initial,const Evidence* local,int n,float* rows){
    if(!valid(initial,n,30))return -1;
    State s;copy_n(initial,54,s.begin());
    State sol=final_state();
    for(int t=0;t<n;t++){
        const auto& e=local[t];
        float mass=e.confidence(),best=0,rest=0;
        for(auto& a:maps()){best=max(best,score(e,s,a));rest=max(rest,score(e,sol,a));}
        rows[t*3]=mass;rows[t*3+1]=best/max(.001f,mass);rows[t*3+2]=rest/max(.001f,mass);
    }
    return 0;
}

// 独立的观察期核验。此处不接收目标状态，只按实际相机和高置信度格心计算本帧的局部颜色票。
extern "C" int project_grid(const float* m,const uint8_t* patches,float* votes){
    fill_n(votes,54*6,0.f);
    Frame frame;
    for(int i=0;i<W;i++)if(m[i*D]>.13f)frame.emplace_back(m+i*D);
    if(frame.size()<6)return 0;
    auto options=FitContext(frame).proposals();
    if(options.empty()||options.front().fit<6)return 0;
    const auto& cam=options.front().camera;
    Shape shape;shape.make(cam);float rank[54]{};
    int accepted=0;
    for(int i=0;i<W;i++){
        auto q=m+i*D;if(q[0]<=.55f)continue;
        int best=-1;float dist=1e9f;
        for(int j=0;j<shape.num;j++){
            int id=shape.vis[j];auto& v=shape.pt[id];
            if(v.incidence<=.10f)continue;
            float d=sq(q[1]-v.z.x)+sq(q[2]-v.z.y);
            if(d<dist){dist=d;best=id;}
        }
        if(best<0||shape.pt[best].n.dot(V(q+13))<=.78f||(q[21]>.5f)!=(best%9==4))continue;
        dist=sqrtf(dist)/cam.s;
        if(dist>=.195f)continue;
        float weight=q[0]*sat(1.1f-2.2f*dist);
        if(weight<=rank[best])continue;
        if(!rank[best])accepted++;
        rank[best]=weight;
        auto rgb=patches+i*3;float red=rgb[0],green=rgb[1],blue=rgb[2];
        auto colors=votes+6*best;
        copy_n(q+3,6,colors);
        if(colors[1]+colors[4]>.75f&&red>75){
            float hue=(green-blue)/red;
            if(hue>.18f&&green>.23f*red){colors[4]+=.92f*colors[1];colors[1]*=.08f;}
            else if(hue<-.05f&&green<.18f*red){colors[1]+=.92f*colors[4];colors[4]*=.08f;}
            else if(green>.22f*red)weight*=.40f;
        }
        for(int j=0;j<6;j++)colors[j]*=weight;
    }
    return accepted;
}
