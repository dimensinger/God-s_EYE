// 普通模式仍使用原来的入口。盲拧单独编译 28 种动作的解码器。
#include "engine.cpp"
namespace blind {
constexpr int N=28;
using Table=array<State,N>;
const Table& permutations(){
    static const Table q=[](){
        Table a{};
        for(int i=0;i<19;i++)copy_n(perm[i],54,a[i].begin());
        // 与中心色绑定的坐标下 M = R L'，E = U D'，S = B F'。
        // 两外层的合成只用于构造精确置换，搜索一次走完整个中层。
        int pos[]={1,0,5},neg[]={4,3,2};
        for(int i=0;i<3;i++)for(int k=0;k<3;k++){
            const auto &u=a[1+pos[i]*3+k],&v=a[3+neg[i]*3-k];
            for(int c=0;c<54;c++)a[19+3*i+k][c]=u[v[c]];
        }
        return a;
    }();
    return q;
}
inline State spin(const State& s,int m){
    const auto& p=permutations()[m];
    State dst;for(int i=0;i<54;i++)dst[i]=s[p[i]];return dst;
}
inline int axisOf(int m){return m<19?axis(m):m<22?1:m<25?0:2;}
inline int jumpMove(int from,int to){
    if(from==to)return 0;
    // 新相机轴上的六个中心分别来自上一帧的哪一面。
    constexpr int src[3][6]={{5,1,0,2,4,3},{0,2,4,3,5,1},{4,0,2,1,3,5}};
    const auto& old=maps()[from];const auto& next=maps()[to];
    for(int j=0;j<3;j++)for(int power=1;power<=3;power++){
        bool ok=true;
        for(int i=4;i<54;i+=9){
            int c=old[i]/9;
            for(int k=0;k<power;k++)c=src[j][c];
            if(c!=next[i]/9){ok=false;break;}
        }
        if(ok)return 18+3*j+power;
    }
    return -1;
}
struct Obs{
    struct Tile{float penalty[6];int i;};
    Tile visible[48];
    int count=0,charts=0;
    float mass=0,prior[9]{};
    Alternative alts[23];
    Obs(const Evidence& e,int alt,float cost){
        float correct=0;
        for(int i=0;i<54;i++){
            if(i%9==4){correct+=e.v[i][i/9];continue;}
            float w=*max_element(e.v[i],e.v[i]+6);
            if(w<.035f)continue;
            auto& cell=visible[count++];cell.i=i;
            for(int c=0;c<6;c++)cell.penalty[c]=w-e.v[i][c];
            mass+=w;
        }
        // 中心被手遮挡时保留少量竞争坐标系，但须支付转向和中心色不符的代价。
        if(alt)for(int k=0;k<24;k++){
            float hit=0;int moved=0,opposed=0;
            for(int i=4;i<54;i+=9){
                int j=views[k][i];
                moved+=j!=i;opposed+=abs(j-i)==27;
                hit+=e.v[i][j/9];
            }
            if(!moved)continue;
            float base=cost*(opposed?1.8f:moved==4?1.f:1.6f);
            alts[charts++]={max(.08f,base+1.85f*(correct-hit)),uint8_t(k)};
        }
        sort(alts,alts+charts);charts=min(alt,charts);
    }
    float loss(const State& s,int m=0)const{
        const auto& p=permutations()[m];
        float l=0;
        for(int j=0;j<count;j++){const auto& a=visible[j];l+=a.penalty[s[p[a.i]]];}
        for(int v=0;v<charts;v++){
            float alt=alts[v].penalty;
            if(alt>=l)break;
            const auto& tr=views[alts[v].id];
            for(int j=0;j<count;j++){
                const auto& a=visible[j];
                alt+=a.penalty[s[p[tr[a.i]]]];
                if(alt>=l)break;
            }
            l=min(l,alt);
        }
        return l;
    }
    float error(const State& s,int m=0)const{
        const float l=loss(s,m);
        return l/(1.f+.089f*l);
    }
};
struct Run{
    int width;
    float hz,cost,look,half,scost;
    vector<int> table;
    vector<Proposal> pool;
    const vector<Obs>& obs;
    Run(int w,float h,int config,const vector<Obs>& o):width(w),hz(h),obs(o){
        int n=32;while(n<width*3)n*=2;
        table.resize(n);pool.reserve(N*width);
        cost=config==0?3.6f:config==1?2.28f:4.75f;
        half=config==0?.78f:config==1?.5f:.96f;
        look=config==0?.98f:config==1?.58f:1.37f;
        scost=config==1?.26f:.48f;
    }
    float penalty(int m,int t,const BeamNode& prev)const{
        if(!m)return 0;
        float z=cost+(m%3==2?half:0);
        if(m>=19)z+=scost-min(cost*.52f,obs[t].prior[m-19]);
        if(prev.last){
            float gap=abs(t-prev.time)/max(.1f,.076f*hz);
            if(face(m)==face(prev.last))z+=cost*max(0.f,1.07f-.35f*gap);
            else if(axisOf(m)!=axisOf(prev.last))z+=cost*1.18f*sq(max(0.f,1.f-gap));
        }
        return z;
    }
    void advance(const Layer& prev,Layer& out,int t,int dir){
        int T=obs.size(),time=t+(dir<0),peek=t+dir;
        const auto& now=obs[t];
        auto later=peek<0||peek>=T?nullptr:&obs[peek];
        pool.clear();
        for(int k=0;k<int(prev.size());k++){
            const auto& node=prev[k];
            for(int m=0;m<N;m++){
                if(m&&(time>=T||(now.mass<.4f&&(!later||later->mass<.4f))))break;
                const float value=node.cost+penalty(dir<0?inv(m):m,time,node)+now.error(node.state,m);
                const float rank=value+(later?look*later->error(node.state,m):0);
                pool.push_back({rank,value,k,m});
            }
        }
        out.clear();out.reserve(width);
        auto begin=pool.begin(),end=pool.end();
        int limit=min(int(pool.size()),2*width+6);
        if(limit<int(pool.size()))nth_element(begin,begin+limit,end);
        sort(begin,begin+limit);fill(table.begin(),table.end(),-1);
        int mask=int(table.size())-1;
        for(int k=0;k<int(pool.size())&&int(out.size())<width;k++){
            if(k==limit)sort(begin+limit,end);
            const auto& c=pool[k];const auto& p=prev[c.parent];
            const State s=c.move?spin(p.state,c.move):p.state;
            int slot=hash_state(s)&mask;
            while(table[slot]>=0&&s!=out[table[slot]].state)slot=(slot+1)&mask;
            if(table[slot]>=0)continue;
            table[slot]=out.size();
            out.push_back({s,uint8_t(c.move),uint8_t(c.move?c.move:p.last),c.parent,c.move?time:p.time,c.cost});
        }
    }
    Actions trace(const vector<Layer>& tree,int t,int at,int dir){
        Actions path;
        while(t>=0&&t<int(tree.size())){
            const auto& p=tree[t][at];
            if(p.move)path.push_back({t+(dir<0),dir<0?inv(p.move):p.move});
            at=p.parent;t-=dir;
        }
        if(dir>0)reverse(path.begin(),path.end());
        return path;
    }
    Actions decodePath(const State& start,bool completed,int& mode){
        int T=obs.size();
        vector<Layer> fwd(T);auto seed=root(start);
        for(int t=0;t<T;t++)advance(t?fwd[t-1]:seed,fwd[t],t,1);
        // 未复原分支到这里即停止。没有复原态种子，没有反向路径或末层手法补齐。
        mode=1;
        if(!completed)return trace(fwd,T-1,0,1);
        const auto goal=final_state();
        if(fwd.back()[0].state==goal)return trace(fwd,T-1,0,1);
        vector<Layer> back(T);auto last=root(goal);
        float best=1e30f;int joint=-1,l=-1,r=-1,mask=table.size()-1;
        for(int t=T-1;t>=0;t--){
            advance(t+1<T?back[t+1]:last,back[t],t,-1);
            fill(table.begin(),table.end(),-1);
            const auto& a=fwd[t];const auto& b=back[t];
            for(int j=0;j<int(a.size());j++){
                int h=hash_state(a[j].state)&mask;
                while(table[h]>=0)h=(h+1)&mask;
                table[h]=j;
            }
            for(int j=0;j<int(b.size());j++){
                int h=hash_state(b[j].state)&mask;
                while(table[h]>=0&&a[table[h]].state!=b[j].state)h=(h+1)&mask;
                if(table[h]<0)continue;
                int i=table[h];
                float total=a[i].cost+b[j].cost-obs[t].error(b[j].state);
                if(a[i].last&&b[j].last)total+=penalty(inv(b[j].last),b[j].time,a[i])-penalty(inv(b[j].last),b[j].time,last[0]);
                if(total<best){best=total;joint=t;l=i;r=j;}
            }
        }
        if(joint<0){mode=0;return {};}
        auto full=trace(fwd,joint,l,1),tail=trace(back,joint,r,-1);
        full.insert(full.end(),tail.begin(),tail.end());mode=2;
        return full;
    }
};
// 记忆阶段的魔方会整体换向。只按初态的持续吻合度跳过静态前缀，不通过终态倒推起点。
int memoEnd(const vector<Evidence>& world,const State& init,float hz){
    int anchor=-1,seen=0,miss=0,minKeep=max(3,rounded(.15f*hz));
    for(int t=0;t<int(world.size());t++){
        const auto& e=world[t];const float mass=e.confidence();
        if(mass<5.f)continue;
        float match=compat(e,init)/mass;
        if(match>.805f){
            if(miss>minKeep&&seen>=minKeep)break;
            seen++;miss=0;anchor=t;
        }else if(match<.69f)miss++;
        if(miss>minKeep&&seen>=minKeep)break;
        if(t>hz*1.2f&&miss>minKeep*3&&seen<minKeep)return 0;
    }
    return seen>=minKeep?max(0,anchor-max(4,rounded(.25f*hz))):0;
}
}
// 返回 0 表示没有可核验的完整路径，1 为前向，2 为双向。输出 actions 与逐帧局部支持度。
extern "C" int blind_search(const uint8_t *initial,const Camera* cam,const Evidence* local,
  int n,float hz,int completed,int profile,int* events,float* stat,float* support){
    using namespace blind;
    if(!valid(initial,n,hz)||n<4||profile<0||profile>2)return -1;
    State s;copy_n(initial,54,s.begin());events[0]=0;
    float orientCost=profile==1?1.45f:profile==2?4.f:2.6f;
    auto ids=orientation(cam,local,s,n,hz,orientCost);
    vector<Evidence> world(n);
    for(int i=0;i<n;i++)for(int j=0;j<54;j++)
        copy_n(local[i].v[j],6,world[i].v[maps()[ids[i]][j]]);
    int lo=memoEnd(world,s,hz),k=max(1,rounded(hz/(profile==1?45.f:33.f)));
    if(n-lo<4)return 0;
    const int T=(n-lo+k-1)/k;
    vector<Obs> obs;obs.reserve(T);
    for(int i=lo;i<n;i+=k){
        Evidence e{};const int step=min(k,n-i);
        for(int j=0;j<step;j++)for(int a=0;a<54;a++)for(int b=0;b<6;b++)
            e.v[a][b]+=world[i+j].v[a][b]/step;
        obs.emplace_back(e,profile==1?5:3,profile==1?.46f:.68f);
    }
    for(int i=max(lo,1);i<n;i++)if(ids[i]!=ids[i-1]){
        int m=jumpMove(ids[i-1],ids[i]);if(m<19)continue;
        const int p=(i-lo)/k;
        for(int t=max(0,p-2);t<=min(T-1,p+2);t++)
            obs[t].prior[m-19]=max(obs[t].prior[m-19],1.7f-.42f*abs(t-p));
    }
    int width=min(profile==0?64:profile==1?136:104,480000/T);
    Run search(width,hz/k,profile,obs);
    int mode=0;auto path=search.decodePath(s,completed!=0,mode);
    if(path.empty())return 0;
    int pos=0,good=0,unseen=0,worst=0;
    double mass=0,bad=0;
    for(int t=0;t<T;t++){
        if(pos<int(path.size())&&path[pos].time==t){
            auto a=path[pos];
            if(a.move<1||a.move>=N)return -2;
            s=spin(s,a.move);
            events[2*pos+1]=lo+k*t;events[2*pos+2]=a.move;
            pos++;
        }
        float loss=obs[t].loss(s),weight=obs[t].mass;
        if(weight>=3.f){good++;unseen=0;}else worst=max(worst,++unseen);
        mass+=weight;bad+=loss;
        for(int j=lo+t*k;j<min(n,lo+(t+1)*k);j++){
            support[2*j]=weight;support[2*j+1]=loss;
        }
    }
    if(pos!=int(path.size())||(completed&&s!=final_state()))return 0;
    events[0]=pos;
    stat[0]=float(1-bad/max(.001,mass));stat[1]=lo;stat[2]=k;stat[3]=worst*k;
    stat[4]=ids.front()>=24;stat[5]=good;stat[6]=T;stat[7]=width;
    if(good<min(5,max(2,pos))||mass<5.f*pos)return 0;
    if(path.back().time-path.front().time<(pos-3)*(hz/k)/26)return 0;
    return mode;
}
