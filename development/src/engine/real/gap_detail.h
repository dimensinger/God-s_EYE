// 已在 real 命名空间内。位姿跟踪空洞两侧仍有颜色读数时，以出口证据允许一次多动作展开。
// 不以魔方复原为目标。当前搜索的另一个端点不可见。
struct Jump {
    int anchor,parent;
    Actions steps;
};
struct JumpCandidate {
    array<uint8_t,5> m{};
    int parent=0,length=0;float cost=0;
    bool operator<(const JumpCandidate& q)const{
        if(cost!=q.cost)return cost<q.cost;
        if(parent!=q.parent)return parent<q.parent;
        return m<q.m;
    }
};
struct GapSearch {
    const vector<Signal>& obs;
    const Evidence* ev;
    const Options& opt;
    const float* bonus;
    vector<Jump> log;
    vector<JumpCandidate> pile;
    struct Item { BeamNode node;float rank;int jump; };
    vector<Item> entries;
    vector<Jump> cache;
    GapSearch(const vector<Signal>& rows,const Evidence* data,const Options& o,const float* b):
        obs(rows),ev(data),opt(o),bonus(b){}
    void branch(const State& s,int depth,const Signal& target,JumpCandidate& q,float prior,int keep){
        if(q.length){
            float last=q.cost;
            q.cost=last+target.error(s);
            if(int(pile.size())<keep){
                pile.push_back(q);push_heap(pile.begin(),pile.end());
            }else if(q<pile.front()){
                pop_heap(pile.begin(),pile.end());pile.back()=q;push_heap(pile.begin(),pile.end());
            }
            q.cost=last;
        }
        if(!depth)return;
        int prev=q.length?q.m[q.length-1]:0;
        float c=q.cost;
        for(int m=1;m<19;m++){
            if(prev&&(face(prev)==face(m)||(axis(prev)==axis(m)&&face(prev)>face(m))))continue;
            q.cost=c+prior*(m%3==2?1.22f:1.f);
            q.m[q.length++]=m;
            branch(turn(s,m),depth-1,target,q,prior,keep);
            q.m[--q.length]=0;
        }
        q.cost=c;
    }
    bool available(int t)const{return t>=0&&t<int(obs.size());}
    void augment(vector<Layer>& beam,int t,int dir){
        if(!opt.jump||obs[t].mass<opt.exit||!available(t+dir)||!available(t-dir))return;
        int before=t-dir;
        if(obs[before].mass>=opt.exit||obs[t+dir].mass<opt.exit*.56f)return;
        int q=before,drop=0,span=0;
        while(available(q)&&obs[q].mass<opt.exit){
            drop+=obs[q].mass<opt.exit*.55f;
            span++;q-=dir;
        }
        if(!available(q)||span<2||drop<1||span>min(120.f,opt.fps*1.4f))return;
        if(available(q-dir)&&obs[q].mass<opt.exit*1.36f&&obs[q-dir].mass>=opt.exit)q-=dir;
        int length=abs(t-q);
        int depth=min({length,opt.jump,max(2,int(1.34+length*11.5f/opt.fps))});
        if(depth<2)return;
        // 过长遮挡只在最可信的入口展开第五步，避免无证据的任意转动。
        Evidence sum{};float den=0;
        for(int d=0;d<=4;d++){
            int u=t+d*dir;if(!available(u))break;
            float w=expf(-.50f*d);
            for(int i=0;i<54;i++)for(int k=0;k<6;k++)sum.v[i][k]+=w*ev[u].v[i][k];
            den+=w;
        }
        Signal target(sum,0,opt.variant*den,min(opt.variants,2),1.25f);
        auto& start=beam[q];auto& dest=beam[t];
        pile.clear();entries.clear();cache.clear();
        int keep=clamp(opt.width*5,128,1400);
        for(int j=0;j<min(14,int(start.size()));j++){
            int n=depth;
            if(j>=1)n=min(n,4);
            if(j>=3)n=min(n,3);
            if(j>=7)n=min(n,2);
            if(start[j].cost>start[0].cost+7.f)continue;
            JumpCandidate item{};item.parent=j;
            item.cost=(start[j].cost-start[0].cost)*.60f;
            branch(start[j].state,n,target,item,.43f*opt.cost,keep);
        }
        float horizon=1.24f+.7f*opt.look;
        auto rank=[&](const BeamNode& n){return n.cost+(target.error(n.state)-obs[t].error(n.state))*horizon;};
        for(auto& b:dest)entries.push_back({b,rank(b),-1});
        for(auto& a:pile){
            const auto& p=start[a.parent];int count=a.length;
            State st[6];st[0]=p.state;
            for(int j=1;j<=count;j++)st[j]=turn(st[j-1],a.m[j-1]);
            // 在整个缺口里给每个动作分配一帧，双向时间映射一致。保留低质量帧的实际代价。
            float dp[6]={0,1e7,1e7,1e7,1e7,1e7};
            uint8_t step[128][6]={};
            for(int j=1;j<=length;j++){
                int u=q+dir*j;
                const float* b=bonus?bonus+19*(u+(dir<0)):nullptr;
                for(int x=min(j,count);x>=0;--x){
                    float v=dp[x];
                    if(x>0){
                        int move=a.m[x-1];
                        float cost=opt.jumpCost*(opt.cost+(move%3==2?opt.double_cost:0.f));
                        if(b)cost-=.6f*b[dir>0?move:inv(move)];
                        float value=dp[x-1]+cost+.07f*sq(x-float(j)*count/length);
                        if(value<v){step[j][x]=1;v=value;}
                    }
                    dp[x]=v+obs[u].error(st[x]);
                }
            }
            Jump part{q,a.parent,{}};
            int x=count;
            for(int j=length;j>=1&&x;j--)if(step[j][x]){
                int u=q+dir*j,m=a.m[x-1];
                part.steps.push_back({u+(dir<0),dir>0?m:inv(m)});x--;
            }
            if(x||part.steps.empty())continue;
            int last=part.steps.front().time;
            BeamNode b{st[count],0,a.m[count-1],0,last,p.cost+dp[count]};
            entries.push_back({b,rank(b),int(cache.size())});
            cache.push_back(std::move(part));
        }
        stable_sort(entries.begin(),entries.end(),[](auto& a,auto& b){return a.rank<b.rank;});
        dest.clear();
        for(auto& a:entries){
            bool seen=false;
            for(auto& b:dest)if(a.node.state==b.state){seen=true;break;}
            if(seen)continue;
            if(a.jump>=0){log.push_back(std::move(cache[a.jump]));a.node.parent=-1-int(log.size());}
            dest.push_back(a.node);
            if(int(dest.size())>=opt.width)break;
        }
    }
    Actions trace(const vector<Layer>& beams,int t,int j,int dir)const{
        Actions result;
        while(available(t)){
            auto& p=beams[t][j];
            if(p.parent<=-2){
                auto& z=log[-p.parent-2];
                result.insert(result.end(),z.steps.begin(),z.steps.end());
                j=z.parent;t=z.anchor;
            }else{
                if(p.move)result.push_back({t+(dir<0),dir>0?p.move:inv(p.move)});
                j=p.parent;t-=dir;
            }
        }
        if(dir>0)reverse(result.begin(),result.end());
        return result;
    }
};
