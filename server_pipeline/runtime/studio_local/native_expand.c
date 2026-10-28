#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <omp.h>

typedef struct {double score,loss; int64_t turns,parent,row,mm; uint8_t colors[54];} Entry;
typedef struct {Entry *e; int *heap,*pos,*hash; int n,k,hs,deleted;} Pool;
static uint64_t hashkey(const uint8_t *s){uint64_t h=1469598103934665603ULL;for(int j=0;j<54;j++){h^=s[j];h*=1099511628211ULL;}return h;}
static int greater(const Entry *a,const Entry *b){if(a->score!=b->score)return a->score>b->score;if(a->turns!=b->turns)return a->turns>b->turns;if(a->parent!=b->parent)return a->parent>b->parent;return a->row>b->row;}
static void swap(Pool *p,int a,int b){int x=p->heap[a];p->heap[a]=p->heap[b];p->heap[b]=x;p->pos[p->heap[a]]=a;p->pos[x]=b;}
static void down(Pool *p,int a){for(;;){int b=2*a+1;if(b>=p->n)return;if(b+1<p->n&&greater(&p->e[p->heap[b+1]],&p->e[p->heap[b]]))b++;if(!greater(&p->e[p->heap[b]],&p->e[p->heap[a]]))return;swap(p,a,b);a=b;}}
static int lookup(Pool *p,const uint8_t *s,int *bucket){int j=hashkey(s)&(p->hs-1),first=-1;for(int c=0;c<p->hs;c++,j=(j+1)&(p->hs-1)){int v=p->hash[j];if(v==-1){*bucket=first<0?j:first;return -1;}if(v==-2){if(first<0)first=j;}else if(!memcmp(s,p->e[v].colors,54)){*bucket=j;return v;}}*bucket=first;return -1;}
static void rehash(Pool *p){for(int j=0;j<p->hs;j++)p->hash[j]=-1;p->deleted=0;for(int i=0;i<p->n;i++){int b;lookup(p,p->e[i].colors,&b);p->hash[b]=i;}}
static void add(Pool *p,const Entry *e){int bucket,old=lookup(p,e->colors,&bucket);if(old>=0){if(!greater(&p->e[old],e))return;p->e[old]=*e;down(p,p->pos[old]);return;}int i;
 if(p->n<p->k){i=p->n++;p->e[i]=*e;p->heap[i]=i;p->pos[i]=i;if(p->hash[bucket]==-2)p->deleted--;p->hash[bucket]=i;int a=i;while(a&&greater(&p->e[p->heap[a]],&p->e[p->heap[(a-1)/2]])){swap(p,a,(a-1)/2);a=(a-1)/2;}}
 else {i=p->heap[0];int b;lookup(p,p->e[i].colors,&b);p->hash[b]=-2;p->deleted++;p->e[i]=*e;if(p->hash[bucket]==-2)p->deleted--;p->hash[bucket]=i;down(p,0);if(p->deleted>p->k)rehash(p);}
}

// Each worker retains exact top-K distinct states. Their union contains the
// global top-K: a discarded local state already has K distinct states ahead.
int expand(const uint8_t *colors,const double *scores,const int64_t *lengths,
 const uint8_t *states,const int64_t *rows,const int64_t *turns,
 const int64_t *vis,const uint8_t *targets,const int64_t *counts,const double *costs,
 int64_t parents,int64_t n,int64_t alternatives,int k,int threads,double action_cost,
 uint8_t *out_colors,double *out_scores,double *out_loss,int64_t *out_turns,
 int64_t *out_parent,int64_t *out_row,int64_t *out_mm,int64_t *out_counts){
 int failed=0;int64_t maxturn=0;for(int64_t j=0;j<n;j++)if(turns[rows[j]]>maxturn)maxturn=turns[rows[j]];
 #pragma omp parallel for schedule(static) num_threads(threads) reduction(|:failed)
 for(int tid=0;tid<threads;tid++){
  Pool p={0};p.k=k;p.hs=1;while(p.hs<8*k)p.hs*=2;
  p.e=malloc(k*sizeof(Entry));p.heap=malloc(k*sizeof(int));p.pos=malloc(k*sizeof(int));p.hash=malloc(p.hs*sizeof(int));
  if(!p.e||!p.heap||!p.pos||!p.hash){failed=1;goto cleanup;}for(int j=0;j<p.hs;j++)p.hash[j]=-1;
  for(int64_t parent=tid;parent<parents;parent+=threads){double score=scores[parent];const uint8_t *color=colors+parent*54;
   for(int64_t j=0;j<n;j++){
    int64_t row=rows[j];double action=action_cost*turns[row];double cap=p.n==k?p.e[p.heap[0]].score:INFINITY;
    if(isfinite(cap))cap+=8*DBL_EPSILON*(fabs(cap)+fabs(score)+fabs(action_cost)*maxturn+1);
    if(score+action>cap)continue;
    int64_t best=55;
    for(int64_t a=0;a<alternatives;a++){int64_t mm=0;int rejected=0;
     for(int64_t l=0;l<counts[a];l++){int64_t v=vis[a*54+l];if(color[states[row*54+v]]!=targets[a*54+l]){mm++;if((score+costs[mm])+action>cap){rejected=1;break;}if(mm>=best)break;}}
     if(!rejected&&mm<best)best=mm;
    }
    if(best==55)continue;
    Entry e;e.score=(score+costs[best])+action;e.loss=costs[best];e.turns=lengths[parent]+turns[row];e.parent=parent;e.row=row;e.mm=best;
    if(p.n==k&&!greater(&p.e[p.heap[0]],&e))continue;
    for(int a=0;a<54;a++)e.colors[a]=color[states[row*54+a]];add(&p,&e);
   }
  }
  out_counts[tid]=p.n;
  for(int i=0;i<p.n;i++){int64_t j=(int64_t)tid*k+i;Entry *e=&p.e[i];memcpy(out_colors+j*54,e->colors,54);out_scores[j]=e->score;out_loss[j]=e->loss;out_turns[j]=e->turns;out_parent[j]=e->parent;out_row[j]=e->row;out_mm[j]=e->mm;}
  cleanup:free(p.e);free(p.heap);free(p.pos);free(p.hash);
 }
 return failed;
}
