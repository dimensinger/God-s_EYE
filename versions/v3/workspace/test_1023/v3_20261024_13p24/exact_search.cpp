#include <cstdint>
extern "C" void bounded(const uint8_t* colors,const uint8_t* states,const int64_t* rows,const int64_t* turns,const int64_t* vis,const uint8_t* targets,const int64_t* counts,const double* costs,int64_t n,int64_t alternatives,double score,double action_cost,double cap,int64_t* result) {
 for(int64_t i=0;i<n;++i) {
  int64_t row=rows[i]; double action=action_cost*turns[row];
  if(score+action>cap)continue;
  int64_t best=55;
  for(int64_t a=0;a<alternatives;++a) {
   int64_t mismatches=0;bool rejected=false;
   for(int64_t j=0;j<counts[a];++j) {
    int64_t k=vis[a*54+j];
    if(colors[states[row*54+k]]!=targets[a*54+j]) {
     ++mismatches;
     if((score+costs[mismatches])+action>cap){rejected=true;break;}
     if(mismatches>=best)break;
    }
   }
   if(!rejected && mismatches<best)best=mismatches;
  }
  if(best<55)result[i]=best;
 }
}
