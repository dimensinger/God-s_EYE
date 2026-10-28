#include <array>
#include <vector>
#include <unordered_map>
#include <fstream>
#include <string>
#include <iostream>
#include <cstdint>
using State=std::array<uint8_t,54>;
struct Hash { size_t operator()(State const& s)const {size_t h=1469598103934665603ULL;for(auto x:s){h^=x;h*=1099511628211ULL;}return h;} };
template<class T> void save(std::string p,std::vector<T> const& v){std::ofstream o(p,std::ios::binary);o.write((char const*)v.data(),v.size()*sizeof(T));if(!o)throw std::runtime_error("write failed");}
int main(int argc,char**argv){
 if(argc!=3)return 2;std::string dir=argv[1];int maxdepth=std::stoi(argv[2]);
 std::ifstream in(dir+"/actions.bin",std::ios::binary|std::ios::ate);auto bytes=in.tellg();if(bytes<=0||bytes%54)return 3;std::vector<State> actions((size_t)bytes/54);in.seekg(0);in.read((char*)actions.data(),bytes);if(!in)return 3;
 std::vector<State> states;std::vector<std::array<int32_t,2>> parents;std::vector<uint8_t> depths;
 std::unordered_map<State,int32_t,Hash> seen;seen.reserve(1000000);State identity;for(int i=0;i<54;++i)identity[i]=i;
 states.push_back(identity);parents.push_back({-1,-1});depths.push_back(0);seen.emplace(identity,0);
 size_t begin=0,end=1;
 for(int depth=1;depth<=maxdepth;++depth){
  for(size_t parent=begin;parent<end;++parent){State source=states[parent];for(size_t a=0;a<actions.size();++a){State next;for(int j=0;j<54;++j)next[j]=source[actions[a][j]];auto result=seen.emplace(next,(int32_t)states.size());if(result.second){states.push_back(next);parents.push_back({(int32_t)parent,(int32_t)a});depths.push_back((uint8_t)depth);}}}
  begin=end;end=states.size();std::cout<<"depth "<<depth<<" total "<<end<<std::endl;
 }
 save(dir+"/states.bin",states);save(dir+"/parents.bin",parents);save(dir+"/depths.bin",depths);
}
