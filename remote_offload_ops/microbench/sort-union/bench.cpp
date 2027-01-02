#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>
#include <pthread.h>
#include <string>
#include <sstream>
#include <stdexcept>
#ifdef __linux__
#include <sched.h>
#endif
#include "hwy/targets.h"
#include "hwy/contrib/sort/vqsort.h"

constexpr int B=32,Q=4,K=2048,N=Q*K,T=16;
using Clock=std::chrono::steady_clock;
std::vector<int> numbers(const std::string& s) {
  std::vector<int> out;std::istringstream stream(s);std::string value;
  while(std::getline(stream,value,','))out.push_back(std::stoi(value));
  return out;
}
void bind_cpu(int worker,const std::vector<int>& cpus) {
#ifdef __linux__
  if(cpus.empty())return;
  int cpu=cpus.at(worker);cpu_set_t mask;CPU_ZERO(&mask);
  if(cpu<0 || cpu>=CPU_SETSIZE)throw std::runtime_error("CPU编号超出CPU_SETSIZE");
  CPU_SET(cpu,&mask);
  int rc=pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask);
  cpu_set_t actual;CPU_ZERO(&actual);
  int get=pthread_getaffinity_np(pthread_self(),sizeof(actual),&actual);
  if(rc || get || CPU_COUNT(&actual)!=1 || !CPU_ISSET(cpu,&actual)) {
    fprintf(stderr,"AFFINITY_FAILED worker=%d cpu=%d set_rc=%d get_rc=%d\n",worker,cpu,rc,get);
    std::abort();
  }
  fprintf(stderr,"AFFINITY worker=%d cpu=%d observed=%d verified=1\n",worker,cpu,sched_getcpu());
#else
  (void)worker;
  if(!cpus.empty())throw std::runtime_error("逐线程绑核只支持Linux");
#endif
}
void pause_cpu() {
#if defined(__aarch64__)
  __asm__ volatile("yield");
#elif defined(__x86_64__)
  __asm__ volatile("pause");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}
void qos() {
#ifdef __APPLE__
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE,0);
#endif
}
struct Input { std::array<int32_t,N> topk;std::vector<int32_t> expected; };
struct Data {
  int cap,u;
  std::array<Input,T*B> inputs;
  Data(int c,int unionCount):cap(c),u(unionCount) {
    std::mt19937 rng(42+u), shuffleRng(20260918);
    for(auto& in:inputs) {
      auto& ids=in.expected;
      // 均匀抽取不同token；输入生成不计时。
      while(int(ids.size())<u) {
        while(int(ids.size())<u)ids.push_back(int32_t(rng()&unsigned(cap-1)));
        std::sort(ids.begin(),ids.end());ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
      }
      auto shuffled=ids;std::shuffle(shuffled.begin(),shuffled.end(),rng);
      for(int q=0;q<Q;++q) {
        auto* row=in.topk.data()+q*K;
        for(int k=0;k<K;++k)row[k]=shuffled[(q*u/Q+k)%u];
        std::sort(row,row+K);
        std::shuffle(row,row+K,shuffleRng);
      }
    }
  }
};
struct alignas(128) Scratch {
  std::array<int32_t,N> out,tmp,pairs,input;
  std::array<uint32_t,2048> hist;
  std::vector<uint64_t> bitmap;
  int count=0;
};
int merge(const int32_t* a,int na,const int32_t* b,int nb,int32_t* out) {
  int i=0,j=0,n=0;
  while(i<na && j<nb) {
    int x=a[i],y=b[j],v=std::min(x,y);
    out[n++]=v;i+=x==v;j+=y==v;
  }
  while(i<na)out[n++]=a[i++];
  while(j<nb)out[n++]=b[j++];
  return n;
}
void fourway(const int32_t* a,Scratch& s) {
  unsigned p0=0,p1=0,p2=0,p3=0;int n=0;
  int h0=a[0],h1=a[K],h2=a[2*K],h3=a[3*K];
  while(p0<K || p1<K || p2<K || p3<K) {
    int v=std::min(std::min(h0,h1),std::min(h2,h3));s.out[n++]=v;
    if(h0==v)h0=++p0<K?a[p0]:INT_MAX;
    if(h1==v)h1=++p1<K?a[K+p1]:INT_MAX;
    if(h2==v)h2=++p2<K?a[2*K+p2]:INT_MAX;
    if(h3==v)h3=++p3<K?a[3*K+p3]:INT_MAX;
  }
  s.count=n;
}
void radix(const int32_t* in,int cap,int passes,Scratch& s) {
  // 第一轮直接读取输入，后续轮次交替使用预分配buffer。
  const int32_t* src=in;int32_t* dst=s.tmp.data();
  int bits=32-__builtin_clz(unsigned(cap-1));
  int width=(bits+passes-1)/passes;
  for(int shift=0;shift<bits;shift+=width) {
    unsigned buckets=1u<<std::min(width,bits-shift),mask=buckets-1;
    auto* h=s.hist.data();std::fill(h,h+buckets,0u);
    for(int i=0;i<N;++i)++h[(uint32_t(src[i])>>shift)&mask];
    unsigned pos=0;
    for(unsigned b=0;b<buckets;++b) { unsigned count=h[b];h[b]=pos;pos+=count; }
    for(int i=0;i<N;++i)dst[h[(uint32_t(src[i])>>shift)&mask]++]=src[i];
    src=dst;dst=dst==s.tmp.data()?s.pairs.data():s.tmp.data();
  }
  int n=0,last=-1;
  // 无分支去重：重复值覆盖尚未提交的输出位置。
  for(int i=0;i<N;++i) { int v=src[i];s.out[n]=v;n+=v!=last;last=v; }
  s.count=n;
}
const char* names[]={"std_rows_pairwise","std_rows_fourway","radix2_union","radix3_union","bitmap_union","vq_rows_pairwise","std_flat_union","vq_flat_union"};
void compute(int alg,const Input& in,int cap,Scratch& s) {
  const auto* a=in.topk.data();
  if(alg==6 || alg==7) {
    std::copy(a,a+N,s.out.begin());
    if(alg==6)std::sort(s.out.begin(),s.out.end());
    else hwy::VQSort(s.out.data(),N,hwy::SortAscending());
    int n=0,last=-1;
    for(int i=0;i<N;++i) { int v=s.out[i];s.out[n]=v;n+=v!=last;last=v; }
    s.count=n;return;
  }
  if(alg==0 || alg==1 || alg==5) {
    std::copy(a,a+N,s.input.begin());a=s.input.data();
    for(int q=0;q<Q;++q) {
      auto* row=s.input.data()+q*K;
      if(alg==5)hwy::VQSort(row,K,hwy::SortAscending());
      else std::sort(row,row+K);
    }
    if(alg==5)alg=0;
  }
  if(alg==0) {
    int n0=merge(a,K,a+K,K,s.pairs.data());
    int n1=merge(a+2*K,K,a+3*K,K,s.pairs.data()+2*K);
    s.count=merge(s.pairs.data(),n0,s.pairs.data()+2*K,n1,s.out.data());
  } else if(alg==1)fourway(a,s);
  else if(alg==2 || alg==3)radix(a,cap,alg==2?2:3,s);
  else {
    // 只输出union，不保留query归属，因此只需一张bitmap。
    std::fill(s.bitmap.begin(),s.bitmap.end(),uint64_t(0));
    for(int q=0;q<Q;++q) {
      int k=0;
      while(k<K) {
        unsigned w=unsigned(a[q*K+k])/64;uint64_t m=0;
        do { m|=uint64_t(1)<<(unsigned(a[q*K+k])%64);++k; }
        while(k<K && unsigned(a[q*K+k])/64==w);
        s.bitmap[w]|=m;
      }
    }
    int n=0;
    for(unsigned w=0;w<s.bitmap.size();++w) {
      uint64_t m=s.bitmap[w];
      while(m) { s.out[n++]=int32_t(w*64+__builtin_ctzll(m));m&=m-1; }
    }
    s.count=n;
  }
}
struct alignas(128) Done { std::atomic<uint64_t> epoch{0}; };
struct Pool {
  const Data& data;int workers,alg=0,trace=0;
  bool evictJob=false;
  std::vector<uint64_t> eviction;
  std::atomic<uint64_t> epoch{0};std::atomic<bool> stop{false};
  std::array<Done,32> done;std::array<Scratch,B> scratch;std::vector<std::thread> threads;
  void work(int id) {
    if(evictJob) {
      // 每64B做一次有副作用的读改写；不依赖用户态cache维护指令。
      size_t lines=eviction.size()/8;
      size_t begin=lines*size_t(id)/workers,end=lines*size_t(id+1)/workers;
      volatile uint64_t* p=eviction.data();
      for(size_t line=begin;line<end;++line)p[line*8]=p[line*8]+1;
    } else {
      for(int r=id;r<B;r+=workers)compute(alg,data.inputs[trace*B+r],data.cap,scratch[r]);
    }
  }
  Pool(const Data& d,int w,size_t evictBytes,const std::vector<int>& cpus):data(d),workers(w),eviction(evictBytes/8) {
    for(auto& s:scratch)s.bitmap.resize(size_t(data.cap)/64);
    for(int id=1;id<w;++id)threads.emplace_back([this,id,cpus] {
      qos();bind_cpu(id,cpus);uint64_t seen=0;
      while(!stop.load(std::memory_order_relaxed)) {
        auto e=epoch.load(std::memory_order_acquire);
        if(e==seen) { pause_cpu();continue; }
        work(id);seen=e;done[id].epoch.store(e,std::memory_order_release);
      }
    });
  }
  void run(int a,int t,bool evict=false) {
    alg=a;trace=t;evictJob=evict;auto e=epoch.load(std::memory_order_relaxed)+1;
    epoch.store(e,std::memory_order_release);work(0);
    for(int id=1;id<workers;++id)
      while(done[id].epoch.load(std::memory_order_acquire)!=e)pause_cpu();
  }
  ~Pool() { stop.store(true);for(auto& t:threads)t.join(); }
};
int main(int argc,char** argv) {
  // 参数由run.py校验：workers,warmup,iterations,evictMiB,cpus,capacities,unions,simd。
  if(argc!=9) { fprintf(stderr,"请通过 microbench/sort-union/run.py 运行\n");return 2; }
  qos();int workers=std::stoi(argv[1]),warmup=std::stoi(argv[2]),iterations=std::stoi(argv[3]);
  size_t evictMiB=std::stoull(argv[4]);auto cpus=numbers(argv[5]);
  auto capacities=numbers(argv[6]),unions=numbers(argv[7]);std::string simd=argv[8];
  // 所有case采用一致的主线程首触位置；跨NUMA内存策略由运行者显式选择。
  bind_cpu(0,cpus);
  auto targets=hwy::SupportedAndGeneratedTargets();int64_t selected=0;
  for(auto target:targets) {
    std::string name=hwy::TargetName(target);
    fprintf(stderr,"HIGHWAY_AVAILABLE target=%s\n",name.c_str());
    if(!selected && (simd=="auto" || name.find("NEON")!=std::string::npos))selected=target;
  }
  if(!selected) { fprintf(stderr,"没有匹配的SIMD目标\n");return 2; }
  // 只从CPU实际支持、且本构建已生成的目标中选择；禁止把任意SVE目标强行打开。
  hwy::SetSupportedTargetsForTest(selected);
  fprintf(stderr,"HIGHWAY_SELECTED target=%s compiler=%s\n",hwy::TargetName(selected),__VERSION__);
  puts("capacity,bs,queries,topk,union,workers,algorithm,batch_p50_us,batch_p95_us,batch_min_us,correct,cache,evict_mib,eviction_avg_us,highway_target");
  for(int cap:capacities)for(int u:unions) {
    fprintf(stderr,"CASE_BEGIN capacity=%d union=%d workers=%d cache=%s evict_mib=%zu\n",
      cap,u,workers,evictMiB?"cold_approx":"warm",evictMiB);
    auto data=std::make_unique<Data>(cap,u);
    auto pool=std::make_unique<Pool>(*data,workers,evictMiB*1024*1024,cpus);
    for(int a=0;a<8;++a) {
      for(int t=0;t<T;++t) {
        pool->run(a,t);
        for(int r=0;r<B;++r) {
          const auto& ex=data->inputs[t*B+r].expected;const auto& s=pool->scratch[r];
          if(s.count!=u || !std::equal(ex.begin(),ex.end(),s.out.begin())) {
            fprintf(stderr,"FAIL alg=%s cap=%d u=%d t=%d r=%d\n",names[a],cap,u,t,r);return 1;
          }
        }
      }
      auto prepare=[&] { if(evictMiB)pool->run(a,0,true); };
      for(int i=0;i<warmup;++i) { prepare();pool->run(a,i%T); }
      std::vector<double> times;times.reserve(iterations);double evictionUs=0;
      for(int i=0;i<iterations;++i) {
        auto pre=Clock::now();prepare();auto start=Clock::now();
        pool->run(a,i%T);auto end=Clock::now();
        evictionUs+=std::chrono::duration<double,std::micro>(start-pre).count();
        times.push_back(std::chrono::duration<double,std::micro>(end-start).count());
        // cold扰动之后也校验，计时外读取结果；下一轮会再次执行缓存扰动。
        for(int r=0;r<B;++r) {
          const auto& ex=data->inputs[(i%T)*B+r].expected;const auto& s=pool->scratch[r];
          if(s.count!=u || !std::equal(ex.begin(),ex.end(),s.out.begin())) {
            fprintf(stderr,"TIMED_RESULT_FAIL alg=%s iteration=%d request=%d\n",names[a],i,r);return 1;
          }
        }
      }
      std::sort(times.begin(),times.end());
      size_t p95=std::min(times.size()-1,size_t(iterations*95/100));
      printf("%d,%d,%d,%d,%d,%d,%s,%.3f,%.3f,%.3f,1,%s,%zu,%.3f,%s\n",
        cap,B,Q,K,u,workers,names[a],times[times.size()/2],times[p95],times[0],
        evictMiB?"cold_approx":"warm",evictMiB,evictMiB?evictionUs/iterations:0,hwy::TargetName(selected));
      fflush(stdout);
      fprintf(stderr,"CASE_DONE capacity=%d union=%d algorithm=%s\n",cap,u,names[a]);
    }
  }
}
