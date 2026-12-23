// Fixed-size buffers for the released Dual 640/960x320/800x480 and 256 views.
// zig cc -target wasm32-freestanding -O3 -msimd128 -ffast-math -nostdlib \
//   -Wl,--no-entry -Wl,--export-dynamic web/dual.c -o web/dual.wasm
#define EXPORT __attribute__((visibility("default")))
#define D 384
#define CELLS 512
#define SIZE 56
#define MAXQ 6400
#define PROBES 6
typedef float v4 __attribute__((vector_size(16)));
typedef struct {v4 f[D/4];} Vec;
static Vec centers[CELLS], bank[CELLS*SIZE], small[1024], query[MAXQ];
static signed char packed[(CELLS*SIZE+1024)*D];
static unsigned short ids[CELLS*SIZE];
static float scores[MAXQ];
static int size;
EXPORT signed char *bytes(void){return packed;}
EXPORT unsigned short *order(void){return ids;}
EXPORT Vec *input(void){return query;}
EXPORT float *output(void){return scores;}

static void unit(float *x,int n){
    float s=0;
    for(int i=0;i<n;i++) s+=x[i]*x[i];
    float r=s>0?1.0f/__builtin_sqrtf(s):0;
    for(int i=0;i<n;i++) x[i]*=r;
}
static void unpack(Vec *v,int k){
    float *a=(float*)v;
    for(int j=0;j<D;j++)a[j]=packed[k*D+j];
    unit(a,128);unit(a+128,256);
}
EXPORT int init(int n){
    if(n<1 || n>CELLS*SIZE)return 0;
    size=(n+CELLS-1)/CELLS;
    for(int i=0;i<1024;i++) unpack(&small[i],n+i);
    for(int i=0;i<CELLS;i++){
        Vec *c=&centers[i];
        for(int k=0;k<D/4;k++) c->f[k]=(v4){0};
        for(int j=i*size;j<(i+1)*size;j++){
            if(ids[j]>=n)return 0;
            unpack(&bank[j],ids[j]);
            for(int k=0;k<D/4;k++)c->f[k]+=bank[j].f[k];
        }
        unit((float*)c,D);
    }
    return 1;
}
static inline float dot(const Vec *x,const Vec *y){
    v4 a={0}, b={0}, c={0}, d={0};
    for(int k=0;k<D/4;k+=4){
        a+=x->f[k]*y->f[k];b+=x->f[k+1]*y->f[k+1];
        c+=x->f[k+2]*y->f[k+2];d+=x->f[k+3]*y->f[k+3];
    }
    a=(a+b)+(c+d);
    return (a[0]+a[1])+(a[2]+a[3]);
}
static inline float nearest(const Vec *x, const Vec *b,int n,float best){
    for(int i=0;i<n;i++){
        float v=dot(x,&b[i]);best=v>best?v:best;
    }
    return best;
}
EXPORT void search(int n,int detail){
    if(n<1 || n>MAXQ)return;
    for(int i=0;i<n;i++){
        Vec *x=&query[i];
        if(!detail){ scores[i]=2-nearest(x,small,1024,-3);continue; }
        int top[PROBES];float dist[PROBES];
        for(int k=0;k<PROBES;k++) {top[k]=0;dist[k]=-3;}
        for(int c=0;c<CELLS;c++){
            float s=dot(x,&centers[c]);
            if(s<=dist[PROBES-1])continue;
            int k=PROBES-1;
            while(k && s>dist[k-1]){dist[k]=dist[k-1];top[k]=top[k-1];k--;}
            dist[k]=s;top[k]=c;
        }
        float best=-3;
        for(int k=0;k<PROBES;k++)best=nearest(x,bank+top[k]*size,size,best);
        scores[i]=2-best;
    }
}
EXPORT void refine(int i){
    if(i>=0 && i<MAXQ)scores[i]=2-nearest(&query[i],bank,CELLS*size,-3);
}
