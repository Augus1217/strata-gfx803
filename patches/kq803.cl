// kq803.cl: Q4_K / Q5_K matrix x T = 1..4 columns of q8_1 activations for Polaris (gfx803); compiled by kq803.py, launched by shim.c.
// A wave does R rows x 2048 columns: an item 32 columns of a 256-column block (16 low nibbles, 16 high ones). Two token columns share one
// v_mad_u32_u24 (full rate on gfx8, FMA is not): sums of 8 products <= 31*255*8 fit 16 bits. Activations are biased by 128 to make them unsigned.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
typedef unsigned uint_; typedef unsigned char u8; typedef unsigned short u16;
typedef uint_ u4 __attribute__((ext_vector_type(4)));
typedef __global const u8* P;
typedef __global const uint_ __attribute__((aligned(1)))* PU; typedef __global const u4 __attribute__((aligned(1)))* PU4; typedef __global const half __attribute__((aligned(2)))* PH;
#define INL static inline __attribute__((always_inline))
INL float asf(int i){return __builtin_astype(i,float);} INL int asi(float f){return __builtin_astype(f,int);}
INL float hf(P p){return (float)*(PH)p;}
INL float ror(float v,int n){int i=asi(v);switch(n){case 8:return asf(__builtin_amdgcn_update_dpp(i,i,0x128,15,15,0));case 4:return asf(__builtin_amdgcn_update_dpp(i,i,0x124,15,15,0));case 2:return asf(__builtin_amdgcn_update_dpp(i,i,0x122,15,15,0));default:return asf(__builtin_amdgcn_update_dpp(i,i,0x121,15,15,0));}}
INL float mir(float v,int k){int i=asi(v);switch(k){case 3:return asf(__builtin_amdgcn_update_dpp(i,i,0x140,15,15,0));case 2:return asf(__builtin_amdgcn_update_dpp(i,i,0x141,15,15,0));case 1:return asf(__builtin_amdgcn_update_dpp(i,i,0x1B,15,15,0));default:return asf(__builtin_amdgcn_update_dpp(i,i,0xB1,15,15,0));}}
#define ub(w,i) ((float)(((w)>>(8*(i)))&0xffu))
#define U _Pragma("unroll")
// one row's 16 bytes -> 32 values as 4 low and 4 high words, and the two scales / offsets
INL void lw4(P b,int k,u4* lo,u4* hi,float* A,float* B){
    u4 q=*(PU4)(b+16+16*k); *lo=q&0x0f0f0f0fu; *hi=(q>>4)&0x0f0f0f0fu;
    float d=hf(b),m=hf(b+2); uint_ g=k>>1,s=(2*(g&1))*8; u4 h=*(PU4)b; uint_ sc=g<2?h.y&0x3f3f3f3fu:(h.w&0x0f0f0f0fu)|((h.y>>2)&0x30303030u),mn=g<2?h.z&0x3f3f3f3fu:((h.w>>4)&0x0f0f0f0fu)|((h.z>>2)&0x30303030u);
    sc>>=s; mn>>=s; A[0]=d*ub(sc,0); A[1]=d*ub(sc,1); B[0]=m*ub(mn,0); B[1]=m*ub(mn,1);
}
INL void lw5(P b,int k,u4* lo,u4* hi,float* A,float* B){
    lw4(b+32,k,lo,hi,A,B);   // the nibbles; scales again below, from the real header
    float d=hf(b),m=hf(b+2); uint_ g=k>>1,s=(2*(g&1))*8; u4 h=*(PU4)b; uint_ sc=g<2?h.y&0x3f3f3f3fu:(h.w&0x0f0f0f0fu)|((h.y>>2)&0x30303030u),mn=g<2?h.z&0x3f3f3f3fu:((h.w>>4)&0x0f0f0f0fu)|((h.z>>2)&0x30303030u);
    sc>>=s; mn>>=s; A[0]=d*ub(sc,0); A[1]=d*ub(sc,1); B[0]=m*ub(mn,0); B[1]=m*ub(mn,1);
    u4 q=*(PU4)(b+16+16*(k&1))>>(2*g); *lo|=(q&0x01010101u)<<4; *hi|=((q>>1)&0x01010101u)<<4;
}
INL uint_ xb45(int k,int h){return 2*(k>>1)+h;}
typedef unsigned long ulong_;
#define SAD(w,a) __builtin_amdgcn_sad_u8(w,0u,a)
INL uint_ mad24_(uint_ a,uint_ b,uint_ c){ uint_ r; __asm__("v_mad_u32_u24 %0,%1,%2,%3":"=v"(r):"v"(a),"v"(b),"v"(c)); return r; }
INL uint_ by(uint_ w,int i){return (w>>(8*i))&0xffu;}
// halve the lanes, double the values: lanes with bit b clear take u, the others w
INL float fold(float u,float w,int l,int b){ int t=(l>>b)&1; return (t?w:u)+mir(t?u:w,b); }
#define KERN(NAME,T,R,LW,XB,BYTES,GW) \
__attribute__((reqd_work_group_size(256,1,1))) __kernel void NAME##_##T##_##R(P w,P x,__global float* y,int n_in,int n_out){ \
    enum{ PR=(T+1)/2, SH=T>2?2:T-1, C=1<<SH }; \
    int t=__builtin_amdgcn_workitem_id_x(),l=t&63,k=l&7,r0=(__builtin_amdgcn_workgroup_id_x()*4+(t>>6))*R; if(r0>=n_out) return; \
    uint_ rowb=(uint_)(n_in/256)*BYTES; float acc[R][T]; U for(int r=0;r<R;r++) U for(int c=0;c<T;c++) acc[r][c]=0; \
    for(int sg=0;sg<n_in/2048;sg++){ int bl=sg*8+(l>>3); u4 q[R][2]; float A[R][2],B[R][2]; \
        U for(int r=0;r<R;r++) LW(w+(ulong_)(r0+r<n_out?r0+r:r0)*rowb+bl*BYTES,k,&q[r][0],&q[r][1],A[r],B[r]); \
        U for(int h=0;h<2;h++){ u4 xq[T]; float dx[T],xf[T]; uint_ ws[R],lo[R][PR],hi[R][PR]; \
            U for(int c=0;c<T;c++){ P xb=x+((ulong_)c*(n_in/32)+bl*8+XB(k,h))*36; dx[c]=hf(xb); xq[c]=*(PU4)(xb+4+16*(k&1))^0x80808080u; uint_ z=0; U for(int j=0;j<4;j++) z=SAD(xq[c][j],z); xf[c]=(float)((int)z-2048); } \
            U for(int r=0;r<R;r++){ ws[r]=0; U for(int j=0;j<4;j++) ws[r]=SAD(q[r][h][j],ws[r]); ws[r]<<=7; U for(int p=0;p<PR;p++) lo[r][p]=hi[r][p]=0; } \
            U for(int g=0;g<4;g+=GW){ uint_ s[R][PR]; U for(int r=0;r<R;r++) U for(int p=0;p<PR;p++) s[r][p]=0; \
                U for(int j=g;j<g+GW;j++){ uint_ a[PR][4]; \
                    U for(int p=0;p<PR;p++){ uint_ e=xq[2*p][j]; if(2*p+1<T){ uint_ f=xq[2*p+1<T?2*p+1:0][j],X=(e&0xffffu)|(f<<16),Y=(e>>16)|(f&0xffff0000u); a[p][0]=X&0xff00ffu; a[p][1]=(X>>8)&0xff00ffu; a[p][2]=Y&0xff00ffu; a[p][3]=(Y>>8)&0xff00ffu; } \
                        else { U for(int i=0;i<4;i++) a[p][i]=by(e,i); } } \
                    U for(int r=0;r<R;r++) U for(int i=0;i<4;i++){ uint_ v=by(q[r][h][j],i); U for(int p=0;p<PR;p++) s[r][p]=mad24_(a[p][i],v,s[r][p]); } } \
                U for(int r=0;r<R;r++) U for(int p=0;p<PR;p++){ if(2*p+1<T){ lo[r][p]+=s[r][p]&0xffffu; hi[r][p]+=s[r][p]>>16; } else lo[r][p]+=s[r][p]; } } \
            U for(int r=0;r<R;r++) U for(int c=0;c<T;c++){ float pf=(float)(int)((c&1?hi[r][c/2]:lo[r][c/2])-ws[r]); acc[r][c]+=dx[c]*(A[r][h]*pf-B[r][h]*xf[c]); } } } \
    float v[16]; U for(int i=0;i<16;i++) v[i]=(i>>SH)<R&&(i&(C-1))<T?acc[(i>>SH)<R?i>>SH:0][(i&(C-1))<T?i&(C-1):0]:0.0f; \
    U for(int i=0;i<8;i++) v[i]=fold(v[i],v[i+8],l,3); U for(int i=0;i<4;i++) v[i]=fold(v[i],v[i+4],l,2); U for(int i=0;i<2;i++) v[i]=fold(v[i],v[i+2],l,1); float e=fold(v[0],v[1],l,0); \
    e+=asf(__builtin_amdgcn_ds_bpermute((l^16)*4,asi(e))); e+=asf(__builtin_amdgcn_ds_bpermute((l^32)*4,asi(e))); \
    int r=(l&15)>>SH,c=l&(C-1); if(l<16&&r<R&&c<T&&r0+r<n_out) y[(ulong_)c*n_out+r0+r]=e; }
#pragma OPENCL FP_CONTRACT ON
KERN(q4k,1,4,lw4,xb45,144,2) KERN(q4k,2,4,lw4,xb45,144,2) KERN(q4k,3,4,lw4,xb45,144,2) KERN(q4k,4,3,lw4,xb45,144,2)
KERN(q5k,1,4,lw5,xb45,176,2) KERN(q5k,2,4,lw5,xb45,176,2) KERN(q5k,3,4,lw5,xb45,176,2) KERN(q5k,4,3,lw5,xb45,176,2)
// ---- hyper-connection read with Q8_0 inject rows (hc803.hpp leaves those to a generic kernel): down, mid, up. Right on synthetic data, but it HUNG THE CARD in the engine: see shim.c.
// A compute unit gets 1/36 of the memory bandwidth, so the work is cut into 32 equal groups that each read their inputs once.
typedef struct { ulong_ R,Ro,apply,bo,inj,wn,wd,wu,wi; float eps; ulong_ lo,rs,io,mixed,q8d,q8u,q8i,q8m,cnt,sd,su; } HA;
typedef struct { HA a[8]; ulong_ part,ssg; } HM;
typedef float f4 __attribute__((ext_vector_type(4))); typedef __global const f4* PF4; typedef __global const float* PF;
INL float sum16(float v){v+=ror(v,8);v+=ror(v,4);v+=ror(v,2);return v+ror(v,1);}
INL float rl(float v,int l){return asf(__builtin_amdgcn_readlane(asi(v),l));}
INL void bar(void){ __builtin_amdgcn_fence(5,"workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(5,"workgroup"); }
INL float sum8(float v){v+=mir(v,2);v+=mir(v,1);return v+mir(v,0);}
INL float ex(float x){return __builtin_exp2f(x*1.44269504f);} INL float sig(float x){return __builtin_amdgcn_rcpf(1.0f+ex(-x));}
INL float max16(float v){v=__builtin_fmaxf(v,ror(v,8));v=__builtin_fmaxf(v,ror(v,4));v=__builtin_fmaxf(v,ror(v,2));return __builtin_fmaxf(v,ror(v,1));}
// loads through a buffer descriptor: on gfx8 about twice the throughput of the flat loads clang makes for every global pointer (57 against 138 clocks per wave)
u4 bl4_(u4 r,uint_ o,uint_ so,uint_ f) __asm__("llvm.amdgcn.raw.buffer.load.v4i32"); uint_ bl1_(u4 r,uint_ o,uint_ so,uint_ f) __asm__("llvm.amdgcn.raw.buffer.load.i32"); u16 bl2_(u4 r,uint_ o,uint_ so,uint_ f) __asm__("llvm.amdgcn.raw.buffer.load.i16");
void bs1_(uint_ v,u4 r,uint_ o,uint_ so,uint_ f) __asm__("llvm.amdgcn.raw.buffer.store.i32");
INL u4 RS(ulong_ p){ return (u4)((uint_)p,(uint_)(p>>32)&0xffffu,0xffffffffu,0x24facu); }
#define B4(r,o) bl4_(r,o,0,0)
#define BF(r,o) asf(bl1_(r,o,0,0))
#define BH(r,o) ((float)__builtin_astype(bl2_(r,o,0,0),half))
#define BS(r,o,v) bs1_(asi(v),r,o,0,0)
#define GF(p) ((__global float*)(p))
#define S8(z,i) ((float)((int)((z)<<(24-8*(i)))>>24))
// down: 32 groups of 256 columns x all 256 rows: every compute unit reads the same share of the weights. A wave 64 rows, 8 lanes a row (a lane one block of 32).
// part[(chunk*T+k)*256+row]; the sums of squares and the inject rows' parts go to the token's lo workspace: [chunk], [32+4*chunk+row]
// T <= 3: row blocks are kept in order (an empty asm that depends on the block before), else the compiler computes all at once and runs out of registers
#define ORD(T,i,z) if(T<4) __asm__("":"+v"(z):"v"(i?vo[i?i-1:0]:0.0f))
#define HCD(T) \
__attribute__((reqd_work_group_size(256,1,1))) __kernel void hcd_##T(const HM m){ \
    __local float xs[T][256] __attribute__((aligned(16))); __local float sq[4][T]; \
    int t=__builtin_amdgcn_workitem_id_x(),l=t&63,w=t>>6,b=l&7,ch=__builtin_amdgcn_workgroup_id_x(),c=ch>>3,col0=ch*256; float ss[T]; \
    u4 wr=RS(m.a[0].q8d),ir=RS(m.a[0].q8i); uint_ wb=(uint_)(w*64+(l>>3))*8704u+(uint_)(ch*8+b)*34u; u4 q[9][2]; float d[9]; \
    U for(int i=0;i<8;i++){ uint_ p=wb+i*(8*8704u); d[i]=BH(wr,p); q[i][0]=B4(wr,p+2); q[i][1]=B4(wr,p+18); } \
    { uint_ p=(uint_)w*8704u+(uint_)(ch*8+b)*34u; d[8]=BH(ir,p); q[8][0]=B4(ir,p+2); q[8][1]=B4(ir,p+18); } \
    { float g=BF(RS(m.a[0].wn),(uint_)(col0+t)*4); U for(int k=0;k<T;k++){ float r=BF(RS(m.a[k].R),(uint_)(col0+t)*4); if(m.a[k].apply&255) r+=BF(RS(m.a[k].bo),(uint_)(col0-c*2048+t)*4)*(2.0f*sig(((PF)m.a[k].inj)[c]*0.25f)); ss[k]=r*r; xs[k][t]=r*g; } } \
    bar(); float vo[9]; \
    U for(int i=0;i<9;i++){ float p[T]; U for(int k=0;k<T;k++) p[k]=0; \
        U for(int j=0;j<8;j++){ uint_ z=q[i][j>>2][j&3]; ORD(T,i,z); float f0=S8(z,0),f1=S8(z,1),f2=S8(z,2),f3=S8(z,3); U for(int k=0;k<T;k++){ f4 x=*(__local const f4*)&xs[k][32*b+4*j]; p[k]=p[k]+f0*x.x+f1*x.y+f2*x.z+f3*x.w; } } \
        float v=0; U for(int k=0;k<T;k++){ float z=sum8(p[k]*d[i]); if(b==k) v=z; } \
        vo[i]=v; } \
    if(b<T){ u4 pr=RS(m.part); U for(int i=0;i<8;i++) BS(pr,((uint_)(ch*T+b)*256u+w*64+i*8+(l>>3))*4u,vo[i]); if(l<8){ ulong_ o=m.a[0].lo; U for(int k=1;k<T;k++) if(b==k) o=m.a[k].lo; GF(o)[32+4*ch+w]=vo[8]; } } \
    U for(int k=0;k<T;k++){ float v=sum16(ss[k]),s=rl(v,0)+rl(v,16)+rl(v,32)+rl(v,48); if(l==0) sq[w][k]=s; } bar(); \
    if(t==0) U for(int k=0;k<T;k++) GF(m.a[k].lo)[ch]=sq[0][k]+sq[1][k]+sq[2][k]+sq[3][k]; }
// mid: token k, 64 rows a group: the chunks' sums, the streams' norms, silu -> part[g*256+row] (read before, in place); rs and the inject rows by the first group of a token
#define HCM(T) \
__attribute__((reqd_work_group_size(64,1,1))) __kernel void hcm_##T(const HM m){ \
    int l=__builtin_amdgcn_workitem_id_x(),g=__builtin_amdgcn_workgroup_id_x(),k=g>>2; ulong_ lp=m.a[0].lo,rp=m.a[0].rs,ip=m.a[0].io; float eps=m.a[0].eps; U for(int j=1;j<T;j++) if(k==j){ lp=m.a[j].lo; rp=m.a[j].rs; ip=m.a[j].io; eps=m.a[j].eps; } \
    float rs[4],s=0,u=0; U for(int c=0;c<4;c++){ float a=0; U for(int j=0;j<8;j++) a+=GF(lp)[c*8+j]; rs[c]=__builtin_amdgcn_rsqf(a/2048.0f+eps); } \
    u4 pr=RS(m.part); uint_ p=(uint_)k*256u+(g&3)*64+l; U for(int c=0;c<4;c++){ float a=0; U for(int j=0;j<8;j++) a+=BF(pr,(p+(uint_)(c*8+j)*(T*256u))*4u); s+=rs[c]*a; } \
    if((g&3)==0&&l<4){ U for(int c=0;c<4;c++){ float a=0; U for(int j=0;j<8;j++) a+=GF(lp)[32+4*(c*8+j)+l]; u+=rs[c]*a; } GF(rp)[l]=l==0?rs[0]:l==1?rs[1]:l==2?rs[2]:rs[3]; if(ip) GF(ip)[l]=u; } \
    float x=s*0.25f; bar(); GF(m.part)[(uint_)k*256u+(g&3)*64+l]=x*sig(x); }
// up: 32 groups of 64 output columns; a wave one stream, 8 lanes a row
#define HCU(T) \
__attribute__((reqd_work_group_size(256,1,1))) __kernel void hcu_##T(const HM m){ \
    __local float lo[T][256] __attribute__((aligned(16))); __local float gg[T][4][64]; __local float mx[4][64]; \
    int t=__builtin_amdgcn_workitem_id_x(),l=t&63,c=t>>6,b=l&7,d0=__builtin_amdgcn_workgroup_id_x()*64; \
    u4 wr=RS(m.a[0].q8u); uint_ wb=(uint_)(c*2048+d0+(l>>3))*272u+b*34u; u4 q[8][2]; float d[8]; \
    U for(int i=0;i<8;i++){ uint_ p=wb+i*(8*272u); d[i]=BH(wr,p); q[i][0]=B4(wr,p+2); q[i][1]=B4(wr,p+18); } \
    U for(int k=0;k<T;k++) lo[k][t]=BF(RS(m.part),(uint_)(k*256+t)*4); \
    ulong_ R=m.a[0].R,Ro=m.a[0].Ro,bo=m.a[0].bo; float gw=0,rs=0; int ap=0; \
    U for(int k=0;k<T;k++){ int a=m.a[k].apply&255; float g=a?2.0f*sig(((PF)m.a[k].inj)[c]*0.25f):0,r=((PF)m.a[k].rs)[c]; if(b==k){ R=m.a[k].R; Ro=m.a[k].Ro; bo=m.a[k].bo; gw=g; rs=r; ap=a; } } \
    float rv[8]; if(b<T){ U for(int i=0;i<8;i++){ int n=d0+i*8+(l>>3); float r=((PF)R)[c*2048+n]; if(ap){ r+=((PF)bo)[n]*gw; GF(Ro)[c*2048+n]=r; } rv[i]=r*BF(RS(m.a[0].wn),(uint_)(c*2048+n)*4)*rs; } } else U for(int i=0;i<8;i++) rv[i]=0; \
    bar(); float vo[8]; \
    U for(int i=0;i<8;i++){ float p[T]; U for(int k=0;k<T;k++) p[k]=0; \
        U for(int j=0;j<8;j++){ uint_ z=q[i][j>>2][j&3]; ORD(T,i,z); float f0=S8(z,0),f1=S8(z,1),f2=S8(z,2),f3=S8(z,3); U for(int k=0;k<T;k++){ f4 x=*(__local const f4*)&lo[k][32*b+4*j]; p[k]=p[k]+f0*x.x+f1*x.y+f2*x.z+f3*x.w; } } \
        float v=0; U for(int k=0;k<T;k++){ float z=sum8(p[k]*d[i]); if(b==k) v=z; } \
        vo[i]=v; } \
    if(b<T) U for(int i=0;i<8;i++) gg[b][c][i*8+(l>>3)]=rv[i]*sig(vo[i]); \
    bar(); float mv=0; if(c<T){ mv=(gg[c][0][l]+gg[c][1][l]+gg[c][2][l]+gg[c][3][l])*0.25f; ulong_ o=m.a[0].mixed; U for(int k=1;k<T;k++) if(c==k) o=m.a[k].mixed; GF(o)[d0+l]=mv; } \
    if(!m.a[0].q8m) return; \
    float am=max16(__builtin_fabsf(mv)),su=sum16(mv); int h=l>>5; am=h?__builtin_fmaxf(rl(am,32),rl(am,48)):__builtin_fmaxf(rl(am,0),rl(am,16)); su=h?rl(su,32)+rl(su,48):rl(su,0)+rl(su,16); \
    if(c<T){ ulong_ o=m.a[0].q8m; U for(int k=1;k<T;k++) if(c==k) o=m.a[k].q8m; float dv=__builtin_fminf(am/127.0f,65504.0f); __global u8* y=(__global u8*)o+(uint_)(d0/32+h)*36u; \
        float z=am==0.0f?0.0f:__builtin_roundf(mv/dv); z=z>127.0f?127.0f:z<-127.0f?-127.0f:z; y[4+(l&31)]=(u8)(int)z; if((l&31)==0){ ((__global half*)y)[0]=(half)dv; ((__global half*)y)[1]=(half)__builtin_fmaxf(-65504.0f,__builtin_fminf(65504.0f,su)); } } }
#define HCX(T) HCD(T) HCM(T) HCU(T)
HCX(1) HCX(2) HCX(3) HCX(4)
typedef uint_ u2 __attribute__((ext_vector_type(2)));
#pragma OPENCL FP_CONTRACT ON
// DFlash2's matrices (Q4_0 rows, 8 a group, x up to 8 columns of int8 activations; the engine's gemm4_rows_kernel): two columns share one v_mad_u32_u24,
// the engine's emulates dot products. 16 products of 15*255 fit 16 bits. The activations sit in local memory once per group of 4 waves, a chunk of 2048 at a time.
typedef struct { ulong_ q0,d0,y0; int no0,r0; ulong_ q1,d1,y1; int no1,r1; ulong_ q2,d2,y2; int no2,r2; int n; } SGS;
uint_ bl1u_(u4 r,uint_ o,uint_ so,uint_ f) __asm__("llvm.amdgcn.raw.buffer.load.i32"); u2 bl2w_(u4 r,uint_ o,uint_ so,uint_ f) __asm__("llvm.amdgcn.raw.buffer.load.v2i32"); u16 blh_(u4 r,uint_ o,uint_ so,uint_ f) __asm__("llvm.amdgcn.raw.buffer.load.i16");
// the same address in every lane, which the compiler does not see: without the readfirstlanes it wraps each load in a loop
INL u4 RU(ulong_ p){ return (u4)((uint_)__builtin_amdgcn_readfirstlane((int)p),(uint_)__builtin_amdgcn_readfirstlane((int)(p>>32))&0xffffu,0xffffffffu,0x24facu); }
#define QP(s,p) ((uint_)__builtin_amdgcn_update_dpp((int)(s),(int)(s),p,15,15,0))
#define G4(NP) \
__attribute__((reqd_work_group_size(256,1,1))) __kernel void g4_##NP(const SGS sg,ulong_ xq,ulong_ xd,int n_in,int ncols,int rows,int groups){ \
    __local uint_ X[NP][1024] __attribute__((aligned(16))); __local float K[2*NP][128],D[2*NP][64]; \
    int t=__builtin_amdgcn_workitem_id_x(),l=t&63,w=__builtin_amdgcn_readfirstlane(t>>6),h=l&31,sub=l>>5,steps=n_in/512; u4 xr=RS(xq),dr=RS(xd); \
    for(int wi=__builtin_amdgcn_workgroup_id_x()*4+w,first=1;first||(steps<=4&&wi*8<rows);wi+=groups*4){ \
        int rg=wi*8,ok=rg<rows,s2=sg.n>2&&rg>=sg.r2,s1=sg.n>1&&rg>=sg.r1,row=ok?rg-(s2?sg.r2:s1?sg.r1:sg.r0):0,no=s2?sg.no2:s1?sg.no1:sg.no0; ulong_ yb=s2?sg.y2:s1?sg.y1:sg.y0; \
        ulong_ qa=(s2?sg.q2:s1?sg.q1:sg.q0)+(ulong_)row*(n_in/2),ha=(s2?sg.d2:s1?sg.d1:sg.d0)+(ulong_)row*(n_in/32)*2; \
        float v[32]; U for(int i=0;i<32;i++) v[i]=0; \
        for(int c0=0;c0<steps;c0+=4){ int cs=steps-c0<4?steps-c0:4; \
            if(steps>4||first){ if(c0) bar(); \
                for(int j=t;j<cs*128;j+=256){ int bl=(j>>3)+c0*16,hb=j>>2; /* item: one word (4 values) of every column */ \
                    U for(int p=0;p<NP;p++){ uint_ o=(uint_)(c0*512+j*4),a=bl1u_(xr,o+(uint_)(2*p*n_in),0,0)^0x80808080u,b=bl1u_(xr,o+(uint_)((2*p+1)*n_in),0,0)^0x80808080u; \
                        X[p][2*j]=(a&0xffffu)|(b<<16); X[p][2*j+1]=(a>>16)|(b&0xffff0000u); } \
                    U for(int c=0;c<2*NP;c++){ float d=asf(bl1u_(dr,(uint_)(c*(n_in/32)+bl)*4,0,0)); uint_ s=SAD(c&1?(X[c>>1][2*j]>>16)|(X[c>>1][2*j+1]&0xffff0000u):(X[c>>1][2*j]&0xffffu)|(X[c>>1][2*j+1]<<16),0u); \
                        s+=QP(s,0x4E); s+=QP(s,0xB1); if(!(j&7)) D[c][j>>3]=d; if(!(j&3)) K[c][hb]=d*(float)(16384-8*(int)s); } \
                } bar(); } \
            for(int s=0;s<cs;s++){ u2 q[4]; float dw[4]; uint_ S_[4][NP],W[4]; uint_ st=(uint_)(c0+s); u4 qr=RU(qa),hr=RU(ha); \
                U for(int r=0;r<4;r++){ uint_ rr=(uint_)(sub*4+r); q[r]=bl2w_(qr,st*2048u+rr*256u+h*8,0,0); dw[r]=(float)__builtin_astype(blh_(hr,(st*128u+rr*16u+(h>>1))*2,0,0),half); \
                    W[r]=0; U for(int i=0;i<2;i++){ W[r]=SAD(q[r][i]&0x0f0f0f0fu,W[r]); W[r]=SAD((q[r][i]>>4)&0x0f0f0f0fu,W[r]); } U for(int p=0;p<NP;p++) S_[r][p]=0; } \
                U for(int j=0;j<4;j++){ uint_ a[NP][4]; U for(int p=0;p<NP;p++){ uint_ x=X[p][(s*32+h)*8+2*j],y=X[p][(s*32+h)*8+2*j+1]; a[p][0]=x&0xff00ffu; a[p][1]=(x>>8)&0xff00ffu; a[p][2]=y&0xff00ffu; a[p][3]=(y>>8)&0xff00ffu; } \
                    U for(int r=0;r<4;r++) U for(int i=0;i<4;i++){ uint_ e=__builtin_amdgcn_ubfe(q[r][j>>1],8*i+4*(j&1),4); U for(int p=0;p<NP;p++) S_[r][p]=mad24_(a[p][i],e,S_[r][p]); } } \
                U for(int c=0;c<2*NP;c++){ float k=K[c][s*32+h],d=D[c][s*16+(h>>1)]; U for(int r=0;r<4;r++){ uint_ z=S_[r][c>>1]; v[r*8+c]+=dw[r]*(d*(float)((int)(c&1?z>>16:z&0xffffu)-(int)(W[r]<<7))+k); } } \
            } } \
        U for(int i=0;i<16;i++) v[i]=fold(v[i],v[i+16],l,3); U for(int i=0;i<8;i++) v[i]=fold(v[i],v[i+8],l,2); U for(int i=0;i<4;i++) v[i]=fold(v[i],v[i+4],l,1); U for(int i=0;i<2;i++) v[i]=fold(v[i],v[i+2],l,0); \
        int g=(l>>4)&1; float e=(g?v[1]:v[0])+asf(__builtin_amdgcn_ds_bpermute((l^16)*4,asi(g?v[0]:v[1]))); int ix=((l&15)<<1)|g,c=ix&7; \
        if(ok&&c<ncols) bs1_(asi(e),RU(yb),(uint_)(c*no+row+sub*4+(ix>>3))*4,0,0); first=0; } }
G4(1) G4(2) G4(3) G4(4)
#pragma OPENCL FP_CONTRACT OFF
// The recurrent state's commit after a window (the engine's gdn_step_commit_layers_kernel, bit for bit): state[128 rows][32 heads][128 columns] per layer.
// The engine's reads 32 rows of 32 columns a lane group, 16 KB apart, which keeps half the memory channels idle. Here a wave owns 64 columns (256 bytes,
// one channel's burst) of all 128 rows, neighbours take the next channel, and the keys are scalars.
typedef float f16_ __attribute__((ext_vector_type(16))); typedef __constant const f16_ __attribute__((aligned(4)))* PC16;
INL ulong_ hide(ulong_ p){ uint_ lo=(uint_)__builtin_amdgcn_readfirstlane((int)p),hi=(uint_)__builtin_amdgcn_readfirstlane((int)(p>>32)); return ((ulong_)hi<<32)|lo; }   // Linux: the "+s" asm does not compile with this clang
__attribute__((reqd_work_group_size(64,1,1))) __kernel void gdc(ulong_ state,long sst,ulong_ h,long hst,int C,ulong_ gate,ulong_ beta,long gst,int hk,int hv,__constant const int* keep){
    int n=*keep,i=__builtin_amdgcn_workgroup_id_x(),head=(i>>1)&31,z=i>>6,col=(i&1)*64+__builtin_amdgcn_workitem_id_x(); if(n<=0) return;
    u4 S=RS(state+(ulong_)(z*sst)*4); uint_ o=(head*128+col)*4; float s[128]; U for(int r=0;r<128;r++) s[r]=asf(bl1_(S,o,r*16384,0));
    h+=(ulong_)(z*hst)*4; gate+=(ulong_)(z*gst)*4; beta+=(ulong_)(z*gst)*4;
    for(int t=0;t<n;t++){
        ulong_ ht=h+(ulong_)t*C*4,k=ht+(ulong_)(128*hk+head%hk*128)*4; float g=ex(((__constant const float*)gate)[t*hv+head]),be=((__constant const float*)beta)[t*hv+head],kv[4];
        U for(int q=0;q<4;q++){ float a=0; U for(int c=0;c<2;c++){ f16_ K=((PC16)hide(k))[q*2+c]; U for(int r=0;r<16;r++) a=__builtin_fmaf(s[q*32+c*16+r],K[r],a); } kv[q]=a; }
        float sum=kv[0]+kv[1]+kv[2]+kv[3],v=asf(bl1_(RS(ht+(ulong_)(256*hk+head*128)*4),col*4,0,0)),d=(v-g*sum)*be;
        U for(int c=0;c<8;c++){ f16_ K=((PC16)hide(k))[c]; U for(int r=0;r<16;r++) s[c*16+r]=__builtin_fmaf(g,s[c*16+r],K[r]*d); }
    }
    U for(int r=0;r<128;r++) bs1_(asi(s[r]),S,o,r*16384,0);
}
