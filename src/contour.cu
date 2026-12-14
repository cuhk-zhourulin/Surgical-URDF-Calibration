// Perspective triangle visibility and silhouette normal equations. Units mm.
typedef unsigned int U;
struct V {float x,y,z;};
__device__ inline V sub(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ inline float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ inline V cross3(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
__device__ inline V col(const float *m,int j){return {m[j],m[j+4],m[j+8]};}
__device__ inline V near1(V a,V b){
 float t=(1-a.z)/(b.z-a.z);
 return {a.x+t*(b.x-a.x),a.y+t*(b.y-a.y),1.f};
}
__device__ inline void draw(V a,V b,V c,int tag,int W,int H,U *out){
 float lx=fminf(a.x,fminf(b.x,c.x)),hx=fmaxf(a.x,fmaxf(b.x,c.x));
 float ly=fminf(a.y,fminf(b.y,c.y)),hy=fmaxf(a.y,fmaxf(b.y,c.y));
 int x0=max(0,__float2int_ru(lx)),x1=min(W-1,__float2int_rd(hx));
 int y0=max(0,__float2int_ru(ly)),y1=min(H-1,__float2int_rd(hy));
 if(x0>x1||y0>y1)return;
 float bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y;
 float det=bx*cy-by*cx;
 if(fabsf(det)<1.e-10f)return;
 float inv=1.f/det;
 // Large triangles only occur at the long proximal tube. Intersect the
 // scanline first to avoid iterating over the enclosing rectangle.
 for(int y=y0;y<=y1;y++){
    int l=x0,r=x1;
    if(x1-x0>10){
       float lo=1e9f,hi=-1e9f;
       V p=c,q=a;
       #pragma unroll
       for(int j=0;j<3;j++){
         if((p.y<=y&&q.y>=y)||(p.y>=y&&q.y<=y)){
            float x=p.x+(y-p.y)*(q.x-p.x)/(q.y-p.y);
            if(p.y==q.y){lo=fminf(lo,fminf(p.x,q.x));hi=fmaxf(hi,fmaxf(p.x,q.x));}
            else {lo=fminf(lo,x);hi=fmaxf(hi,x);}
         }
         p=q; q=j?c:b;
       }
       l=max(l,__float2int_rd(lo));r=min(r,__float2int_ru(hi));
    }
    for(int x=l;x<=r;x++){
       float u=((x-a.x)*cy-(y-a.y)*cx)*inv;
       float v=((y-a.y)*bx-(x-a.x)*by)*inv;
       float w=1-u-v;
       if(u>=-1e-5f && v>=-1e-5f && w>=-1e-5f){
         float z=1.f/(w*a.z+u*b.z+v*c.z);
         atomicMin(out+y*W+x,(__float_as_uint(z)&~7u)|tag);
       }
    }
 }
}
extern "C" __global__ void raster(const float *faces, int n, const float *poses,const float *K,int W,int H,U *out){
 int frame=blockIdx.y, idx=blockIdx.x*blockDim.x+threadIdx.x;
 if(idx>=n)return;
 const float *f=faces+idx*10;
 int link=(int)f[9];
 const float *m=poses+60*frame+link*12;
 V p[3],b[4];
 int num=0,neg=0;
 #pragma unroll
 for(int j=0;j<3;j++){
   float x=f[j*3],y=f[j*3+1],z=f[j*3+2];
   p[j]={m[0]*x+m[1]*y+m[2]*z+m[3],m[4]*x+m[5]*y+m[6]*z+m[7],m[8]*x+m[9]*y+m[10]*z+m[11]};
   neg+=p[j].z<1;
 }
 if(neg==3)return;
 if(!neg){b[0]=p[0];b[1]=p[1];b[2]=p[2];num=3;}
 else{
   V prev=p[2];
   #pragma unroll
   for(int j=0;j<3;j++){
     if((prev.z<1)!=(p[j].z<1))b[num++]=near1(prev,p[j]);
     if(p[j].z>=1)b[num++]=p[j];
     prev=p[j];
   }
 }
 for(int j=0;j<num;j++){
    float r=1.f/b[j].z;
    b[j]={K[0]*b[j].x*r+K[2],K[1]*b[j].y*r+K[3],r};
 }
 for(int j=2;j<num;j++)draw(b[0],b[j-1],b[j],link,W,H,out+frame*W*H);
}
const U BG=0xffffffffu;
extern "C" __global__ void edges(const U *z, const unsigned char *gate, const unsigned char *target,
                               const int *ids, int W,int H,int *stat,U *edges){
 int frame=blockIdx.y,n=W*H;
 int i=threadIdx.x+blockDim.x*blockIdx.x;
 int inter=0,uni=0;
 bool edge=false;
 z+=frame*n;
 if(i<n){
    bool p=z[i]!=BG && gate[i];
    bool t=target[ids[frame]*n+i]!=0;
    inter=p&&t; uni=p||t;
    if(p&&i>=W*3&&i<n-W*3&&i%W>=3&&i%W<W-3)
       edge=z[i-1]==BG ||z[i+1]==BG ||z[i-W]==BG||z[i+W]==BG;
 }
 U flags=__ballot_sync(0xffffffffu,edge);
 for(int off=16;off;off/=2){
    inter+=__shfl_down_sync(0xffffffffu,inter,off);
    uni+=__shfl_down_sync(0xffffffffu,uni,off);
 }
 if(threadIdx.x%32==0 && i<n){
   edges[(frame*n+i)/32]=flags;
   if(flags)atomicAdd(stat+frame*3+2,__popc(flags));
   if(uni){atomicAdd(stat+frame*3,inter);atomicAdd(stat+frame*3+1,uni);}
 }
}
// Compact the contour points deterministically with a per-frame prefix sum.
// Each row is a derivative wrt 9 pose DOF and 15 shared URDF shape parameters.
extern "C" __global__ void jacobian(const U *z,const U *edges,const float *poses,
                         const float *K,const short *sdf,const int *ids,
                         const unsigned char *gate,int W,int H,float sigma,float *out,
                         int capacity,float pitchlength,float jaw1,float jaw2,float rate1,float rate2,float slide){
 const int frame=blockIdx.x,n=W*H,tid=threadIdx.x;
 z+=n*frame; edges+=frame*n/32; sdf+=ids[frame]*n;
 const float *m=poses+frame*60;
 V base=col(m,3),pivot=col(m+24,3),pa=col(m+12,2),ya=col(m+24,2);
 const int stride=(n/32+255)/256;
 int lo=stride*tid,hi=min(lo+stride,n/32);
 int total=0;
 for(int j=lo;j<hi;j++)total+=__popc(edges[j]);
 int scan=total;
 for(int i=1;i<32;i*=2){
    int x=__shfl_up_sync(0xffffffffu,scan,i);
    if(tid%32>=i)scan+=x;
 }
 __shared__ int sums[8];
 if(tid%32==31)sums[tid/32]=scan;
 __syncthreads();
 int start=scan-total;
 for(int j=0;j<tid/32;j++)start+=sums[j];
 for(int w=lo;w<hi;w++){
    U f=edges[w];
    while(f){
       int i=w*32+__ffs(f)-1;
       f&=f-1;
       int row=start++;
       if(row>=capacity)continue;
       float *a=out+((long long)frame*capacity+row)*29;
       int dx=(int)(z[i+1]==BG)-(int)(z[i-1]==BG);
       int dy=(int)(z[i+W]==BG)-(int)(z[i-W]==BG);
       if((dx==0&&dy==0)||!gate[i+dx+dy*W])continue;
       float nx=0,ny=0;
       #pragma unroll
       for(int j=-2;j<=2;j++){
         #pragma unroll
         for(int k=-2;k<=2;k++){
            if(z[i+j*W+k]!=BG){
                float e=(3-abs(j))*(3-abs(k));
                nx-=e*k;ny-=e*j;
            }
         }
       }
       float d2=nx*nx+ny*ny;
       if(d2<.1f)continue;
       float s=rsqrtf(d2);nx*=s;ny*=s;
       float u=i%W+.5f*dx,v=i/W+.5f*dy;
       float d=(sdf[i]+sdf[i+dx]+sdf[i+W*dy]+sdf[i+dx+W*dy])*(1.f/64);
       float depth=__uint_as_float(z[i]&~7u);
       int link=z[i]&7u;
       V p={(u-K[2])*depth/K[0],(v-K[3])*depth/K[1],depth};
       float weight=sqrtf((link>=3?1.12f:1.f)/(fabsf(nx)+fabsf(ny)));
       V j={weight*nx*K[0]/depth,weight*ny*K[1]/depth,-weight*((u-K[2])*nx+(v-K[3])*ny)/depth};
       V rot=cross3(sub(p,base),j);
       float joint=link>=2?dot(cross3(sub(p,pivot),j),ya):0;
       a[0]=j.x;a[1]=j.y;a[2]=j.z;a[3]=rot.x;a[4]=rot.y;a[5]=rot.z;
       a[6]=link>=1?dot(rot,pa):0;a[7]=joint;
       const float *T=m+12*link;
       V xaxis=col(T,0),yaxis=col(T,1),zaxis=col(T,2),rel=sub(p,col(T,3));
       float px=dot(xaxis,rel),py=dot(yaxis,rel),pz=dot(zaxis,rel);
       float sx=px*dot(j,xaxis),sy=py*dot(j,yaxis),sz=pz*dot(j,zaxis);
       if(link==0)a[9]=sx+sy;
       if(link==1){
         float frac=fminf(1.f,fmaxf(0.f,px/pitchlength));
         a[10]=sy;a[11]=sz;a[22]=(2*frac-1)*sy;a[23]=(2*frac-1)*sz;
       }
       if(link==2)a[12]=sx+sy+sz;
       if(link>=3){
         float rate=link==3?rate1:rate2;
         a[8]=rate*dot(cross3(rel,j),zaxis)+slide*dot(col(m+24,1),j);
         float t=fminf(1.f,fmaxf(0.f,py/(link==3?jaw1:jaw2)));
         float l=fmaxf(0.f,1-fabsf(3*t-1));
         float h=fmaxf(0.f,1-fabsf(3*t-2));
         a[13]=sy;
         a[14]=sx*(1-t);a[15]=sz*(1-t);
         a[16]=sx*t;a[17]=sz*t;a[18]=l*sx;a[19]=l*sz;a[20]=h*sx;a[21]=h*sz;
       }
       a[24]=weight*nx*(u-K[2]);a[25]=weight*ny*(v-K[3]);
       a[26]=weight*nx;a[27]=weight*ny;
       a[28]=weight*sigma*tanhf(d/sigma);
    }
 }
}
