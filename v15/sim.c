/* Batched copy of the TRIAD-SC network simulator (triad/net.py step_net, triad/core.py step_chain) with the ordering
   rules B0 to B6 and an optional correction per node. One call advances every environment by one week. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define R 128
#define WARM 100
typedef struct {
  int B, n, na, W;
  const int *as, *ac, *al, *aj, *ann, *top, *tl, *ret, *ord;
  const double *D, *sup, *wp; const int *blk, *stall; const int *sc;
  const double *S, *aw, *ca, *ck; const int *wm, *cm; const double *unit;
  double *inv, *owed, *cb, *P, *X, *oo, *pinv, *y;
} Env;
static int cmp(const void *a, const void *b){ double x=*(double*)a, y=*(double*)b; return (x>y)-(x<y); }
static double med(const double *v, int m){ double a[16]; memcpy(a,v,m*sizeof(double)); qsort(a,m,sizeof(double),cmp); return m%2? a[m/2] : 0.5*(a[m/2-1]+a[m/2]); }
/* base orders (before the correction) of environment b at the start of week t */
static void base_orders(const Env *E, int b, int t, double *base){
  int n=E->n, na=E->na, W=E->W, s=E->sc[b]; const double *inv=E->inv+(size_t)b*n, *oo=E->oo+(size_t)b*n, *cb=E->cb+(size_t)b*n, *ow=E->owed+(size_t)b*na, *Y=E->y+(size_t)b*W;
  double p=E->wp[(size_t)s*W+t]; int trig=0;
  if(E->ca[b]>0 && t>=9) trig = Y[t-1] > E->ck[b]*med(Y+t-9,8)+1e-6;
  for(int k=0;k<n;k++){
    double in=0,out=0; for(int a=0;a<na;a++){ if(E->ac[a]==k) in+=ow[a]; if(E->as[a]==k) out+=ow[a]; }
    double ip=inv[k]+oo[k]+in-(E->ret[k]?cb[k]:out);
    double S=E->S[(size_t)b*n+k]; if(p>0 && E->wm[(size_t)b*n+k]) S+=E->aw[b]*E->unit[k]*p;
    double q=S-ip; if(q<0) q=0; if(trig && E->cm[(size_t)b*n+k]) q+=E->ca[b]*E->unit[k];
    base[k]=q;
  }
}
void ts_base(const Env *E, int t, double *base){ for(int b=0;b<E->B;b++) base_orders(E,b,t,base+(size_t)b*E->n); }
void ts_step(Env *E, int t, const double *delta, double *rows, double *cost, double *ords){
  int B=E->B, n=E->n, na=E->na, W=E->W; int r0=t%R;
  for(int b=0;b<B;b++){
    int s=E->sc[b]; size_t st=(size_t)s*W+t; const double *Dt=E->D+st*n, *su=E->sup+st*n; const int *bl=E->blk+st*na, *sl=E->stall+st*na;
    double *inv=E->inv+(size_t)b*n, *oo=E->oo+(size_t)b*n, *cb=E->cb+(size_t)b*n, *ow=E->owed+(size_t)b*na, *P=E->P+(size_t)b*na*R, *X=E->X+(size_t)b*n*R, *pv=E->pinv+(size_t)b*n;
    double q[64], bk[64], arr[64], ask[128]; base_orders(E,b,t,q);
    for(int k=0;k<n;k++){ double v=q[k]+(delta?delta[(size_t)b*n+k]*E->unit[k]:0.0); v=rint(v); if(v<0)v=0; if(v>60)v=60; q[k]=v; }
    for(int a=0;a<na;a++) if(sl[a]>0){ int ks=sl[a]; double *pa=P+(size_t)a*R; double tmp[R]; for(int d=0;d<R;d++) tmp[d]=pa[(t+d)%R]; for(int d=0;d<R;d++) pa[(t+d)%R]= d>=ks? tmp[d-ks]:0.0; for(int d=R-ks;d<R;d++) pa[(t+R-1)%R]+=tmp[d]; }
    for(int a=0;a<na;a++){ int c=E->ac[a]; double f=floor(q[c]/E->ann[a]); double rem=q[c]-f*E->ann[a]; ask[a]=f+(E->aj[a]<rem?1.0:0.0); }
    for(int i=0;i<n;i++){ int k=E->ord[i]; double ar=0;
      if(E->top[k]){ ar=X[(size_t)k*R+r0]; X[(size_t)k*R+r0]=0; } else for(int a=0;a<na;a++) if(E->ac[a]==k){ ar+=P[(size_t)a*R+r0]; P[(size_t)a*R+r0]=0; }
      oo[k]-=ar; arr[k]=ar; double av=inv[k]+ar;
      if(E->ret[k]){ double v=Dt[k]+cb[k]; if(v<=av){ inv[k]=av-v; cb[k]=0; bk[k]=0; } else { double sh=v*(v>0?av/v:0); cb[k]=v-sh; inv[k]=0; bk[k]=v-sh; } }
      else { double tot=0; for(int a=0;a<na;a++) if(E->as[a]==k) tot+=ask[a]+ow[a]; double fr= tot<=av?1.0:(tot>0?av/tot:0.0), sold=0;
        for(int a=0;a<na;a++) if(E->as[a]==k){ double v=ask[a]+ow[a], sh=v*fr; ow[a]=v-sh; int d=E->al[a]+bl[a]; if(d>R-1)d=R-1; P[(size_t)a*R+(t+d)%R]+=sh; oo[E->ac[a]]+=sh; sold+=sh; }
        inv[k]= tot<=av? av-sold:0.0; bk[k]=tot-sold; } }
    for(int k=0;k<n;k++) if(E->top[k]){ double z=q[k]*su[k]; X[(size_t)k*R+(t+E->tl[k])%R]+=z; oo[k]+=z; }
    double yy=0; for(int k=0;k<n;k++){ if(E->ret[k]) yy+=bk[k]; if(cost) cost[(size_t)b*n+k]=inv[k]+bk[k]; if(ords) ords[(size_t)b*n+k]=q[k]; }
    E->y[(size_t)b*W+t]=yy;
    if(rows) for(int k=0;k<n;k++){ double *x=rows+((size_t)b*n+k)*11; double seen=0, s1=0,s2=0,s3=0;
      if(E->ret[k]) seen=Dt[k]; else for(int a=0;a<na;a++) if(E->as[a]==k) seen+=ask[a];
      if(E->top[k]){ const double *z=X+(size_t)k*R; s1=z[(t+1)%R]; s2=z[(t+2)%R]; s3=z[(t+3)%R]; } else for(int a=0;a<na;a++) if(E->ac[a]==k){ const double *z=P+(size_t)a*R; s1+=z[(t+1)%R]; s2+=z[(t+2)%R]; s3+=z[(t+3)%R]; }
      double s4=oo[k]-s1-s2-s3; if(s4<1e-9)s4=0; x[0]=inv[k]; x[1]=bk[k]; x[2]=seen; x[3]=s1; x[4]=s2; x[5]=s3; x[6]=s4; x[7]=q[k]; x[8]=arr[k]; double g=q[k]-s4; x[9]=g>0?g:0; x[10]=fabs(inv[k]-pv[k]); }
    for(int k=0;k<n;k++) pv[k]=inv[k];
  }
}
/* whole episodes of a static rule: weekly cost after the warmup, late units, order moments */
void ts_run(Env *E, double *cost_mean, double *Xout){
  int B=E->B,n=E->n,W=E->W; double *c=malloc(sizeof(double)*B*n); double *rw= Xout?malloc(sizeof(double)*(size_t)B*n*11):NULL; memset(cost_mean,0,sizeof(double)*B);
  for(int t=0;t<W;t++){ ts_step(E,t,NULL,rw,c,NULL); if(t>=WARM) for(int b=0;b<B;b++) for(int k=0;k<n;k++) cost_mean[b]+=c[(size_t)b*n+k];
    if(Xout) for(int b=0;b<B;b++) memcpy(Xout+((size_t)b*W+t)*n*11, rw+(size_t)b*n*11, sizeof(double)*n*11); }
  for(int b=0;b<B;b++) cost_mean[b]/=(W-WARM); free(c); if(rw) free(rw);
}
/* resilience loss and recovery time per environment. ya: anchor backlog path; on: cluster onsets padded with -1 */
void ts_metrics(int B,int W,int m,const double *y,const double *ya,const int *on,const double *f,double *rl,double *rc,double *cl){
  for(int b=0;b<B;b++){ const double *Y=y+(size_t)b*W,*A=ya+(size_t)b*W; char *w=calloc(W,1); double sum=0; int cnt=0;
    for(int i=0;i<m;i++){ int o=on[(size_t)b*m+i]; if(cl) cl[(size_t)b*m+i]=-1; if(o<0||o-12<WARM||o+52>=W) continue; memset(w+o,1,52); double band=med(A+o-12,12)*1.05+1e-6; int im=-1; for(int t=o;t<o+52;t++) if(Y[t]>band){im=t;break;}
      double v; if(im<0) v=0; else { v=52; for(int t=im;t<=o+48;t++) if(Y[t]<=band&&Y[t+1]<=band&&Y[t+2]<=band&&Y[t+3]<=band){ v=t-o; break; } } sum+=v; cnt++; if(cl) cl[(size_t)b*m+i]=v; }
    double s=0; int c=0; for(int t=0;t<W;t++) if(w[t]){ double e=Y[t]-f[b]; if(e>0)s+=e; c++; } rl[b]=c?s/c:0.0; rc[b]=cnt?sum/cnt:NAN; free(w); }
}
