// One letter's solver, for flight.m: the twin of problem() in viewer/solver.js without the springs, and with everyone
// else's pull (push, given at every big step) added in. Lengths in the letter's own x-heights, time in its own writing time.
//
// th: for each pen its place and velocity; for each mass where and when it crosses the page, its velocity, and the log of
// its mass. Derivatives of every body with respect to all of these are flown along with the bodies (hq, pq).
typedef struct { int P, K, n, every, small, D; double x, y, z, tau, deep, soft, lam, rms, worst; double *th, *aim, *tan, *pace; const float *push; } Letter;
enum { PENS = 16, HEAVY = 52 };
#define PEN 1e-3
static void unpack(const Letter *l, const double *th, double *q, double *v, double *m) {
  int P = l->P; for (int p = 0; p < P; p++) { m[p] = PEN; for (int d = 0; d < 3; d++) { q[3*p+d] = th[6*p+d]; v[3*p+d] = th[6*p+3+d]; } }
  for (int k = 0; k < l->K; k++) { const double *h = th + 6*P + 7*k; int b = P + k; m[b] = exp(h[6]); for (int d = 0; d < 3; d++) { v[3*b+d] = h[3+d]; q[3*b+d] = (d < 2 ? h[d] : 0) - h[3+d] * h[2]; } }
}
typedef float S;                                          // derivatives only steer the search, so single precision will do
static void axpy(S *restrict a, const S *restrict b, S s, int n) { for (int i = 0; i < n; i++) a[i] += s * b[i]; }
typedef struct { double *HH, *g, *own, *ownG, *hh, *hg, *L; S *hq, *hu, *ha, *pq, *pu, *pa, *before; } Room;
static Room room(int P, int K) { size_t H = 7*K, W = H + 6, D = 6*P + H; Room r; r.HH = malloc(8*D*D); r.L = malloc(8*D*D); r.g = malloc(8*D); r.own = malloc(8*P*W*W); r.ownG = malloc(8*P*W); r.hh = malloc(8*H*H); r.hg = malloc(8*H); r.hq = malloc(12*K*H); r.hu = malloc(12*K*H); r.ha = malloc(12*K*H); r.pq = malloc(12*P*W); r.pu = malloc(12*P*W); r.pa = malloc(12*P*W); r.before = malloc(4*P*W); return r; }
static void leave(Room *r) { void **a = (void **)r; for (size_t i = 0; i < sizeof *r / sizeof *a; i++) free(a[i]); }
static void outer(double *M, double *G, int w, const S *r, double value) { for (int i = 0; i < w; i++) { double x = r[i]; if (x == 0) continue; G[i] += x * value; double *m = M + (size_t)i * w; for (int j = i; j < w; j++) m[j] += x * r[j]; } }

static void gravity(const Letter *l, const double *q, const double *m, double *a, int step, Room *r) {
  int P = l->P, K = l->K, N = P + K, H = 7*K, W = H + 6; double e2 = l->soft;
  if (l->push && step % l->small == 0) { const float *f = l->push + 3 * N * (step / l->small); double s = l->small * l->tau * l->tau / l->z; for (int d = 0; d < 3*N; d++) a[d] = s * f[d]; } else memset(a, 0, 24 * N);
  for (int i = 0; i < N; i++) for (int j = i + 1; j < N; j++) { double x = q[3*j]-q[3*i], y = q[3*j+1]-q[3*i+1], z = q[3*j+2]-q[3*i+2], r2 = x*x+y*y+z*z+e2, f = 1/(r2*sqrt(r2)), fi = f*m[i], fj = f*m[j]; a[3*i] += x*fj; a[3*i+1] += y*fj; a[3*i+2] += z*fj; a[3*j] -= x*fi; a[3*j+1] -= y*fi; a[3*j+2] -= z*fi; }
  if (!r) return; S *hq = r->hq, *ha = r->ha, *pq = r->pq, *pa = r->pa; memset(ha, 0, 12*(size_t)K*H); memset(pa, 0, 12*(size_t)P*W);
  for (int i = 0; i < K; i++) for (int j = i + 1; j < K; j++) {
    const double *I = q + 3*(P+i), *J = q + 3*(P+j); S dx = J[0]-I[0], dy = J[1]-I[1], dz = J[2]-I[2], r2 = dx*dx+dy*dy+dz*dz+e2, f = 1/(r2*sqrtf(r2)), w = 3/r2, mi = m[P+i], mj = m[P+j];
    const S *restrict qx = hq + 3*i*H, *restrict Qx = hq + 3*j*H; S *restrict ax = ha + 3*i*H, *restrict Ax = ha + 3*j*H;
    for (int k = 0; k < H; k++) { S ex = Qx[k]-qx[k], ey = Qx[H+k]-qx[H+k], ez = Qx[2*H+k]-qx[2*H+k], s = w*(dx*ex+dy*ey+dz*ez), gx = f*(ex-s*dx), gy = f*(ey-s*dy), gz = f*(ez-s*dz); ax[k] += mj*gx; ax[H+k] += mj*gy; ax[2*H+k] += mj*gz; Ax[k] -= mi*gx; Ax[H+k] -= mi*gy; Ax[2*H+k] -= mi*gz; }
    int li = 7*i+6, lj = 7*j+6; S fi = f*mi, fj = f*mj; ax[lj] += fj*dx; ax[H+lj] += fj*dy; ax[2*H+lj] += fj*dz; Ax[li] -= fi*dx; Ax[H+li] -= fi*dy; Ax[2*H+li] -= fi*dz;
  }
  for (int p = 0; p < P; p++) for (int j = 0; j < K; j++) {
    const double *I = q + 3*p, *J = q + 3*(P+j); S dx = J[0]-I[0], dy = J[1]-I[1], dz = J[2]-I[2], r2 = dx*dx+dy*dy+dz*dz+e2, f = m[P+j]/(r2*sqrtf(r2)), w = 3/r2; const S *restrict x = pq + 3*p*W, *restrict h = hq + 3*j*H - 6; S *restrict A = pa + 3*p*W;
    for (int k = 0; k < 6; k++) { S ex = -x[k], ey = -x[W+k], ez = -x[2*W+k], s = w*(dx*ex+dy*ey+dz*ez); A[k] += f*(ex-s*dx); A[W+k] += f*(ey-s*dy); A[2*W+k] += f*(ez-s*dz); }
    for (int k = 6; k < W; k++) { S ex = h[k]-x[k], ey = h[H+k]-x[W+k], ez = h[2*H+k]-x[2*W+k], s = w*(dx*ex+dy*ey+dz*ez); A[k] += f*(ex-s*dx); A[W+k] += f*(ey-s*dy); A[2*W+k] += f*(ez-s*dz); }
    int o = 6 + 7*j + 6; A[o] += f*dx; A[W+o] += f*dy; A[2*W+o] += f*dz;
  }
}
// How badly th does. With r, also the least-squares matrix and slope in r->HH and r->g. off: how far the line is from the letter.
static double score(const Letter *l, const double *th, double fit, Room *r, double *off) {
  int P = l->P, K = l->K, N = P + K, H = 7*K, W = H + 6, D = l->D, n = l->n, every = l->every; double dt = 1.0 / n, cost = 0, q[3*(PENS+HEAVY)], v[3*(PENS+HEAVY)], m[PENS+HEAVY], a[3*(PENS+HEAVY)], en0[PENS], sum = 0, worst = 0; S row[7*HEAVY+6], hr[7*HEAVY]; int count = 0; memset(en0, 0, sizeof en0);
  unpack(l, th, q, v, m);
  if (r) {
    memset(r->HH, 0, 8*(size_t)D*D); memset(r->g, 0, 8*D); memset(r->own, 0, 8*(size_t)P*W*W); memset(r->ownG, 0, 8*P*W); memset(r->hh, 0, 8*(size_t)H*H); memset(r->hg, 0, 8*H); memset(r->hq, 0, 12*(size_t)K*H); memset(r->hu, 0, 12*(size_t)K*H); memset(r->pq, 0, 12*P*W); memset(r->pu, 0, 12*P*W); memset(r->before, 0, 4*P*W);
    for (int j = 0; j < K; j++) { const double *h = th + 6*P + 7*j; for (int d = 0; d < 3; d++) { S *x = r->hq + (3*j+d)*H + 7*j, *u = r->hu + (3*j+d)*H + 7*j; if (d < 2) x[d] = 1; x[2] = -h[3+d]; x[3+d] = -h[2]; u[3+d] = 1; } }
    for (int p = 0; p < P; p++) for (int d = 0; d < 3; d++) { r->pq[(3*p+d)*W+d] = 1; r->pu[(3*p+d)*W+3+d] = 1; }
  }
#define ROW(p, value) do { double z_ = (value); cost += z_*z_; if (r) outer(r->own + (size_t)(p)*W*W, r->ownG + (p)*W, W, row, z_); } while (0)
  gravity(l, q, m, a, 0, r);
  for (int i = 0; i < n; i++) {
    for (int d = 0; d < 3*N; d++) { v[d] += dt/2*a[d]; q[d] += dt*v[d]; }
    if (r) { axpy(r->hu, r->ha, dt/2, 3*K*H); axpy(r->hq, r->hu, dt, 3*K*H); axpy(r->pu, r->pa, dt/2, 3*P*W); axpy(r->pq, r->pu, dt, 3*P*W); }
    gravity(l, q, m, a, i + 1, r); for (int d = 0; d < 3*N; d++) v[d] += dt/2*a[d]; if (r) { axpy(r->hu, r->ha, dt/2, 3*K*H); axpy(r->pu, r->pa, dt/2, 3*P*W); }
    int line = i % every == 0;
    for (int p = 0; p < P; p++) {
      const double *T = l->aim + 2*(size_t)p*(n+1) + 2*(i+1), *t = l->tan + 2*(size_t)p*(n+1) + 2*(i+1); double tx = t[0], ty = t[1], ex = q[3*p]-T[0], ey = q[3*p+1]-T[1], en = ey*tx-ex*ty; const S *X = r ? r->pq + 3*p*W : 0, *Y = X + W, *Z = Y + W; S *B = r ? r->before + p*W : 0;
      if (off && i % 5 == 4) { double e = i == n-1 ? hypot(ex, ey) : fabs(en); sum += e*e; count++; if (e > worst) worst = e; }
      if (off && !i) worst = fmax(worst, 0.4*hypot(ex, ey));      // a stroke that starts early or late along its own line shows less than one that strays
      if (line) { if (r) for (int w = 0; w < W; w++) row[w] = fit*(Y[w]*tx-X[w]*ty); ROW(p, fit*en); if (r) for (int w = 0; w < W; w++) row[w] = 0.4*(X[w]*tx+Y[w]*ty); ROW(p, 0.4*(ex*tx+ey*ty)); }
      if (i > 0 && (i-1) % every == 0) { double s = 0.02*fit*n/(l->pace[(size_t)p*(n+1)+i]+0.3); if (r) for (int w = 0; w < W; w++) row[w] = s*(Y[w]*tx-X[w]*ty-B[w]); ROW(p, s*(en-en0[p])); }
      en0[p] = en; if (r && line) for (int w = 0; w < W; w++) B[w] = Y[w]*tx-X[w]*ty;
      if (i % (n/60) == 0) { if (r) for (int w = 0; w < W; w++) row[w] = 0.01*Z[w]; ROW(p, 0.01*q[3*p+2]); }
      if (i == n-1 || !i) for (int d = 0; d < 2; d++) { double s = 2*fit; if (r) for (int w = 0; w < W; w++) row[w] = s*X[d*W+w]; ROW(p, s*(d ? ey : ex)); }
    }
    if (line) {                                          // keep masses off each other and off the pens
      double all = 1e-16; memset(hr, 0, 4*H);
      for (int x = 0; x < K; x++) for (int y = x+1; y < K; y++) { const double *X = q+3*(P+x), *Y = q+3*(P+y); double dx = X[0]-Y[0], dy = X[1]-Y[1], dz = X[2]-Y[2], u = 1-(dx*dx+dy*dy+dz*dz)/0.0256; if (u <= 0) continue; all += u*u; if (r) { double s = -2*u/0.0256; const S *A = r->hq+3*x*H, *B = r->hq+3*y*H; for (int w = 0; w < H; w++) hr[w] += s*(dx*(A[w]-B[w])+dy*(A[H+w]-B[H+w])+dz*(A[2*H+w]-B[2*H+w])); } }
      if (all > 1e-12) { double z = sqrt(all); cost += 0.01*all; if (r) { for (int w = 0; w < H; w++) hr[w] *= 0.1/z; outer(r->hh, r->hg, H, hr, 0.1*z); } }
      for (int p = 0; p < P; p++) for (int y = 0; y < K; y++) { const double *X = q+3*p, *Y = q+3*(P+y); double dx = Y[0]-X[0], dy = Y[1]-X[1], dz = Y[2]-X[2], u = 1-(dx*dx+dy*dy+dz*dz)/0.0049; if (u <= 0) continue; if (r) { double s = -0.2/0.0049; const S *A = r->pq+3*p*W, *B = r->hq+3*y*H-6; for (int w = 0; w < W; w++) row[w] = s*(dx*((w<6?0:B[w])-A[w])+dy*((w<6?0:B[H+w])-A[W+w])+dz*((w<6?0:B[2*H+w])-A[2*W+w])); } ROW(p, 0.1*u); }
    }
  }
#undef ROW
  for (int j = 0; j < K; j++) { int i = 6*P+7*j+6; double hi = th[i]-log(20), lo = log(0.15)-th[i], x = 0.1*fmax(fmax(hi, lo), 0); cost += x*x; if (r && x > 0) { r->HH[(size_t)i*D+i] += 0.01; r->g[i] += (hi > 0 ? 0.1 : -0.1)*x; } }
  if (r) {
#define AT(p, w) ((w) < 6 ? 6*(p)+(w) : 6*P+(w)-6)
    for (int p = 0; p < P; p++) for (int i = 0; i < W; i++) { size_t I = AT(p, i); r->g[I] += r->ownG[p*W+i]; for (int j = i; j < W; j++) r->HH[I*D+AT(p, j)] += r->own[(size_t)p*W*W+(size_t)i*W+j]; }
#undef AT
    for (int i = 0; i < H; i++) { r->g[6*P+i] += r->hg[i]; for (int j = i; j < H; j++) r->HH[(size_t)(6*P+i)*D+6*P+j] += r->hh[(size_t)i*H+j]; }
  }
  if (off) { off[0] = sqrt(sum / count); off[1] = worst; } return cost;
}
static int step(Room *r, int D, double lam, const double *th, double *x) {      // Cholesky; HH holds the upper triangle
  double *L = r->L;
  for (int j = 0; j < D; j++) for (int i = j; i < D; i++) { double s = r->HH[(size_t)j*D+i] + (i == j ? lam*(r->HH[(size_t)j*D+j]+1e-9) : 0); const double *a = L+(size_t)i*D, *b = L+(size_t)j*D; for (int k = 0; k < j; k++) s -= a[k]*b[k]; if (i == j) { if (!(s > 0)) return 0; L[(size_t)i*D+j] = sqrt(s); } else L[(size_t)i*D+j] = s/L[(size_t)j*D+j]; }
  for (int i = 0; i < D; i++) { double s = -r->g[i]; for (int k = 0; k < i; k++) s -= L[(size_t)i*D+k]*x[k]; x[i] = s/L[(size_t)i*D+i]; }
  for (int i = D-1; i >= 0; i--) { double s = x[i]; for (int k = i+1; k < D; k++) s -= L[(size_t)k*D+i]*x[k]; x[i] = s/L[(size_t)i*D+i]; } for (int i = 0; i < D; i++) x[i] += th[i]; return 1;
}
// Up to `tries` Levenberg-Marquardt steps. firm: how strongly to prefer changing nothing that does not matter. Leaves how far off it was before.
static void fix(Letter *l, double fit, double firm, double good, int tries) {
  double off[2]; score(l, l->th, fit, 0, off); l->rms = off[0]; l->worst = off[1]; if (off[0] < good && off[1] < 4*good) return;
  Room r = room(l->P, l->K); double *next = malloc(8*l->D); if (l->lam > 1) l->lam = 1;
  for (int t = 0; t < tries; t++) { double cost = score(l, l->th, fit, &r, 0); for (int d = 0; d < l->D; d++) r.HH[(size_t)d*l->D+d] += firm; int ok = 0; for (int j = 0; j < 7 && !ok; j++) { double now = step(&r, l->D, l->lam, l->th, next) ? score(l, next, fit, 0, 0) : NAN; if (now < cost) { memcpy(l->th, next, 8*l->D); l->lam = fmax(l->lam/6, 1e-9); ok = 1; } else l->lam *= 6; } if (!ok) break; }
  free(next); leave(&r);
}
