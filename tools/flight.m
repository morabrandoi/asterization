// Gravity between every pair of bodies on a whole page, for world.mjs. Mac only (Metal).
//
//   flight <folder> <threads>     then one command per line on stdin; answers one line of JSON each
//
// Bodies come in groups, one per letter. A group's own bodies pull on each other in small steps (`small` per big step),
// and on everyone else's once per big step. That is one leapfrog with one law throughout, so it runs backwards exactly.
// A page is 16,000 units deep and every near miss multiplies an error a hundredfold, so the graphics chip gets each place
// as two whole numbers, in steps of 2^-17 and 2^-32. Those subtract exactly, where its 32 bit numbers would not.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdatomic.h>
#include "letter.h"
typedef struct { int from, n, at, len, small, pens; } Group;      // its bodies, the big step its state is given at, its writing time in big steps, and small steps per big one; pens 0 is a free mass
static int N, G, K, T; static double dt, eps2; static Group *g; static double *q0, *v0, *m, *Q0, *V0; static double *X; static float *push;
static size_t *slot; static const char *dir; static Letter *L;
typedef struct { double *Q, *V, *AA; float *A; int *who, count, was, k; } Crowd;             // bodies in flight: places, velocities, their own group's pull, everyone else's, and which groups, at which big step
static Crowd C[2];                                       // forwards, and backwards
static id<MTLCommandQueue> queue; static id<MTLComputePipelineState> code; static id<MTLBuffer> source, target, spans, pulls;
typedef struct { int hi[3]; float m; short lo[4]; } Spot;     // where a body is, and its mass
static inline void put(Spot *s, const double *q) { for (int d = 0; d < 3; d++) { double x = q[d] * 0x1p17; x = x > 0x7ffffff0 ? 0x7ffffff0 : x < -0x7ffffff0 ? -0x7ffffff0 : x; double hi = rint(x); s->hi[d] = hi; s->lo[d] = rint((x - hi) * 0x1p15); } }
static NSString *SRC = @"#include <metal_stdlib>\nusing namespace metal;\nstruct Spot { packed_int3 hi; float m; short4 lo; };\n"
"static inline void add(thread float3 &s, const device Spot &o, int3 hi, int3 lo, float e) { float3 d = fma(float3(int3(o.lo.xyz) - lo), 0x1p-32f, float3(int3(o.hi) - hi) * 0x1p-17f); float r = rsqrt(fma(d.x, d.x, fma(d.y, d.y, fma(d.z, d.z, e)))); s = fma(d, o.m * (r * r * r), s); }\n"
"kernel void pull(device const Spot *b [[buffer(0)]], device const int2 *span [[buffer(1)]], device packed_float3 *a [[buffer(2)]], constant float2 &c [[buffer(3)]], device const Spot *at [[buffer(4)]], uint i [[thread_position_in_grid]]) {\n"
"  const int3 p = int3(at[i].hi), l = int3(at[i].lo.xyz); float3 s = 0; const float e = c.x; const int2 k = span[i]; const int ends[4] = { 0, k.x, k.y, int(c.y) };\n"
"  for (int g = 0; g < 4; g += 2) { int j = ends[g], z = ends[g + 1]; for (; j + 8 <= z; j += 8) { add(s, b[j], p, l, e); add(s, b[j+1], p, l, e); add(s, b[j+2], p, l, e); add(s, b[j+3], p, l, e); add(s, b[j+4], p, l, e); add(s, b[j+5], p, l, e); add(s, b[j+6], p, l, e); add(s, b[j+7], p, l, e); } for (; j < z; j++) add(s, b[j], p, l, e); }\n  a[i] = s;\n}";
static NSString *path(const char *f) { return [NSString stringWithFormat:@"%s/%s", dir, f]; }
static void slurp(const char *f, void *to, size_t bytes, size_t skip) { FILE *h = fopen(path(f).UTF8String, "rb"); fseek(h, skip, SEEK_SET); if (fread(to, 1, bytes, h) != bytes) { fprintf(stderr, "short %s\n", f); exit(1); } fclose(h); }
static void spill(const char *f, const void *a, size_t bytes) { FILE *h = fopen(path(f).UTF8String, "wb"); fwrite(a, 1, bytes, h); fclose(h); }
static void each(int n, void (^f)(int)) { __block atomic_int next = 0; dispatch_apply(T, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) { int i; while ((i = atomic_fetch_add(&next, 1)) < n) f(i); }); }

// What every other group does to the groups in these crowds, when everyone else is at x. Fills A.
static void outside(Crowd *c, double **x, int crowds, double strength) { @autoreleasepool {
  id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder]; [e setComputePipelineState:code]; float u[2] = { eps2, N }; [e setBytes:u length:8 atIndex:3]; int first[2], any = 0;
  for (int w = 0, n = 0; w < crowds; w++) {
    first[w] = n; if (!c[w].count) continue; Spot *b = (Spot *)source.contents + (size_t)w * N, *t = target.contents; int *sp = spans.contents; const double *y = x[w]; for (int i = 0; i < N; i++) put(b + i, y + 3 * i);
    for (int k = 0; k < c[w].count; k++) { const Group *o = g + c[w].who[k]; for (int j = o->from; j < o->from + o->n; j++, n++) { put(t + n, c[w].Q + 3 * j); sp[2*n] = o->from; sp[2*n+1] = o->from + o->n; } }
    [e setBuffer:source offset:sizeof(Spot) * w * N atIndex:0]; [e setBuffer:spans offset:8 * first[w] atIndex:1]; [e setBuffer:pulls offset:12 * first[w] atIndex:2]; [e setBuffer:target offset:sizeof(Spot) * first[w] atIndex:4]; [e dispatchThreads:MTLSizeMake(n - first[w], 1, 1) threadsPerThreadgroup:MTLSizeMake(code.threadExecutionWidth, 1, 1)]; any = 1;
  }
  [e endEncoding]; if (!any) return; [cb commit]; [cb waitUntilCompleted]; if (cb.error) { fprintf(stderr, "%s\n", cb.error.description.UTF8String); exit(1); }
  for (int w = 0; w < crowds; w++) { const float *p = (float *)pulls.contents + 3 * first[w]; for (int k = 0; k < c[w].count; k++) { const Group *o = g + c[w].who[k]; for (int d = 0; d < 3 * o->n; d++) c[w].A[3 * o->from + d] = p[d] * strength; p += 3 * o->n; } }
} }
static void inside(Crowd *c, const Group *o) {
  int n = o->n; const double *M = m + o->from, *q = c->Q + 3 * o->from; double *a = c->AA + 3 * o->from; memset(a, 0, 24 * n);
  for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) { double x = q[3*j] - q[3*i], y = q[3*j+1] - q[3*i+1], z = q[3*j+2] - q[3*i+2], r2 = x*x + y*y + z*z + eps2, f = 1 / (r2 * sqrt(r2)), fi = f * M[i], fj = f * M[j]; a[3*i] += x*fj; a[3*i+1] += y*fj; a[3*i+2] += z*fj; a[3*j] -= x*fi; a[3*j+1] -= y*fi; a[3*j+2] -= z*fi; }
}
// Half a big step of the outside pull, and a whole one of the group's own. way -1 runs it backwards.
static void kick(Crowd *c, const Group *o, int way) { for (int d = 3 * o->from; d < 3 * (o->from + o->n); d++) c->V[d] += way * dt / 2 * c->A[d]; }
// leg: which big step this is, counted from its earlier end. Once a letter has flown apart its steps need not be so small.
static void inner(Crowd *c, const Group *o, int way, int leg) {
  int fine = leg >= o->at - 45 && leg < o->at + o->len + 45 ? o->small : o->small > 5 ? 5 : o->small, a = 3 * o->from, b = a + 3 * o->n; double h = way * dt / fine, *Q = c->Q, *V = c->V, *AA = c->AA; if (o->n == 1) { for (int d = a; d < b; d++) Q[d] += way * dt * V[d]; return; }
  for (int s = 0; s < fine; s++) { for (int d = a; d < b; d++) { V[d] += h / 2 * AA[d]; Q[d] += h * V[d]; } inside(c, o); for (int d = a; d < b; d++) V[d] += h / 2 * AA[d]; }
}
static int up(const void *a, const void *b) { float x = *(float *)a, y = *(float *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) { @autoreleasepool {
  dir = argv[1]; T = atoi(argv[2]); int head[4]; double real[2]; slurp("meta.bin", head, 16, 0); slurp("meta.bin", real, 16, 16); N = head[0]; G = head[1]; K = head[2]; dt = real[0]; eps2 = real[1] * real[1];
  g = malloc(24 * G); slurp("meta.bin", g, 24 * G, 32); size_t all = (size_t)3 * N * (K + 1); X = calloc(all, 8); double **big[] = { &q0, &v0, &m, &Q0, &V0, &C[0].Q, &C[0].V, &C[0].AA, &C[1].Q, &C[1].V, &C[1].AA }; for (int i = 0; i < 11; i++) *big[i] = calloc(3 * N, 8); for (int w = 0; w < 2; w++) { C[w].A = calloc(3 * N, 4); C[w].who = malloc(4 * G); }
  slot = calloc(G + 1, sizeof(size_t)); for (int i = 0; i < G; i++) slot[i + 1] = slot[i] + 3 * (size_t)g[i].n * (g[i].len + 1); push = calloc(slot[G], 4); float *moved = calloc(G, 4), *order = malloc(4 * G);
  L = calloc(G, sizeof(Letter)); FILE *in = fopen(path("letters.bin").UTF8String, "rb");
  for (int i = 0; i < G; i++) {
    Letter *l = L + i; Group *o = g + i; if (!o->pens) { double b[7]; fread(b, 8, 7, in); memcpy(q0 + 3 * o->from, b, 24); memcpy(v0 + 3 * o->from, b + 3, 24); m[o->from] = b[6]; continue; }
    double b[5]; fread(b, 8, 5, in); l->x = b[0]; l->y = b[1]; l->z = b[2]; l->tau = b[3]; l->deep = b[4]; l->P = o->pens; l->K = o->n - o->pens; l->small = o->small; l->n = o->len * o->small; l->every = l->n / 200; l->D = 6 * l->P + 7 * l->K; l->soft = eps2 / l->z / l->z; l->lam = 1e-3; if (l->P > PENS || l->K > HEAVY) { fprintf(stderr, "letter %d too big\n", i); return 1; }
    size_t c = l->P * (size_t)(l->n + 1); l->th = malloc(8 * l->D); l->aim = malloc(16 * c); l->tan = malloc(16 * c); l->pace = malloc(8 * c); fread(l->th, 8, l->D, in); if (fread(l->aim, 16, c, in) != c) { fprintf(stderr, "short letters.bin\n"); return 1; } l->push = push + slot[i];
    for (int p = 0; p < l->P; p++) for (int k = 0; k <= l->n; k++) { const double *t = l->aim + 2 * (size_t)p * (l->n + 1); int A = k ? k - 1 : 0, B = k < l->n ? k + 1 : k; double x = (t[2*B] - t[2*A]) * l->n / (B - A), y = (t[2*B+1] - t[2*A+1]) * l->n / (B - A), s = hypot(x, y); size_t at = (size_t)p * (l->n + 1) + k; l->pace[at] = s; l->tan[2*at] = x / (s + 1e-9); l->tan[2*at+1] = y / (s + 1e-9); }
  } fclose(in);
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); queue = [dev newCommandQueue]; NSError *err = nil; id<MTLLibrary> lib = [dev newLibraryWithSource:SRC options:nil error:&err]; if (!lib) { fprintf(stderr, "%s\n", err.description.UTF8String); return 1; } code = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"pull"] error:&err];
  source = [dev newBufferWithLength:2 * sizeof(Spot) * N options:0]; target = [dev newBufferWithLength:2 * sizeof(Spot) * N options:0]; pulls = [dev newBufferWithLength:24 * N options:0]; spans = [dev newBufferWithLength:16 * N options:0];
  char line[256]; printf("{\"bodies\":%d,\"groups\":%d,\"steps\":%d}\n", N, G, K); fflush(stdout);
  while (fgets(line, sizeof line, stdin)) { @autoreleasepool {
    CFAbsoluteTime t = CFAbsoluteTimeGetCurrent(); char w[32] = ""; double s = 1; sscanf(line, "%31s %lf", w, &s);
    if (!strcmp(w, "fly")) {                                // every group from its own state, both ways in time, among everyone else as they last flew
      for (int i = 0; i < G; i++) if (g[i].pens) {            // from each letter's own size, place and time to the page's
        Letter *l = L + i; int a = g[i].from; unpack(l, l->th, q0 + 3 * a, v0 + 3 * a, m + a); double s = l->z / l->tau, w = l->z * l->z * l->z / l->tau / l->tau, o[3] = { l->x, l->y, l->deep };
        for (int b = a; b < a + g[i].n; b++) { m[b] *= w; for (int d = 0; d < 3; d++) { q0[3*b+d] = o[d] + l->z * q0[3*b+d]; v0[3*b+d] *= s; } }
      }
      Spot *b = source.contents; for (int i = 0; i < 2 * N; i++) b[i].m = m[i % N]; memset(moved, 0, 4 * G);
      C[0].count = C[1].count = 0;
      for (int step = 0; step <= K; step++) {                  // both ways at once, so the graphics chip is asked half as often
        double *x[2]; for (int w = 0; w < 2; w++) {
          Crowd *c = C + w; int k = c->k = w ? K - step : step, way = w ? -1 : 1; x[w] = X + (size_t)3 * N * k; c->was = c->count; if (c->count) each(c->count, ^(int i) { inner(c, g + c->who[i], way, w ? k : k - 1); });
          for (int i = 0; i < G; i++) if (g[i].at == k) { memcpy(c->Q + 3 * g[i].from, q0 + 3 * g[i].from, 24 * g[i].n); memcpy(c->V + 3 * g[i].from, v0 + 3 * g[i].from, 24 * g[i].n); inside(c, g + i); c->who[c->count++] = i; }
        }
        if (s > 0) outside(C, x, 2, s);
        for (int w = 0; w < 2; w++) { Crowd *c = C + w; double *y = x[w]; const int way = w ? -1 : 1, k = c->k; if (c->count) each(c->count, ^(int i) {
          const int id = c->who[i]; const Group *o = g + id; if (i < c->was) kick(c, o, way); int a = 3 * o->from, n = 3 * o->n; for (int d = a; d < a + n; d++) { float e = fabs(y[d] - c->Q[d]); if (e > moved[id]) moved[id] = e; y[d] = c->Q[d]; }
          if (way > 0 && k <= o->at + o->len) memcpy(push + slot[id] + (size_t)n * (k - o->at), c->A + a, 4 * n);
          if (way < 0 && !k) { memcpy(Q0 + a, c->Q + a, 8 * n); memcpy(V0 + a, c->V + a, 8 * n); } kick(c, o, way);
        }); }
      }
      for (int i = 0; i < G; i++) if (!g[i].at) { memcpy(Q0 + 3 * g[i].from, q0 + 3 * g[i].from, 24 * g[i].n); memcpy(V0 + 3 * g[i].from, v0 + 3 * g[i].from, 24 * g[i].n); }
      spill("push.bin", push, 4 * slot[G]); spill("moved.bin", moved, 4 * G); memcpy(order, moved, 4 * G); qsort(order, G, 4, up); printf("{\"moved\":[%g,%g,%g],\"s\":%.1f}\n", order[G / 2], order[G * 99 / 100], order[G - 1], CFAbsoluteTimeGetCurrent() - t);
    } else if (!strcmp(w, "fix")) {                         // every letter adjusts its own masses to the pull it last felt. s: how tight, then how firm, how good is good enough, most steps
      double firm = 1e-3, good = 0.002; int tries = 1; sscanf(line, "%*s %*f %lf %lf %d", &firm, &good, &tries); each(G, ^(int i) { if (g[i].pens) fix(L + i, s, firm, good, tries); });
      FILE *h = fopen(path("found.bin").UTF8String, "wb"); for (int i = 0; i < G; i++) if (g[i].pens) { fwrite(&L[i].rms, 8, 1, h); fwrite(&L[i].worst, 8, 1, h); fwrite(L[i].th, 8, L[i].D, h); } fclose(h); printf("{\"s\":%.1f}\n", CFAbsoluteTimeGetCurrent() - t);
    } else if (!strcmp(w, "take")) {                        // one letter takes over another's answer
      int to = 0, from = 0; sscanf(line, "%*s %d %d", &to, &from); memcpy(L[to].th, L[from].th, 8 * L[to].D); L[to].lam = 1e-3; printf("{}\n");
    } else if (!strcmp(w, "move")) {                        // one letter to another depth, which the front cannot see
      int i = 0; double z = 0; sscanf(line, "%*s %d %lf", &i, &z); L[i].deep = z; printf("{}\n");
    } else if (!strcmp(w, "vary")) {                        // one letter with its masses at other speeds: twice as fast needs twice as heavy. `fix` then touches it up
      int i = 0, seed = 0; sscanf(line, "%*s %d %d", &i, &seed); srand48(seed); for (int k = 0; k < L[i].K; k++) { double f = exp((drand48() - 0.4) * 0.5), *a = L[i].th + 6 * L[i].P + 7 * k; a[5] *= f; a[6] += log(f); } L[i].lam = 1e-3; printf("{}\n");
    } else if (!strcmp(w, "run")) {                         // the real thing: one start, everything at once, forward only
      FILE *h = fopen(path("run.bin").UTF8String, "wb"); double far = 0, sum = 0; Crowd *c = C; float *x = malloc(12 * N); memcpy(c->Q, Q0, 24 * N); memcpy(c->V, V0, 24 * N); c->count = G; for (int i = 0; i < G; i++) c->who[i] = i;
      FILE *b = fopen(path("start.bin").UTF8String, "wb"); fwrite(c->Q, 24, N, b); fwrite(c->V, 24, N, b); fwrite(m, 8, N, b); fclose(b); each(G, ^(int i) { inside(c, g + i); });
      for (int k = 0; k <= K; k++) { if (k) each(G, ^(int i) { inner(c, g + i, 1, k - 1); }); for (int i = 0; i < 3 * N; i++) { x[i] = c->Q[i]; double e = fabs(c->Q[i] - X[(size_t)3 * N * k + i]); sum += e; if (e > far) far = e; } outside(c, &c->Q, 1, 1); each(G, ^(int i) { if (k) kick(c, g + i, 1); kick(c, g + i, 1); }); fwrite(x, 12, N, h); }
      fclose(h); free(x); printf("{\"apart\":[%g,%g],\"s\":%.1f}\n", sum / all, far, CFAbsoluteTimeGetCurrent() - t);
    } else break; fflush(stdout);
  } }
} return 0; }
