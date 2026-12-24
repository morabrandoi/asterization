// Gravity between every pair of bodies on a whole page, for world.mjs. Mac only (Metal).
//
//   flight <folder> <threads> <passes>
//
// Bodies come in groups, one per letter. While a letter is being written it is on its own: its bodies pull on each other in
// small steps (`small` per big step), and it neither feels anything else nor is felt. At every other moment there is one
// gravity for everybody, a gentler one: `pull` times as hard, and softer up close. Every step is a leapfrog, so it runs
// backwards.
//
// What is known is each letter as its writing starts. So every letter flies from there, both ways in time, among the others.
// Where the others are is only known from the pass before, except for those already flying, so do it again until it stops
// changing. Then nothing is left of the passes: put everyone where they are at t = 0, let go, and record what happens.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdatomic.h>
typedef struct { int from, n, at, len, small; } Group;      // its bodies, the big step its state is given at, its writing time in big steps, and small steps per big one; len 0 is a free mass
static int N, G, K, T; static double dt, far2, pull, *soft2; static Group *g; static double *q0, *v0, *m, *Q0, *V0, *X; static const char *dir;
typedef struct { double *Q, *V, *AA; float *A; int *who, count, was, k; } Crowd;      // bodies in flight: places, velocities, the pull of their own letter while it is written, everybody's pull the rest of the time, and which groups, at which big step
static Crowd C[2];                                       // forwards, and backwards
static id<MTLCommandQueue> queue; static id<MTLComputePipelineState> code; static id<MTLBuffer> source, target, pulls;
typedef struct { int hi[3]; float m; short lo[4]; } Spot;     // where a body is, as whole numbers of 2^-17 and 2^-32, which subtract exactly, and its mass
static inline void put(Spot *s, const double *q) { for (int d = 0; d < 3; d++) { double x = q[d] * 0x1p17; x = x > 0x7ffffff0 ? 0x7ffffff0 : x < -0x7ffffff0 ? -0x7ffffff0 : x; double hi = rint(x); s->hi[d] = hi; s->lo[d] = rint((x - hi) * 0x1p15); } }
static NSString *SRC = @"#include <metal_stdlib>\nusing namespace metal;\nstruct Spot { packed_int3 hi; float m; short4 lo; };\n"
"static inline void add(thread float3 &s, const device Spot &o, int3 hi, int3 lo, float e) { float3 d = fma(float3(int3(o.lo.xyz) - lo), 0x1p-32f, float3(int3(o.hi) - hi) * 0x1p-17f); float r = rsqrt(fma(d.x, d.x, fma(d.y, d.y, fma(d.z, d.z, e)))); s = fma(d, o.m * (r * r * r), s); }\n"
"kernel void pull(device const Spot *b [[buffer(0)]], device const Spot *at [[buffer(1)]], device packed_float3 *a [[buffer(2)]], constant float2 &c [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
"  const int3 p = int3(at[i].hi), l = int3(at[i].lo.xyz); float3 s = 0; const float e = c.x; const int z = int(c.y); int j = 0;\n"
"  for (; j + 8 <= z; j += 8) { add(s, b[j], p, l, e); add(s, b[j+1], p, l, e); add(s, b[j+2], p, l, e); add(s, b[j+3], p, l, e); add(s, b[j+4], p, l, e); add(s, b[j+5], p, l, e); add(s, b[j+6], p, l, e); add(s, b[j+7], p, l, e); } for (; j < z; j++) add(s, b[j], p, l, e);\n  a[i] = s;\n}";
static FILE *file(const char *f, const char *how) { FILE *h = fopen([NSString stringWithFormat:@"%s/%s", dir, f].UTF8String, how); if (!h) { fprintf(stderr, "no %s\n", f); exit(1); } return h; }
static void slurp(FILE *h, void *to, size_t bytes) { if (fread(to, 1, bytes, h) != bytes) { fprintf(stderr, "short file\n"); exit(1); } }
static void each(int n, void (^f)(int)) { __block atomic_int next = 0; dispatch_apply(T, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) { int i; while ((i = atomic_fetch_add(&next, 1)) < n) f(i); }); }
static int alone(const Group *o, int k) { return o->len && k >= o->at && k <= o->at + o->len; }

// The shared gravity on the groups in these crowds, when everybody is at x. Fills A.
static void shared(Crowd *c, double **x, int crowds) { @autoreleasepool {
  id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder]; [e setComputePipelineState:code]; float u[2] = { far2, N }; [e setBytes:u length:8 atIndex:3]; int first[2], any = 0;
  for (int w = 0, n = 0; w < crowds; w++) {
    first[w] = n; if (!c[w].count) continue; Spot *b = (Spot *)source.contents + (size_t)w * N, *t = target.contents; const double *y = x[w];
    for (int i = 0; i < G; i++) { const int off = alone(g + i, c[w].k); for (int j = g[i].from; j < g[i].from + g[i].n; j++) { put(b + j, y + 3 * j); b[j].m = off ? 0 : m[j]; } }
    for (int k = 0; k < c[w].count; k++) { const Group *o = g + c[w].who[k]; for (int j = o->from; j < o->from + o->n; j++, n++) put(t + n, c[w].Q + 3 * j); }
    [e setBuffer:source offset:sizeof(Spot) * w * N atIndex:0]; [e setBuffer:pulls offset:12 * first[w] atIndex:2]; [e setBuffer:target offset:sizeof(Spot) * first[w] atIndex:1]; [e dispatchThreads:MTLSizeMake(n - first[w], 1, 1) threadsPerThreadgroup:MTLSizeMake(code.threadExecutionWidth, 1, 1)]; any = 1;
  }
  [e endEncoding]; if (!any) return; [cb commit]; [cb waitUntilCompleted]; if (cb.error) { fprintf(stderr, "%s\n", cb.error.description.UTF8String); exit(1); }
  for (int w = 0; w < crowds; w++) { const float *p = (float *)pulls.contents + 3 * first[w]; for (int k = 0; k < c[w].count; k++) { const Group *o = g + c[w].who[k]; const double s = alone(o, c[w].k) ? 0 : pull; for (int d = 0; d < 3 * o->n; d++) c[w].A[3 * o->from + d] = p[d] * s; p += 3 * o->n; } }
} }
static void own(Crowd *c, const Group *o) {
  int n = o->n; const double *M = m + o->from, *q = c->Q + 3 * o->from, e2 = soft2[o - g]; double *a = c->AA + 3 * o->from; memset(a, 0, 24 * n);
  for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) { double x = q[3*j] - q[3*i], y = q[3*j+1] - q[3*i+1], z = q[3*j+2] - q[3*i+2], r2 = x*x + y*y + z*z + e2, f = 1 / (r2 * sqrt(r2)), fi = f * M[i], fj = f * M[j]; a[3*i] += x*fj; a[3*i+1] += y*fj; a[3*i+2] += z*fj; a[3*j] -= x*fi; a[3*j+1] -= y*fi; a[3*j+2] -= z*fi; }
}
// Half a big step of the shared pull, and a whole one of moving. way -1 runs it backwards.
static void kick(Crowd *c, const Group *o, int way) { for (int d = 3 * o->from; d < 3 * (o->from + o->n); d++) c->V[d] += way * dt / 2 * c->A[d]; }
static void move(Crowd *c, const Group *o, int way, int leg) {      // leg: which big step this is, counted from its earlier end
  const int a = 3 * o->from, b = a + 3 * o->n; double *Q = c->Q, *V = c->V, *AA = c->AA; if (leg < o->at || leg >= o->at + o->len) { for (int d = a; d < b; d++) Q[d] += way * dt * V[d]; return; }
  const double h = way * dt / o->small; own(c, o); for (int s = 0; s < o->small; s++) { for (int d = a; d < b; d++) { V[d] += h / 2 * AA[d]; Q[d] += h * V[d]; } own(c, o); for (int d = a; d < b; d++) V[d] += h / 2 * AA[d]; }
}
static void copy(double *Q, double *V, const double *q, const double *v, const Group *o) { memcpy(Q + 3 * o->from, q + 3 * o->from, 24 * o->n); memcpy(V + 3 * o->from, v + 3 * o->from, 24 * o->n); }
static int up(const void *a, const void *b) { float x = *(float *)a, y = *(float *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) { @autoreleasepool {
  dir = argv[1]; T = atoi(argv[2]); const int passes = atoi(argv[3]); int head[4]; double real[4]; FILE *in = file("page.bin", "rb"); slurp(in, head, 16); slurp(in, real, 32); N = head[0]; G = head[1]; K = head[2]; dt = real[0]; far2 = real[1] * real[1]; pull = real[2];
  g = malloc(sizeof(Group) * G); soft2 = malloc(8 * G); slurp(in, g, sizeof(Group) * G); slurp(in, soft2, 8 * G); for (int i = 0; i < G; i++) soft2[i] *= soft2[i];
  const size_t all = (size_t)3 * N * (K + 1); X = calloc(all, 8); double **big[] = { &q0, &v0, &m, &Q0, &V0, &C[0].Q, &C[0].V, &C[0].AA, &C[1].Q, &C[1].V, &C[1].AA }; for (int i = 0; i < 11; i++) *big[i] = calloc(3 * N, 8); for (int w = 0; w < 2; w++) { C[w].A = calloc(3 * N, 4); C[w].who = malloc(4 * G); }
  slurp(in, q0, 24 * N); slurp(in, v0, 24 * N); slurp(in, m, 8 * N); fclose(in); float *moved = calloc(G, 4);
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); queue = [dev newCommandQueue]; NSError *err = nil; id<MTLLibrary> lib = [dev newLibraryWithSource:SRC options:nil error:&err]; if (!lib) { fprintf(stderr, "%s\n", err.description.UTF8String); return 1; } code = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"pull"] error:&err];
  source = [dev newBufferWithLength:2 * sizeof(Spot) * N options:0]; target = [dev newBufferWithLength:2 * sizeof(Spot) * N options:0]; pulls = [dev newBufferWithLength:24 * N options:0];
  for (int pass = 0; pass <= passes; pass++) {             // the first is each letter by itself, so that there is something to go by
    CFAbsoluteTime t = CFAbsoluteTimeGetCurrent(); memset(moved, 0, 4 * G); C[0].count = C[1].count = 0;
    for (int step = 0; step <= K; step++) {                // both ways at once, so the graphics chip is asked half as often
      double *x[2]; for (int w = 0; w < 2; w++) {
        Crowd *c = C + w; const int k = c->k = w ? K - step : step, way = w ? -1 : 1; x[w] = X + (size_t)3 * N * k; c->was = c->count; if (c->count) each(c->count, ^(int i) { move(c, g + c->who[i], way, w ? k : k - 1); });
        for (int i = 0; i < G; i++) if (g[i].at == k) { copy(c->Q, c->V, q0, v0, g + i); c->who[c->count++] = i; }
        for (int i = 0; i < c->count; i++) { const int id = c->who[i]; for (int d = 3 * g[id].from; d < 3 * (g[id].from + g[id].n); d++) { float e = fabs(x[w][d] - c->Q[d]); if (e > moved[id]) moved[id] = e; x[w][d] = c->Q[d]; } }
      }
      if (pass) shared(C, x, 2); else for (int w = 0; w < 2; w++) memset(C[w].A, 0, 12 * N);
      for (int w = 0; w < 2; w++) { Crowd *c = C + w; const int way = w ? -1 : 1; for (int i = 0; i < c->count; i++) { const Group *o = g + c->who[i]; if (i < c->was) kick(c, o, way); if (w && !c->k) copy(Q0, V0, c->Q, c->V, o); kick(c, o, way); } }
    }
    int still = 0; for (int i = 0; i < G; i++) still += moved[i] > 0.3; qsort(moved, G, 4, up); if (!pass) continue; printf("pass %d: middle %.2g, 99%% %.2g, most %.2g, %d still moving, %.0fs\n", pass, moved[G / 2], moved[G * 99 / 100], moved[G - 1], still, CFAbsoluteTimeGetCurrent() - t); fflush(stdout); if (moved[G * 99 / 100] < 1e-4) break;
  }
  // The real thing: one start, everyone at once, forward only.
  FILE *h = file("run.bin", "wb"); Crowd *c = C; float *x = malloc(12 * N); memcpy(c->Q, Q0, 24 * N); memcpy(c->V, V0, 24 * N); c->count = G; for (int i = 0; i < G; i++) c->who[i] = i;
  for (int k = 0; k <= K; k++) { c->k = k; if (k) each(G, ^(int i) { move(c, g + i, 1, k - 1); }); for (int i = 0; i < 3 * N; i++) x[i] = c->Q[i]; fwrite(x, 12, N, h); shared(c, &c->Q, 1); each(G, ^(int i) { if (k) kick(c, g + i, 1); kick(c, g + i, 1); }); }
  fclose(h);
} return 0; }
