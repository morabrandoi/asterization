// Gravity between every pair of bodies on a whole page, for world.mjs. Mac only (Metal).
//
//   flight <folder> <threads>
//
// Bodies come in groups, one per letter, and then the specks that fill the sky, one each. Before its writing starts a letter is out among everybody who is not being written yet: one gravity for all of them, as
// strong as its own but softer up close. From when its writing starts it is on its own, for good: its bodies pull on each other in small steps, and it neither feels
// anybody else nor is felt. It is written, it is read, and it drifts apart.
//
// What is known is each letter as its writing starts. How it goes on from there is a matter of letting go. And so is how it got there: nobody comes back from being written, so at any moment
// everybody still out there has yet to start, and where each of them starts is known. So run time backwards from the end of the page, and let each letter in as its writing starts. That is all of
// it: one run, nothing to guess. Every step is a leapfrog, and adds whole multiples of a tiny length and speed, so it runs both ways to the last bit.
//
// A speck can be known at any moment: it joins the run backwards there, and in the run forwards it just goes on, feeling everybody out there. Most weigh nothing. Those that weigh something pull on everybody up to that moment, and on nobody after it,
// or the letters that had joined by then would have been somewhere else.
//
// Then the real thing: put everyone where that left them, let go, and record what happens.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdatomic.h>
typedef struct { int from, n, at, len, steps; } Group;      // its bodies, the big step its writing starts at, over how many big steps its clock is slowed down for reading, and how many small ones it takes in them; len 0 is a speck, and `at` when it is known
enum { EVERY = 5 };                                      // small steps between the moments of a letter that are recorded
static int N, G, K, T; static double dt, far2, *soft2, *small, *rate, *q0, *v0, *m, *Q, *V, *A; static float *own_; static size_t *slot; static Group *g; static const char *dir;
static id<MTLCommandQueue> queue; static id<MTLComputePipelineState> code; static id<MTLBuffer> source, pulls;
typedef struct { int hi[3]; float m; short lo[4]; } Spot;     // where a body is, as whole numbers of 2^-17 and 2^-32, which subtract exactly, and its mass
static inline void put(Spot *s, const double *q) { for (int d = 0; d < 3; d++) { double x = q[d] * 0x1p17; x = x > 0x7ffffff0 ? 0x7ffffff0 : x < -0x7ffffff0 ? -0x7ffffff0 : x; double hi = rint(x); s->hi[d] = hi; s->lo[d] = rint((x - hi) * 0x1p15); } }
static NSString *SRC = @"#include <metal_stdlib>\nusing namespace metal;\nstruct Spot { packed_int3 hi; float m; short4 lo; };\n"
"static inline void add(thread float3 &s, const device Spot &o, int3 hi, int3 lo, float e) { float3 d = fma(float3(int3(o.lo.xyz) - lo), 0x1p-32f, float3(int3(o.hi) - hi) * 0x1p-17f); float r = rsqrt(fma(d.x, d.x, fma(d.y, d.y, fma(d.z, d.z, e)))); s = fma(d, o.m * (r * r * r), s); }\n"
"kernel void pull(device const Spot *b [[buffer(0)]], device packed_float3 *a [[buffer(1)]], constant float2 &c [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"  const int3 p = int3(b[i].hi), l = int3(b[i].lo.xyz); float3 s = 0; const float e = c.x; const int z = int(c.y); int j = 0;\n"
"  for (; j + 8 <= z; j += 8) { add(s, b[j], p, l, e); add(s, b[j+1], p, l, e); add(s, b[j+2], p, l, e); add(s, b[j+3], p, l, e); add(s, b[j+4], p, l, e); add(s, b[j+5], p, l, e); add(s, b[j+6], p, l, e); add(s, b[j+7], p, l, e); } for (; j < z; j++) add(s, b[j], p, l, e);\n  a[i] = s;\n}";
static FILE *file(const char *f, const char *how) { FILE *h = fopen([NSString stringWithFormat:@"%s/%s", dir, f].UTF8String, how); if (!h) { fprintf(stderr, "no %s\n", f); exit(1); } return h; }
static void slurp(FILE *h, void *to, size_t bytes) { if (fread(to, 1, bytes, h) != bytes) { fprintf(stderr, "short file\n"); exit(1); } }
static void each(int n, void (^f)(int)) { __block atomic_int next = 0; dispatch_apply(T, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) { int i; while ((i = atomic_fetch_add(&next, 1)) < n) f(i); }); }
static int back = 1;                                     // running backwards
static inline int out(const Group *o, int k) { return o->len ? k < o->at : !back || k <= o->at; }      // is it out there among the others at big step k. Backwards, a speck joins where it is known
static inline int tugs(const Group *o, int k) { return o->len ? k < o->at : m[o->from] > 0 && k <= o->at; }      // and does it pull on them

// What the letters that are out there at big step k do to each other and to the specks. Fills A.
static void shared(int k) { @autoreleasepool {
  Spot *b = source.contents; int n = 0, heavy = 0; for (int w = 1; w >= 0; w--) { for (int i = 0; i < G; i++) if (out(g + i, k) && tugs(g + i, k) == w) for (int j = g[i].from; j < g[i].from + g[i].n; j++, n++) { put(b + n, Q + 3 * j); b[n].m = m[j]; } if (w) heavy = n; } if (!n) return;      // whoever pulls comes first
  id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder]; [e setComputePipelineState:code]; float u[2] = { far2, heavy }; [e setBytes:u length:8 atIndex:2]; [e setBuffer:source offset:0 atIndex:0]; [e setBuffer:pulls offset:0 atIndex:1];
  [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(code.threadExecutionWidth, 1, 1)]; [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (cb.error) { fprintf(stderr, "%s\n", cb.error.description.UTF8String); exit(1); }
  const float *p = pulls.contents; for (int w = 1; w >= 0; w--) for (int i = 0; i < G; i++) if (out(g + i, k) && tugs(g + i, k) == w) { for (int d = 0; d < 3 * g[i].n; d++) A[3 * g[i].from + d] = p[d]; p += 3 * g[i].n; }
} }
static void own(const Group *o, double *a) {
  int n = o->n; const double *M = m + o->from, *q = Q + 3 * o->from, e2 = soft2[o - g]; memset(a, 0, 24 * n);
  for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) { double x = q[3*j] - q[3*i], y = q[3*j+1] - q[3*i+1], z = q[3*j+2] - q[3*i+2], r2 = x*x + y*y + z*z + e2, f = 1 / (r2 * sqrt(r2)), fi = f * M[i], fj = f * M[j]; a[3*i] += x*fj; a[3*i+1] += y*fj; a[3*i+2] += z*fj; a[3*j] -= x*fi; a[3*j+1] -= y*fi; a[3*j+2] -= z*fi; }
}
static inline double fine(double x) { return rint(x * 0x1p38) * 0x1p-38; }      // places, up to 2^14
static inline double slow(double x) { return rint(x * 0x1p32) * 0x1p-32; }      // speeds
static void kick(const Group *o, int way) { for (int d = 3 * o->from; d < 3 * (o->from + o->n); d++) V[d] += way * slow(dt / 2 * A[d]); }      // half a big step of everybody's pull
static void drift(const Group *o, int way) { for (int d = 3 * o->from; d < 3 * (o->from + o->n); d++) Q[d] += way * fine(dt * V[d]); }          // a whole one of moving
// A big step of a letter by itself, i of them after its writing started. How its small steps are spread over the time it can be read in changes nothing. After that its clock runs `rate` times as fast as everybody's, and it goes on as it was.
static void alone(const Group *o, int i) {
  const int a = 3 * o->from, n = 3 * o->n, id = o - g, slowed = i < o->len; double AA[n]; own(o, AA); const int s0 = slowed ? (long)o->steps * i / o->len : 0, s1 = slowed ? (long)o->steps * (i + 1) / o->len : ceil(dt * rate[id] / small[id] - 1e-9); const double h = slowed ? small[id] : dt * rate[id] / s1;
  for (int s = s0; s <= s1; s++) {
    if (slowed && s % EVERY == 0) { float *f = own_ + slot[id] + (size_t)n * (s / EVERY); for (int d = 0; d < n; d++) f[d] = Q[a + d]; } if (s == s1) break;
    for (int d = 0; d < n; d++) { V[a + d] += h / 2 * AA[d]; Q[a + d] += h * V[a + d]; } own(o, AA); for (int d = 0; d < n; d++) V[a + d] += h / 2 * AA[d];
  }
}

int main(int argc, char **argv) { @autoreleasepool {
  dir = argv[1]; T = atoi(argv[2]); int head[4]; double real[2]; FILE *in = file("page.bin", "rb"); slurp(in, head, 16); slurp(in, real, 16); N = head[0]; G = head[1]; K = head[2]; dt = real[0]; far2 = real[1] * real[1];
  g = malloc(sizeof(Group) * G); soft2 = malloc(8 * G); small = malloc(8 * G); rate = malloc(8 * G); slurp(in, g, sizeof(Group) * G); slurp(in, soft2, 8 * G); slurp(in, small, 8 * G); slurp(in, rate, 8 * G); for (int i = 0; i < G; i++) soft2[i] *= soft2[i];
  double **big[] = { &q0, &v0, &m, &Q, &V, &A }; for (int i = 0; i < 6; i++) *big[i] = calloc(3 * N, 8); slurp(in, q0, 24 * N); slurp(in, v0, 24 * N); slurp(in, m, 8 * N); fclose(in); for (int d = 0; d < 3 * N; d++) { Q[d] = q0[d] = fine(q0[d]); V[d] = v0[d] = slow(v0[d]); }
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); queue = [dev newCommandQueue]; NSError *err = nil; id<MTLLibrary> lib = [dev newLibraryWithSource:SRC options:nil error:&err]; if (!lib) { fprintf(stderr, "%s\n", err.description.UTF8String); return 1; } code = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"pull"] error:&err];
  source = [dev newBufferWithLength:sizeof(Spot) * N options:0]; pulls = [dev newBufferWithLength:12 * N options:0]; CFAbsoluteTime t = CFAbsoluteTimeGetCurrent();
  for (int k = K; k >= 0; k--) { each(G, ^(int i) { if (k < g[i].at) drift(g + i, -1); }); shared(k); each(G, ^(int i) { if (out(g + i, k)) { kick(g + i, -1); if (k && k < g[i].at) kick(g + i, -1); } }); }      // everybody else waits where they are known
  printf("backwards: %.1fs\n", CFAbsoluteTimeGetCurrent() - t); fflush(stdout); t = CFAbsoluteTimeGetCurrent(); back = 0;

  // The real thing: one start, everyone at once, forward only.
  size_t room = 0; slot = malloc(sizeof(size_t) * G); for (int i = 0; i < G; i++) { slot[i] = room; if (g[i].len) room += (size_t)3 * g[i].n * (g[i].steps / EVERY + 1); } own_ = malloc(4 * room);
  FILE *h = file("run.bin", "wb"); float *x = malloc(12 * N); __block atomic_int off = 0;
  for (int k = 0; k <= K; k++) {
    if (k) each(G, ^(int i) { const Group *o = g + i; if (!out(o, k - 1)) return alone(o, k - 1 - o->at); drift(o, 1); if (o->len && k == o->at && (memcmp(Q + 3 * o->from, q0 + 3 * o->from, 24 * o->n) || memcmp(V + 3 * o->from, v0 + 3 * o->from, 24 * o->n))) atomic_fetch_add(&off, 1); });
    for (int i = 0; i < 3 * N; i++) x[i] = Q[i]; fwrite(x, 12, N, h); shared(k); each(G, ^(int i) { if (out(g + i, k)) { if (k) kick(g + i, 1); kick(g + i, 1); } });
  }
  fclose(h); h = file("own.bin", "wb"); fwrite(own_, 4, room, h); fclose(h); printf("forwards: %.1fs, %d letters not where and how they should be as their writing starts\n", CFAbsoluteTimeGetCurrent() - t, off);
} return 0; }
