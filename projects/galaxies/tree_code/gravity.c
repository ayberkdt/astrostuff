/* Gravity between the particles of a periodic box, for the simulations of this folder.

   The pull of a particle is split into two parts. The slow part is that of a Gaussian cloud of the width sqrt(2) r_s; it is
   computed on a mesh by the caller, with the help of deposit() and gather(). The rest falls off within a few r_s and is
   summed here over a tree: groups of particles that are far away compared with their size act as one.

   Particles are given as float x[3 * n]: first all x, then all y, then all z, in [0, box). They must be sorted along a
   space-filling curve (morton_order), so that every node of the tree is a run of consecutive particles.

   Compiled and called by simulation.py; not part of the library. */

#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---- order along the curve ---------------------------------------------------------------------------------------- */

/* Put two zero bits between the 21 lowest bits. */
static inline uint64_t spread(uint64_t v) {
  v &= 0x1fffff;
  v = (v | v << 32) & 0x1f00000000ffffULL;
  v = (v | v << 16) & 0x1f0000ff0000ffULL;
  v = (v | v << 8) & 0x100f00f00f00f00fULL;
  v = (v | v << 4) & 0x10c30c30c30c30c3ULL;
  v = (v | v << 2) & 0x1249249249249249ULL;
  return v;
}

/* order[k] is the k-th particle along the curve and key[k] its place there. Radix sort, six times eleven bits. */
void morton_order(const float *x, long n, double box, uint64_t *key, int32_t *order) {
  const double scale = 2097152.0 / box;
  uint64_t *key2 = malloc(8 * n);
  int32_t *order2 = malloc(4 * n);
#pragma omp parallel for schedule(static)
  for (long i = 0; i < n; i++) {
    uint64_t c[3];
    for (int d = 0; d < 3; d++) {
      long v = (long)(x[d * n + i] * scale);
      c[d] = v < 0 ? 0 : (v > 2097151 ? 2097151 : v);
    }
    key[i] = spread(c[0]) << 2 | spread(c[1]) << 1 | spread(c[2]);
    order[i] = (int32_t)i;
  }
  const int most = omp_get_max_threads();
  long *count = malloc(sizeof(long) * most * 2048);
  uint64_t *a = key, *b = key2;
  int32_t *p = order, *q = order2;
  for (int shift = 0; shift < 66; shift += 11) {
    memset(count, 0, sizeof(long) * most * 2048);
#pragma omp parallel
    {
      const int t = omp_get_thread_num(), threads = omp_get_num_threads();
      const long low = n * t / threads, high = n * (t + 1) / threads;
      long *mine = count + t * 2048;
      for (long i = low; i < high; i++) mine[(a[i] >> shift) & 2047]++;
#pragma omp barrier
#pragma omp single
      {
        long sum = 0;
        for (int digit = 0; digit < 2048; digit++)
          for (int u = 0; u < threads; u++) {
            long c = count[u * 2048 + digit];
            count[u * 2048 + digit] = sum;
            sum += c;
          }
      }
      for (long i = low; i < high; i++) {
        long j = mine[(a[i] >> shift) & 2047]++;
        b[j] = a[i];
        q[j] = p[i];
      }
    }
    uint64_t *swap = a;
    a = b;
    b = swap;
    int32_t *swap2 = p;
    p = q;
    q = swap2;
  }
  free(key2); /* after an even number of passes the result is in key and order */
  free(order2);
  free(count);
}

/* ---- mesh of m^3 cells; the last axis has the length mz >= m ------------------------------------------------------- */

#define AT(f, i, j, k) f[((size_t)(i) * m + (j)) * mz + (k)]

/* Number of particles per cell, every particle shared by eight cells. Slabs of the box are filled in two rounds, so that
   no two threads write into the same cell. */
void deposit(const float *x, long n, int m, int mz, double box, float *density) {
  const float scale = m / box;
  int blocks = 8 * omp_get_max_threads();
  if (blocks > m / 4) blocks = m / 4;
  blocks &= ~1;
  int32_t *slab = malloc(4 * n), *sorted = malloc(4 * n);
  long *start = calloc(blocks + 1, sizeof(long)), *fill = malloc(sizeof(long) * blocks);
#pragma omp parallel for schedule(static)
  for (long i = 0; i < n; i++) {
    int a = (int)(x[i] * scale);
    if (a >= m) a -= m;
    slab[i] = (int32_t)((long)a * blocks / m);
  }
  for (long i = 0; i < n; i++) start[slab[i] + 1]++;
  for (int b = 0; b < blocks; b++) start[b + 1] += start[b];
  memcpy(fill, start, sizeof(long) * blocks);
  for (long i = 0; i < n; i++) sorted[fill[slab[i]]++] = (int32_t)i;
#pragma omp parallel for schedule(static)
  for (int i = 0; i < m; i++) memset(density + (size_t)i * m * mz, 0, sizeof(float) * (size_t)m * mz);
  for (int round = 0; round < 2; round++)
#pragma omp parallel for schedule(dynamic, 1)
    for (int block = round; block < blocks; block += 2)
      for (long s = start[block]; s < start[block + 1]; s++) {
        const long i = sorted[s];
        const float px = x[i] * scale, py = x[n + i] * scale, pz = x[2 * n + i] * scale;
        int a0 = (int)px, b0 = (int)py, c0 = (int)pz;
        const float u = px - a0, v = py - b0, w = pz - c0;
        if (a0 >= m) a0 -= m;
        if (b0 >= m) b0 -= m;
        if (c0 >= m) c0 -= m;
        const int a1 = a0 + 1 == m ? 0 : a0 + 1, b1 = b0 + 1 == m ? 0 : b0 + 1, c1 = c0 + 1 == m ? 0 : c0 + 1;
        const float ua = 1 - u, va = 1 - v, wa = 1 - w;
        AT(density, a0, b0, c0) += ua * va * wa;
        AT(density, a0, b0, c1) += ua * va * w;
        AT(density, a0, b1, c0) += ua * v * wa;
        AT(density, a0, b1, c1) += ua * v * w;
        AT(density, a1, b0, c0) += u * va * wa;
        AT(density, a1, b0, c1) += u * va * w;
        AT(density, a1, b1, c0) += u * v * wa;
        AT(density, a1, b1, c1) += u * v * w;
      }
  free(slab);
  free(sorted);
  free(start);
  free(fill);
}

/* acceleration += -grad(potential), from differences over four cells, interpolated as in deposit() */
void gather(const float *x, long n, int m, int mz, double box, const float *potential, float *acceleration) {
  const float scale = m / box, near = -(2.0 / 3.0) * scale, far = (1.0 / 12.0) * scale;
#pragma omp parallel for schedule(static)
  for (long i = 0; i < n; i++) {
    const float px = x[i] * scale, py = x[n + i] * scale, pz = x[2 * n + i] * scale;
    const int A = (int)px, B = (int)py, C = (int)pz;
    const float u = px - A, v = py - B, w = pz - C;
    int a[6], b[6], c[6];
    for (int k = 0; k < 6; k++) {
      a[k] = ((A + k - 2) % m + m) % m;
      b[k] = ((B + k - 2) % m + m) % m;
      c[k] = ((C + k - 2) % m + m) % m;
    }
    const float wa[2] = {1 - u, u}, wb[2] = {1 - v, v}, wc[2] = {1 - w, w};
    float g0 = 0, g1 = 0, g2 = 0;
    for (int p = 0; p < 2; p++)
      for (int q = 0; q < 2; q++)
        for (int r = 0; r < 2; r++) {
          const float t = wa[p] * wb[q] * wc[r];
          const int I = p + 2, J = q + 2, K = r + 2;
#define F(i, j, k) AT(potential, a[i], b[j], c[k])
          g0 += t * (near * (F(I + 1, J, K) - F(I - 1, J, K)) + far * (F(I + 2, J, K) - F(I - 2, J, K)));
          g1 += t * (near * (F(I, J + 1, K) - F(I, J - 1, K)) + far * (F(I, J + 2, K) - F(I, J - 2, K)));
          g2 += t * (near * (F(I, J, K + 1) - F(I, J, K - 1)) + far * (F(I, J, K + 2) - F(I, J, K - 2)));
#undef F
        }
    acceleration[i] += g0;
    acceleration[n + i] += g1;
    acceleration[2 * n + i] += g2;
  }
}

/* ---- tree ----------------------------------------------------------------------------------------------------------- */

typedef struct {
  float x, y, z, mass;           /* centre of mass, number of particles */
  float reach;                   /* no particle of the node is farther than this from the centre of mass */
  int32_t first, count;          /* its particles */
  int32_t child, children;       /* its parts: consecutive nodes */
  int32_t level;                 /* its cube has the side box / 2^level */
} Node;

/* Nodes above the level SMALL are always divided: the particles of a group must be nearer to each other than half a box. */
enum { LEAF = 16, GROUP = 64, LIST = 60000, DEEPEST = 21, SMALL = 2 };

/* Build the tree from the sorted keys: three bits of the key are one level. Returns the number of nodes. */
static long build(const float *x, const uint64_t *key, long n, double box, Node **tree) {
  long room = n / 2 + 1024, nodes = 1;
  Node *T = malloc(sizeof(Node) * room);
  T[0] = (Node){0, 0, 0, 0, 0, 0, (int32_t)n, 0, 0, 0};
  for (long i = 0; i < nodes; i++) {
    const int level = T[i].level;
    if ((T[i].count <= LEAF && level >= SMALL) || level >= DEEPEST) continue;
    const int shift = 3 * (DEEPEST - 1 - level);
    long low = T[i].first;
    const long end = low + T[i].count;
    T[i].child = (int32_t)nodes;
    while (low < end) { /* the run of particles with the same digit, by bisection */
      const uint64_t digit = key[low] >> shift;
      long a = low, b = end;
      while (b - a > 1) {
        const long middle = (a + b) / 2;
        if (key[middle] >> shift == digit)
          a = middle;
        else
          b = middle;
      }
      if (nodes == room) {
        room = room * 3 / 2;
        T = realloc(T, sizeof(Node) * room);
      }
      T[nodes++] = (Node){0, 0, 0, 0, 0, (int32_t)low, (int32_t)(b - low), 0, 0, level + 1};
      T[i].children++;
      low = b;
    }
  }
  for (long i = nodes - 1; i >= 0; i--) { /* parts come after their node, so this order goes from the leaves up */
    Node *t = T + i;
    double X = 0, Y = 0, Z = 0, reach = 0;
    if (!t->children) {
      const long last = t->first + t->count;
      for (long k = t->first; k < last; k++) {
        X += x[k];
        Y += x[n + k];
        Z += x[2 * n + k];
      }
      const double s = 1.0 / t->count;
      X *= s;
      Y *= s;
      Z *= s;
      for (long k = t->first; k < last; k++) {
        const double a = x[k] - X, b = x[n + k] - Y, c = x[2 * n + k] - Z, r = a * a + b * b + c * c;
        if (r > reach) reach = r;
      }
      t->reach = sqrt(reach) * 1.000001;
    } else {
      for (int c = 0; c < t->children; c++) {
        const Node *q = T + t->child + c;
        X += (double)q->x * q->count;
        Y += (double)q->y * q->count;
        Z += (double)q->z * q->count;
      }
      const double s = 1.0 / t->count;
      X *= s;
      Y *= s;
      Z *= s;
      for (int c = 0; c < t->children; c++) {
        const Node *q = T + t->child + c;
        const double a = q->x - X, e = q->y - Y, f = q->z - Z, r = sqrt(a * a + e * e + f * f) + q->reach;
        if (r > reach) reach = r;
      }
      const double diagonal = sqrt(3.0) * box / (1 << t->level);
      t->reach = reach < diagonal ? reach : diagonal;
    }
    t->x = X;
    t->y = Y;
    t->z = Z;
    t->mass = t->count;
  }
  *tree = T;
  return nodes;
}

static inline float nearest_image(float d, float box, float half) { return d - (d > half ? box : (d < -half ? -box : 0)); }

/* acceleration -= g sum_j s(d) d over the particles nearer than cut, d = x_i - x_j, with
   s(d) = (d^2 + softening^2)^(-3/2) - slow(d^2 / cut^2),
   where slow is a polynomial of degree nine: the part that is on the mesh. A node acts as one mass if its reach is below
   opening times its distance from the box around the group of particles that is worked on. Returns the number of pairs. */
long tree_forces(const float *x, const uint64_t *key, long n, double box, double cut, double softening, double g,
                 double opening, const float *slow, float *acceleration) {
  Node *T;
  build(x, key, n, box, &T);
  /* groups: the highest nodes with at most GROUP particles */
  long groups = 0, room = n / 8 + 1024, pairs = 0;
  int32_t *group = malloc(4 * room), pile[1024];
  int height = 0;
  pile[height++] = 0;
  while (height) {
    const int32_t i = pile[--height];
    if ((T[i].count <= GROUP && T[i].level >= SMALL) || !T[i].children) {
      if (groups == room) group = realloc(group, 4 * (room *= 2));
      group[groups++] = i;
    } else
      for (int c = T[i].children - 1; c >= 0; c--) pile[height++] = T[i].child + c;
  }
  const float soft2 = softening * softening, cut2 = cut * cut, inverse = 1.0 / cut2, strength = g, B = box, H = .5f * box;
#pragma omp parallel reduction(+ : pairs)
  {
    float *lx = aligned_alloc(64, 4 * LIST), *ly = aligned_alloc(64, 4 * LIST), *lz = aligned_alloc(64, 4 * LIST),
          *lm = aligned_alloc(64, 4 * LIST);
#pragma omp for schedule(dynamic, 64)
    for (long s = 0; s < groups; s++) {
      const long first = T[group[s]].first, count = T[group[s]].count;
      float low[3] = {1e30, 1e30, 1e30}, high[3] = {-1e30, -1e30, -1e30}, c[3], h[3]; /* box around the group */
      for (long k = first; k < first + count; k++)
        for (int d = 0; d < 3; d++) {
          const float v = x[d * n + k];
          if (v < low[d]) low[d] = v;
          if (v > high[d]) high[d] = v;
        }
      for (int d = 0; d < 3; d++) {
        c[d] = .5f * (low[d] + high[d]);
        h[d] = .5f * (high[d] - low[d]);
      }
      /* the list of masses that act on the group, relative to its centre */
      long length = 0;
      int32_t stack[2048];
      int top = 0;
      stack[top++] = 0;
      while (top) {
        const Node *t = T + stack[--top];
        const float dx = nearest_image(t->x - c[0], B, H), dy = nearest_image(t->y - c[1], B, H),
                    dz = nearest_image(t->z - c[2], B, H);
        float ex = fabsf(dx) - h[0], ey = fabsf(dy) - h[1], ez = fabsf(dz) - h[2];
        ex = ex > 0 ? ex : 0;
        ey = ey > 0 ? ey : 0;
        ez = ez > 0 ? ez : 0;
        const float d = sqrtf(ex * ex + ey * ey + ez * ez);
        if (d - t->reach > cut && t->reach < H * .5f) continue;
        if (t->reach < opening * d && t->reach < H * .25f) {
          if (length < LIST) {
            lx[length] = dx;
            ly[length] = dy;
            lz[length] = dz;
            lm[length++] = t->mass;
          }
          continue;
        }
        if (t->children) {
          for (int q = 0; q < t->children; q++) stack[top++] = t->child + q;
          continue;
        }
        for (long k = t->first; k < t->first + t->count && length < LIST; k++) {
          lx[length] = nearest_image(x[k] - c[0], B, H);
          ly[length] = nearest_image(x[n + k] - c[1], B, H);
          lz[length] = nearest_image(x[2 * n + k] - c[2], B, H);
          lm[length++] = 1;
        }
      }
      for (; length % 16; length++) { /* fill the last vector with masses of zero, far away */
        lx[length] = 1e10f;
        ly[length] = lz[length] = lm[length] = 0;
      }
      for (long k = first; k < first + count; k++) {
        const float px = x[k] - c[0], py = x[n + k] - c[1], pz = x[2 * n + k] - c[2];
        float ax = 0, ay = 0, az = 0;
#pragma omp simd reduction(+ : ax, ay, az) aligned(lx, ly, lz, lm : 64)
        for (long j = 0; j < length; j++) {
          const float dx = lx[j] - px, dy = ly[j] - py, dz = lz[j] - pz, r2 = dx * dx + dy * dy + dz * dz;
          const float in = r2 < cut2 ? 1.0f : 0.0f, w = r2 < cut2 ? r2 * inverse : 1.0f;
          float q = slow[9];
          q = q * w + slow[8];
          q = q * w + slow[7];
          q = q * w + slow[6];
          q = q * w + slow[5];
          q = q * w + slow[4];
          q = q * w + slow[3];
          q = q * w + slow[2];
          q = q * w + slow[1];
          q = q * w + slow[0];
          const float t = 1.0f / sqrtf(r2 + soft2), f = lm[j] * in * (t * t * t - q);
          ax += f * dx;
          ay += f * dy;
          az += f * dz;
        }
        acceleration[k] += strength * ax;
        acceleration[n + k] += strength * ay;
        acceleration[2 * n + k] += strength * az;
      }
      pairs += length * count;
    }
    free(lx);
    free(ly);
    free(lz);
    free(lm);
  }
  free(T);
  free(group);
  return pairs;
}

/* ---- friends of friends --------------------------------------------------------------------------------------------- */

static int32_t root_of(int32_t *parent, int32_t i) {
  while (parent[i] != i) {
    parent[i] = parent[parent[i]];
    i = parent[i];
  }
  return i;
}

static inline int cell_of(float v, double scale, int cells) {
  const int c = (int)(v * scale);
  return c >= cells ? cells - 1 : c;
}

/* label[i]: the smallest index in the group of particle i; particles closer than link belong together. */
void friends(const float *x, long n, double box, double link, int32_t *label) {
  int m = (int)(box / link);
  if (m > 700) m = 700; /* 1.4 GB for the first particle of every cell */
  const double scale = m / box;
  const long cells = (long)m * m * m;
  int32_t *start = malloc(4 * cells), *next = malloc(4 * n);
  for (long c = 0; c < cells; c++) start[c] = -1;
  for (long i = n - 1; i >= 0; i--) {
    const long c = ((long)cell_of(x[i], scale, m) * m + cell_of(x[n + i], scale, m)) * m + cell_of(x[2 * n + i], scale, m);
    label[i] = (int32_t)i;
    next[i] = start[c];
    start[c] = (int32_t)i;
  }
  const float link2 = link * link, B = box, H = .5 * box;
  for (long i = 0; i < n; i++) {
    const int a = cell_of(x[i], scale, m), b = cell_of(x[n + i], scale, m), c = cell_of(x[2 * n + i], scale, m);
    int32_t mine = root_of(label, (int32_t)i);
    for (int da = -1; da <= 1; da++)
      for (int db = -1; db <= 1; db++)
        for (int dc = -1; dc <= 1; dc++) {
          const long cell = ((long)((a + da + m) % m) * m + (b + db + m) % m) * m + (c + dc + m) % m;
          for (int32_t j = start[cell]; j >= 0; j = next[j]) {
            if (j <= i) continue;
            const float dx = nearest_image(x[j] - x[i], B, H), dy = nearest_image(x[n + j] - x[n + i], B, H),
                        dz = nearest_image(x[2 * n + j] - x[2 * n + i], B, H);
            if (dx * dx + dy * dy + dz * dz > link2) continue;
            const int32_t other = root_of(label, j);
            if (other < mine) {
              label[mine] = other;
              mine = other;
            } else
              label[other] = mine;
          }
        }
  }
  for (long i = 0; i < n; i++) label[i] = root_of(label, (int32_t)i);
  free(start);
  free(next);
}
