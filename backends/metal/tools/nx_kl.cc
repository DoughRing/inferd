// nx_kl REF CAND [REF CAND ...]: KL(ref || cand) per position of two nc_test logits dumps (f32 rows of 262,144), all pairs pooled.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>
int main(int argc, char** argv) {
  const size_t V = 262144; std::vector<double> kl; size_t same = 0; double worst_margin = 0;
  for (int a = 1; a + 1 < argc; a += 2) {
    const float* p[2]; size_t n[2];
    for (int i = 0; i < 2; i++) { int fd = open(argv[a + i], O_RDONLY); struct stat st; if (fd < 0 || fstat(fd, &st)) { fprintf(stderr, "no %s\n", argv[a + i]); return 1; } n[i] = st.st_size / (4 * V); p[i] = (const float*)mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); }
    if (n[0] != n[1]) { fprintf(stderr, "%zu != %zu rows\n", n[0], n[1]); return 1; }
    std::vector<double> k(n[0]), mg(n[0]); std::vector<char> s(n[0]); std::vector<std::thread> th; const int nt = 16;
    for (int t = 0; t < nt; t++) th.emplace_back([&, t] { for (size_t r = t; r < n[0]; r += nt) { const float *x = p[0] + r * V, *y = p[1] + r * V; float mx = -1e30, my = -1e30; size_t ix = 0, iy = 0;
      for (size_t i = 0; i < V; i++) { if (x[i] > mx) mx = x[i], ix = i; if (y[i] > my) my = y[i], iy = i; }
      double zx = 0, zy = 0; for (size_t i = 0; i < V; i++) zx += std::exp((double)x[i] - mx), zy += std::exp((double)y[i] - my);
      const double lx = mx + std::log(zx), ly = my + std::log(zy); double q = 0; for (size_t i = 0; i < V; i++) { const double u = x[i] - lx; if (u > -40) q += std::exp(u) * (u - (y[i] - ly)); }
      k[r] = q; s[r] = ix == iy; mg[r] = ix == iy ? 0 : x[ix] - x[iy]; } });
    for (auto& t : th) t.join();
    for (size_t r = 0; r < n[0]; r++) { kl.push_back(k[r]); same += s[r]; worst_margin = std::max(worst_margin, mg[r]); }
  }
  std::vector<double> o = kl; std::sort(o.begin(), o.end()); double m = 0; for (double v : kl) m += v; const size_t N = kl.size();
  std::vector<size_t> ord(N); for (size_t i = 0; i < N; i++) ord[i] = i; std::partial_sort(ord.begin(), ord.begin() + 4, ord.end(), [&](size_t a, size_t b) { return kl[a] > kl[b]; });
  printf("%zu positions: KL mean %.6f, median %.6f, p99 %.6f, max %.5f; top-1 agrees %.2f%% (largest flipped margin %.3f); largest at rows %zu (%.3f), %zu (%.3f), %zu (%.3f)\n", N, m / N, o[N / 2], o[(size_t)(N * 0.99)], o[N - 1], 100.0 * same / N, worst_margin, ord[0], kl[ord[0]], ord[1], kl[ord[1]], ord[2], kl[ord[2]]);
}
