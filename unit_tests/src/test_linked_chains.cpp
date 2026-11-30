// CPU unit test of the chain layout of GradParallelLinked (include/linked_chains.h): the producers that write the chains
// directly (streaming_rhs_linked, hypercollisions_kz_linked) scatter each (ky, kx, z, (l, m)) element to the word that
// linkedCopy, the gather they replace, writes it to. The chain construction is the production code (get_nClasses,
// get_nLinks_nChains, kFill, called as GradParallelLinked's constructor calls them), on the decks' layouts and others.
//   Contract, per layout:
//   - chain_point (the padded-FFT reference oracle below) maps the (ky, kx) FFT grid onto the compact map indices:
//     the naky x nakx kept modes one to one onto [0, naky nakx), every other FFT grid point to -1; the kept modes are
//     `unmasked`'s (padded-FFT form written out here with get_ikx) plus (0, 0);
//   - every link of every chain (kFill's ikx, iky) is a chain point whose maps give back its class, chain, link and
//     class sizes, and every chain point is one link of one chain;
//   - chain_grid_point, the padded-FFT reference inverse map index -> (ky, kx) FFT grid point, is chain_point's inverse;
//   - the producers' word, chain_line's offset + chain_word(line, z, idlm), is linkedCopy's
//     idlink = z + nz (idk + nLinks nChains idlm), and streaming_rhs_linked's (l, m_local) = moment_lm(idlm, nl) is the
//     (l, m) moment with that index (its grid-layout element is G's element of moment idlm), so
//     over all chain points the scatter writes each word of a class array exactly once: all Nl Nm moments (dz_chains)
//     and the abs_dz moments of every Hermite split (abs_dz_chains: from abs_dz_moment_range's first, counted from 0,
//     written at chain_word(line, z, j)); and hypercollisions_kz_linked's global moment hermite_moment(first + j, nl,
//     m_lo) is the moment m_lo + m_local of that slab, >= abs_dz_m_min.
//   - chain_grid_words, the compact grid view of the chains that chain_grid_tail scatters through (ChainGrid), gives
//     every compact (ky, kx, z) grid point linkedCopyBackAll's class and word (its idlink for moment 0, from the maps),
//     at every point linkedCopyBackAll writes (`unmasked`: not (0, 0)), and class -1 at (0, 0), so that its
//     scatter writes each word of a class array's moment 0 at most once and every one but (0, 0)'s.
//   - the same view over every (l, m) moment: word + stride idlm is linkedCopy's word for idlm 0, 1, 2;
//   - ntft_chain_grid_words on partitions of the compact NTFT grid into chains of three classes (kFill_ntft's encoding:
//     iakx + nakx z): every chain point once, (0, 0) included, class -1 off the chains, and word + nLinks nChains idlm
//     linkedCopyNTFT's word for idlm 0, 1, 2;
//   - chain_producer_launch covers every chain point and z of the producers with whole blocks of at most 256 threads,
//     and holds on z the fewest blocks of moments that fill the device's resident threads and keep each producer's
//     moments per thread, within one thread per moment and the grid z limit (grid z >= 1 for a producer over no
//     moment).
// Under compact spectral storage the production chain producers index compact [0, naky nakx) directly as
// k = idy + naky iakx and call the same chain_line, chain_word, moment_lm and hermite_moment, and Linear_GK calls the
// same chain_producer_launch; the oracles here are the padded-FFT reference map (chain_point / chain_grid_point),
// linkedCopy's index expression, compact_modes.h's layout index and the (l, m_local) enumeration of a rank's moments.
// Exit status 0 when every check passes; each failure prints one line (the first 20 of them).
#include "linked_chains.h"
#include "chain_fft_plans.h"
#include "kperp_min.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

long checks = 0;
long failures = 0;

void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    if (++failures <= 20) std::cout << "FAIL: " << what << "\n";
  }
}

// Padded-FFT reference oracle tested against ChainGrid (chain_grid_words) and compact_modes.h:
// get_ikx and unmasked in padded FFT coordinates, chain_point mapping padded (idx, idy) onto compact map index
// k = idy + naky iakx in [0, naky nakx) (or -1 when dealiased/out-of-range), and chain_grid_point, its inverse.
int get_ikx(int idx, int nx) { return idx < nx/2 + 1 ? idx : idx - nx; }
bool unmasked(int idx, int idy, int nx, int ny) {
  const int ikx = get_ikx(idx, nx);
  return !(idx == 0 && idy == 0) && idy < (ny-1)/3 + 1 && idx < nx && ikx < (nx-1)/3 + 1 && ikx > -(nx-1)/3 - 1;
}

int chain_point(unsigned int idx, unsigned int idy, int nx, int ny) {
  const unsigned int naky = evolved_ky_count(ny);
  const unsigned int nakx = evolved_kx_count(nx);
  const unsigned int nshift = nx - nakx;
  if (idy >= naky || idx >= static_cast<unsigned int>(nx)) return -1;
  unsigned int idakx = idx;
  if (idx >= (nakx+1)/2) {
    if (idx < (nakx+1)/2 + nshift) return -1;
    idakx = idx - nshift;
  }
  return static_cast<int>(idy + naky*idakx);
}

struct GridPoint {
  unsigned int idx;
  unsigned int idy;
};

GridPoint chain_grid_point(unsigned int k, int nx, int ny) {
  const unsigned int naky = evolved_ky_count(ny);
  const unsigned int nakx = evolved_kx_count(nx);
  const unsigned int nshift = nx - nakx;
  const unsigned int idakx = k / naky;
  return {idakx < (nakx+1)/2 ? idakx : idakx + nshift, k % naky};
}

struct Layout {
  const char* name;
  int nx, ny, jtwist, nz;
  int expected_classes; // -1: not checked
};

// The chains of one layout, built as GradParallelLinked::GradParallelLinked builds them
struct Chains {
  int naky, nakx, n_classes;
  std::vector<int> n_links, n_chains;
  std::vector<std::vector<int>> ikx, iky; // per class, nLinks nChains entries: grid indices of link p of chain n
  std::vector<int> p_map, n_map, c_map, n_links_map, n_chains_map;
};

Chains build(const Layout& L) {
  Chains ch;
  ch.naky = evolved_ky_count(L.ny);
  ch.nakx = evolved_kx_count(L.nx);
  const int nk = ch.naky*ch.nakx;
  std::vector<int> idx_right(nk), idx_left(nk), links_r(nk), n_k(nk);
  ch.p_map.assign(nk, -7); ch.n_map.assign(nk, -7); ch.c_map.assign(nk, -7);
  ch.n_links_map.assign(nk, -7); ch.n_chains_map.assign(nk, -7);
  ch.n_classes = linked_chains::get_nClasses(idx_right.data(), idx_left.data(), links_r.data(), ch.p_map.data(),
                                             n_k.data(), ch.naky, ch.nakx, L.jtwist);
  ch.n_links.assign(ch.n_classes, 0); ch.n_chains.assign(ch.n_classes, 0);
  linked_chains::get_nLinks_nChains(ch.n_links.data(), ch.n_chains.data(), n_k.data(), ch.n_classes, ch.naky, ch.nakx);
  ch.ikx.resize(ch.n_classes); ch.iky.resize(ch.n_classes);
  std::vector<int*> kx(ch.n_classes), ky(ch.n_classes);
  for (int c = 0; c < ch.n_classes; c++) {
    ch.ikx[c].assign(ch.n_links[c]*ch.n_chains[c], -7);
    ch.iky[c].assign(ch.n_links[c]*ch.n_chains[c], -7);
    kx[c] = ch.ikx[c].data(); ky[c] = ch.iky[c].data();
  }
  linked_chains::kFill(ch.n_classes, ch.n_chains.data(), ch.n_links.data(), ky.data(), kx.data(), ch.p_map.data(),
                       links_r.data(), idx_right.data(), ch.n_links_map.data(), ch.n_chains_map.data(), ch.n_map.data(),
                       ch.c_map.data(), ch.naky, ch.nakx, L.nx);
  return ch;
}

// chain_point over the whole (ky, kx) grid of the launch (Nyc x Nx): the kept modes one to one onto the map indices
void check_chain_points(const Layout& L, const Chains& ch) {
  const std::string tag = std::string(L.name) + ": ";
  const int nyc = L.ny/2 + 1;
  std::vector<int> hits(ch.naky*ch.nakx, 0);
  long kept = 0;
  bool range = true, kept_set = true;
  for (int idx = 0; idx < L.nx + 2; idx++) {          // beyond nx too: a launch grid may cover more threads
    for (int idy = 0; idy < nyc + 2; idy++) {
      const int k = chain_point(idx, idy, L.nx, L.ny);
      const bool on_chain = idx < L.nx && idy < nyc && (unmasked(idx, idy, L.nx, L.ny) || (idx == 0 && idy == 0));
      kept_set = kept_set && (k >= 0) == on_chain;
      if (k < 0) continue;
      kept++;
      if (k >= ch.naky*ch.nakx) { range = false; continue; }
      hits[k]++;
    }
  }
  bool once = true;
  for (int h : hits) once = once && h == 1;
  bool inverse = true;
  for (int k = 0; k < ch.naky*ch.nakx; k++) {
    const GridPoint pt = chain_grid_point(k, L.nx, L.ny);
    inverse = inverse && chain_point(pt.idx, pt.idy, L.nx, L.ny) == k;
  }
  check(inverse, tag + "chain_grid_point is chain_point's inverse on [0, naky nakx)");
  check(kept_set, tag + "chain_point >= 0 exactly on the unmasked modes and (0, 0)");
  check(range && once && kept == static_cast<long>(ch.naky)*ch.nakx,
        tag + "chain_point maps the kept modes one to one onto [0, naky nakx)");
}

// every link of every chain is a chain point whose maps name it, and chain_line's words are linkedCopy's
void check_links(const Layout& L, const Chains& ch, int n_lag, int n_herm) {
  const int nmoms = n_lag*n_herm;
  const std::string tag = std::string(L.name) + ", nl " + std::to_string(n_lag) + " nm " + std::to_string(n_herm) + ": ";
  std::vector<int> seen(ch.naky*ch.nakx, 0);
  bool maps_ok = true, words_ok = true, once_ok = true, lm_ok = true, grid_ok = true;
  for (int c = 0; c < ch.n_classes; c++) {
    const int nl = ch.n_links[c], nc = ch.n_chains[c];
    std::vector<unsigned char> written(static_cast<std::size_t>(nl)*nc*L.nz*nmoms, 0);
    for (int n = 0; n < nc; n++) {
      for (int p = 0; p < nl; p++) {
        const int idk = p + nl*n;
        const int k = chain_point(ch.ikx[c][idk], ch.iky[c][idk], L.nx, L.ny);
        if (k < 0 || k >= ch.naky*ch.nakx) { maps_ok = false; continue; }
        seen[k]++;
        maps_ok = maps_ok && ch.c_map[k] == c && ch.n_map[k] == n && ch.p_map[k] == p &&
                  ch.n_links_map[k] == nl && ch.n_chains_map[k] == nc;
        const ChainLine line = chain_line(L.nz, ch.p_map[k], ch.n_links_map[k], ch.n_map[k], ch.n_chains_map[k]);
        const int iakx = fft_kx_to_compact_kx(ch.ikx[c][idk], L.nx, ch.nakx);
        const std::size_t naky = static_cast<std::size_t>(ch.naky);
        const std::size_t nakx = static_cast<std::size_t>(ch.nakx);
        for (int m_local = 0; m_local < n_herm; m_local++) {
          for (int l = 0; l < n_lag; l++) {
            const int idlm = l + n_lag*m_local;  // linkedCopy's (l, m) moment index, written out
            const MomentLM lm = moment_lm(idlm, n_lag);
            lm_ok = lm_ok && lm.l == static_cast<unsigned>(l) && lm.m_local == static_cast<unsigned>(m_local);
            for (int z = 0; z < L.nz; z++) {
              const std::size_t scatter = line.offset + chain_word(line, z, idlm);
              const std::size_t gather = z + static_cast<std::size_t>(L.nz)*(idk + static_cast<std::size_t>(nl)*nc*idlm);
              words_ok = words_ok && scatter == gather;
              if (scatter < written.size()) written[scatter]++;
              // streaming_rhs_linked's compact index from map index k and (l, m_local), against G's compact element of moment idlm
              const std::size_t idzl = z + static_cast<std::size_t>(L.nz)*lm.l;
              const std::size_t g_kernel = static_cast<std::size_t>(k) + naky*nakx*(idzl + static_cast<std::size_t>(L.nz)*n_lag*lm.m_local);
              const std::size_t g_moment = ch.iky[c][idk] + naky*(static_cast<std::size_t>(iakx) + nakx*(z + static_cast<std::size_t>(L.nz)*idlm));
              grid_ok = grid_ok && g_kernel == g_moment;
            }
          }
        }
      }
    }
    for (unsigned char w : written) once_ok = once_ok && w == 1;
  }
  bool every_point_one_link = true;
  for (int s : seen) every_point_one_link = every_point_one_link && s == 1;
  check(maps_ok, tag + "each link's chain point maps to its class, chain, link and class sizes");
  check(every_point_one_link, tag + "each chain point is one link of one chain");
  check(words_ok, tag + "chain_line's word is linkedCopy's idlink for every (z, moment)");
  check(lm_ok, tag + "moment_lm splits each (l, m) moment index into its l and m_local");
  check(grid_ok, tag + "the producers' grid index of (k, z, l, m_local) is G's element of that moment");
  check(once_ok, tag + "the scatter writes every word of every class array once");
}

// abs_dz_chains on a rank holding the global Hermite moments [m_lo, m_lo + nm) of nl Laguerre moments: the producer
// writes chain moment j < count from (l, m) moment first + j (global m = (first + j)/nl + m_lo, as
// hypercollisions_kz_linked) at chain_line's word for moment j, which is the word linkedCopy writes into
// G_linked_abs_dz (G_linked + chain_moment_offset(first)) from tmpG moment first + j; the moments are those with
// m >= abs_dz_m_min, and the words fill the abs_dz slabs once.
void check_abs_dz(const Layout& L, const Chains& ch, int nl, int m_lo, int nm) {
  const std::string tag = std::string(L.name) + ", abs_dz nl " + std::to_string(nl) + ", m_lo " + std::to_string(m_lo) +
                          ", nm " + std::to_string(nm) + ": ";
  const AbsDzMoments r = abs_dz_moment_range(nl, m_lo, nm);
  bool moments_ok = true, global_ok = true;
  for (int m_local = 0; m_local < nm; m_local++) {
    for (int l = 0; l < nl; l++) {
      const int idlm = l + nl*m_local, m = m_lo + m_local;  // the rank's (l, m) moments, written out
      const bool held = idlm >= r.first && idlm < r.first + r.count;
      moments_ok = moments_ok && held == (m >= abs_dz_m_min);
      if (held) global_ok = global_ok && hermite_moment(r.first + (idlm - r.first), nl, m_lo) == static_cast<unsigned>(m);
    }
  }
  check(moments_ok, tag + "the chains hold exactly the moments m >= abs_dz_m_min");
  check(global_ok, tag + "hermite_moment gives each held moment's global Hermite index");
  bool words_ok = true, once_ok = true;
  for (int c = 0; c < ch.n_classes; c++) {
    const int n_links = ch.n_links[c], nc = ch.n_chains[c];
    const std::size_t slabs = chain_moment_offset(L.nz, n_links, nc, r.first);
    std::vector<unsigned char> written(static_cast<std::size_t>(n_links)*nc*L.nz*r.count, 0);
    for (int idk = 0; idk < n_links*nc; idk++) {
      const int k = chain_point(ch.ikx[c][idk], ch.iky[c][idk], L.nx, L.ny);
      if (k < 0 || k >= ch.naky*ch.nakx) { words_ok = false; continue; }
      const ChainLine line = chain_line(L.nz, ch.p_map[k], ch.n_links_map[k], ch.n_map[k], ch.n_chains_map[k]);
      for (int j = 0; j < r.count; j++) {
        for (int z = 0; z < L.nz; z += L.nz - 1 > 0 ? L.nz - 1 : 1) { // the first and last z
          const std::size_t scatter = line.offset + chain_word(line, z, j);
          const std::size_t gather_full =
            z + static_cast<std::size_t>(L.nz)*(idk + static_cast<std::size_t>(n_links)*nc*(r.first + j));
          words_ok = words_ok && slabs + scatter == gather_full;
          if (scatter < written.size()) written[scatter]++;
        }
      }
    }
    // only z = 0 and nz - 1 were visited: count those words
    for (std::size_t w = 0; w < written.size(); w++) {
      const std::size_t z = w % L.nz;
      if (z == 0 || z == static_cast<std::size_t>(L.nz - 1)) once_ok = once_ok && written[w] == 1;
    }
  }
  check(words_ok, tag + "each abs_dz word is linkedCopy's word in the abs_dz slabs");
  check(once_ok, tag + "the abs_dz slabs are written once");
}

}  // namespace

// chain_producer_launch on devices of 1 thread slot, an A100's 108 x 2048 and an RTX 5090's 170 x 1536, with the grid
// z limit at 65535 and at 5, for the two producers' moments per thread (no bound, 4) and for 1:
//   - whole blocks of at most 256 threads (the kernels' __launch_bounds__) cover every chain point and z, with no
//     block beyond them;
//   - 1 <= grid_z <= the limit, and no block of moments beyond one thread per moment (the kernels stride over the
//     moments when grid_z has fewer);
//   - grid_z is the fewest blocks of moments that give the device its resident threads and leave no thread more than
//     the given moments: both hold unless grid_z stopped at one thread per moment or at the limit, and with one block
//     of moments fewer one of them fails.
void check_launch() {
  bool blocks = true, covers = true, bounds = true, enough = true, fewest = true;
  for (const int resident : {1, 108*2048, 170*1536})
    for (const int max_z : {65535, 5})
      for (const int per_thread : {streaming_rhs_linked_moments_per_thread, hypercollisions_kz_linked_moments_per_thread, 1})
        for (const int n_points : {1, 3, 6, 8, 9, 16, 2016, 2794, 100000})
          for (const int nz : {1, 3, 4, 24, 48, 96})
            for (const int n_moments : {0, 1, 7, 8, 9, 20, 32, 33, 52, 64, 720, 768, 1000000}) {
              const ChainProducerLaunch c = chain_producer_launch(n_points, nz, n_moments, per_thread, resident, max_z);
              const long gx = c.grid_x, gy = c.grid_y, gz = c.grid_z, bz = c.block_z;
              const long plane_threads = gx*gy*c.block_x*c.block_y*bz;
              const long gz_one_thread_per_moment = n_moments < 1 ? 1 : 1 + (n_moments - 1)/bz;
              // the most moments a thread walks with g blocks of moments: ceil(n_moments / (g block_z))
              const auto walked = [&](long g) { return n_moments < 1 ? 0 : 1 + (n_moments - 1)/(g*bz); };
              blocks = blocks && c.block_x*c.block_y*c.block_z <= 256 && c.block_x >= 1 && c.block_y >= 1 && bz >= 1;
              covers = covers && gx*c.block_x >= n_points && (gx - 1)*c.block_x < n_points
                              && gy*c.block_y >= nz && (gy - 1)*c.block_y < nz;
              bounds = bounds && gz >= 1 && gz <= max_z && gz <= gz_one_thread_per_moment;
              enough = enough && ((gz*plane_threads >= resident && walked(gz) <= per_thread)
                                  || gz == gz_one_thread_per_moment || gz == max_z);
              fewest = fewest && (gz == 1 || (gz - 1)*plane_threads < resident || walked(gz - 1) > per_thread);
            }
  check(blocks, "chain_producer_launch: blocks of at most 256 threads");
  check(covers, "chain_producer_launch: whole blocks cover every chain point and z, none beyond");
  check(bounds, "chain_producer_launch: 1 <= grid_z <= the grid limit and one thread per moment");
  check(enough, "chain_producer_launch: resident threads filled and moments per thread kept, unless the moments or the limit stop grid_z");
  check(fewest, "chain_producer_launch: no block of moments more than those two need");
  // the decks on an A100: grid z of the streaming producer (Nl Nm moments) and of the kz producer (Nl (Nm - 3))
  const auto gz = [](int n_points, int nz, int n_moments, int per_thread) {
    return chain_producer_launch(n_points, nz, n_moments, per_thread, 108*2048, 65535).grid_z;
  };
  const int all = streaming_rhs_linked_moments_per_thread, kz = hypercollisions_kz_linked_moments_per_thread;
  check(gz(22*127, 24, 32, all) == 1 && gz(22*127, 24, 20, kz) == 1, "chain_producer_launch: cyc on an A100, grid z 1 and 1");
  check(gz(32*63, 48, 64, all) == 1 && gz(32*63, 48, 52, kz) == 2, "chain_producer_launch: w7x on an A100, grid z 1 and 2");
  check(gz(8, 96, 768, all) == 36 && gz(8, 96, 720, kz) == 36, "chain_producer_launch: lin_ke on an A100, grid z 36 and 36");
  check(gz(16, 96, 768, all) == 18 && gz(16, 96, 720, kz) == 23, "chain_producer_launch: lin_ma on an A100, grid z 18 and 23");
  // and of the k_z operator's gather h_gather_linked (Nl Nm moments on one rank)
  const int h = h_gather_linked_moments_per_thread;
  check(gz(22*127, 24, 32, h) == 1 && gz(32*63, 48, 64, h) == 2 && gz(8, 96, 768, h) == 36 && gz(16, 96, 768, h) == 24,
        "chain_producer_launch: h_gather_linked on an A100, grid z cyc 1, w7x 2, lin_ke 36, lin_ma 24");
}

// chain_grid_words against linkedCopyBackAll's scatter (device_funcs.cu: its idlink from the maps, at the unmasked compact points)
void check_grid_words(const Layout& L, const Chains& ch) {
  const std::string tag = std::string(L.name) + ": ";
  const int nakx = ch.nakx, naky = ch.naky;
  std::vector<const int*> kx(ch.n_classes), ky(ch.n_classes);
  for (int c = 0; c < ch.n_classes; c++) { kx[c] = ch.ikx[c].data(); ky[c] = ch.iky[c].data(); }
  const std::vector<ChainGridWord> words = linked_chains::chain_grid_words(ch.n_classes, ch.n_links.data(),
                                                                           ch.n_chains.data(), ky.data(), kx.data(),
                                                                           L.nx, nakx, naky, L.nz);
  const std::size_t compact_n = element_count(nakx, naky, L.nz);
  check(words.size() == compact_n, tag + "chain_grid_words has nakx naky nz entries");
  if (words.size() != compact_n) return;
  std::vector<std::vector<int>> hits(ch.n_classes);
  for (int c = 0; c < ch.n_classes; c++) hits[c].assign(static_cast<std::size_t>(L.nz)*ch.n_links[c]*ch.n_chains[c], 0);
  bool set_ok = true, word_ok = true;
  for (int z = 0; z < L.nz; z++) {
    for (int iakx = 0; iakx < nakx; iakx++) {
      const int idx = compact_kx_to_fft_kx(iakx, L.nx, nakx);
      for (int idy = 0; idy < naky; idy++) {
        const ChainGridWord w = words[idy + static_cast<std::size_t>(naky)*(iakx + static_cast<std::size_t>(nakx)*z)];
        if (!unmasked(idx, idy, L.nx, L.ny)) { set_ok = set_ok && w.c == -1; continue; }
        const int k = chain_point(idx, idy, L.nx, L.ny);
        const int c = ch.c_map[k];
        // linkedCopyBackAll's idlink at idlm = 0
        const long idlink = z + static_cast<long>(L.nz)*(ch.p_map[k] + ch.n_links_map[k]*static_cast<long>(ch.n_map[k]));
        set_ok = set_ok && w.c == c;
        word_ok = word_ok && w.c == c && static_cast<long>(w.word) == idlink;
        if (w.c == c && idlink >= 0 && idlink < static_cast<long>(hits[c].size())) hits[c][idlink]++;
      }
    }
  }
  // every word of moment 0 once, but those of (0, 0)'s chain point (its z points), which the scatter skips
  long unhit = 0;
  bool once = true;
  for (int c = 0; c < ch.n_classes; c++) {
    for (int h : hits[c]) { once = once && h <= 1; unhit += h == 0; }
  }
  check(set_ok, tag + "chain_grid_words names a class at every compact mode except (0, 0)");
  check(word_ok, tag + "chain_grid_words' class and word are linkedCopyBackAll's (maps, idlm = 0)");
  check(once && unhit == L.nz, tag + "chain_grid_words reaches each word of moment 0 once, all but (0, 0)'s nz");

  // every (l, m) moment: linkedCopy writes element (iky, ikx, z, idlm) of chain point idk of class c to word
  // z + nz (idk + nLinks nChains idlm); the compact grid view reaches it at word + stride idlm (stride:
  // chain_grid_strides with nz points per link, as GradParallelLinked passes it), at every point but (0, 0)
  const int nmoms = 3;
  bool all_moments = true;
  long reached = 0;
  const std::vector<std::size_t> strides = linked_chains::chain_grid_strides(ch.n_classes, ch.n_links.data(),
                                                                             ch.n_chains.data(), L.nz);
  for (int c = 0; c < ch.n_classes; c++) {
    const std::size_t stride = strides[c];
    for (int idk = 0; idk < ch.n_links[c]*ch.n_chains[c]; idk++) {
      const int iky = ch.iky[c][idk], ikx = ch.ikx[c][idk];
      const int iakx = fft_kx_to_compact_kx(ikx, L.nx, nakx);
      for (int z = 0; z < L.nz; z++) {
        const ChainGridWord w = words[iky + static_cast<std::size_t>(naky)*(iakx + static_cast<std::size_t>(nakx)*z)];
        for (int idlm = 0; idlm < nmoms; idlm++) {
          const long idlink = z + static_cast<long>(L.nz)*(idk + static_cast<long>(ch.n_links[c])*ch.n_chains[c]*idlm);
          if (iky == 0 && ikx == 0) { all_moments = all_moments && w.c == -1; continue; }
          all_moments = all_moments && w.c == c && static_cast<long>(w.word + stride*idlm) == idlink;
          reached++;
        }
      }
    }
  }
  check(all_moments && reached == static_cast<long>(nmoms)*L.nz*(static_cast<long>(ch.naky)*ch.nakx - 1),
        tag + "chain_grid_words + stride idlm is linkedCopy's word of every moment (idlm 0, 1, 2) but (0, 0)'s");
}

// A partition of the compact NTFT grid points (every (iky, iakx) kept by the 2/3 rule, (0, 0) included, at every z) into
// chains of three classes, in kFill_ntft's compact encoding (iky; iakx + nakx z): iky % 3 == 0, one chain per (iky, iakx)
// along z (nz points); iky % 3 == 1, two chains per (iky, iakx), each half of z walked downwards (nz/2 points); iky % 3 == 2,
// one chain per iky over every iakx and z (nakx nz points). Production chains come from member code of
// GradParallelNTFT (get_mode_nums_ntft, kFill_ntft), which needs the run's m0 shifts; ntft_chain_grid_words only reads
// the arrays, so any partition in that encoding tests it.
struct NtftChains {
  std::vector<int> n_links, n_chains;
  std::vector<std::vector<int>> iky, ikxdz;
};

NtftChains ntft_partition(int nx, int ny, int nz) {
  const int naky = evolved_ky_count(ny), nakx = evolved_kx_count(nx);
  NtftChains t;
  t.n_links = {nz, nz/2, nakx*nz};
  t.n_chains.assign(3, 0);
  t.iky.resize(3); t.ikxdz.resize(3);
  for (int iky = 0; iky < naky; iky++) {
    const int c = iky % 3;
    for (int iakx = 0; iakx < nakx; iakx++) {
      if (c == 0) {
        for (int z = 0; z < nz; z++) { t.iky[0].push_back(iky); t.ikxdz[0].push_back(iakx + nakx*z); }
        t.n_chains[0]++;
      } else if (c == 1) {
        for (int h = 0; h < 2; h++) {
          for (int z = (h + 1)*(nz/2) - 1; z >= h*(nz/2); z--) { t.iky[1].push_back(iky); t.ikxdz[1].push_back(iakx + nakx*z); }
          t.n_chains[1]++;
        }
      } else {
        for (int z = 0; z < nz; z++) { t.iky[2].push_back(iky); t.ikxdz[2].push_back(iakx + nakx*z); }
      }
    }
    if (c == 2) t.n_chains[2]++;
  }
  return t;
}

// ntft_chain_grid_words against linkedCopyNTFT's index (device_funcs.cu: chain point idpn of class c holds compact element
// (iky, ikxdz % nakx, z = ikxdz / nakx, idlm) at word idpn + nLinks nChains idlm), every moment idlm < 3, every compact
// point (0, 0) included, and class -1 on an omitted chain
void check_ntft_grid_words(int nx, int ny, int nz) {
  const std::string tag = "NTFT nx " + std::to_string(nx) + " ny " + std::to_string(ny) + " nz " + std::to_string(nz) + ": ";
  const int nakx = evolved_kx_count(nx), naky = evolved_ky_count(ny), nmoms = 3;
  const NtftChains t = ntft_partition(nx, ny, nz);
  std::vector<const int*> iky(3), ikxdz(3);
  for (int c = 0; c < 3; c++) { iky[c] = t.iky[c].data(); ikxdz[c] = t.ikxdz[c].data(); }
  const std::vector<ChainGridWord> words = linked_chains::ntft_chain_grid_words(3, t.n_links.data(), t.n_chains.data(),
                                                                                iky.data(), ikxdz.data(), nakx, naky, nz);
  const std::size_t compact_n = element_count(nakx, naky, nz);
  check(words.size() == compact_n, tag + "ntft_chain_grid_words has nakx naky nz entries");
  if (words.size() != compact_n) return;
  const std::vector<std::size_t> strides = linked_chains::chain_grid_strides(3, t.n_links.data(), t.n_chains.data(), 1);
  std::vector<int> hits(words.size(), 0);
  bool word_ok = true;
  for (int c = 0; c < 3; c++) {
    const long n = static_cast<long>(t.n_links[c])*t.n_chains[c];
    check(static_cast<long>(t.iky[c].size()) == n, tag + "the partition's class " + std::to_string(c) + " is whole");
    for (long idpn = 0; idpn < n; idpn++) {
      const int iakx = t.ikxdz[c][idpn] % nakx, z = t.ikxdz[c][idpn] / nakx;
      const std::size_t g = t.iky[c][idpn] + static_cast<std::size_t>(naky)*(iakx + static_cast<std::size_t>(nakx)*z);
      hits[g]++;
      for (int idlm = 0; idlm < nmoms; idlm++)  // linkedCopyNTFT's idlink = idpn + nLinks (idn + nChains idlm)
        word_ok = word_ok && words[g].c == c &&
                  static_cast<long>(words[g].word + strides[c]*idlm) == idpn + static_cast<long>(t.n_links[c])*
                                                                       t.n_chains[c]*idlm;
    }
  }
  bool set_ok = true;
  for (std::size_t g = 0; g < compact_n; g++) {
    set_ok = set_ok && hits[g] == 1 && words[g].c >= 0;
  }
  // Omitting the first chain of class 0 (iky = 0, iakx = 0, z in [0, nz)) leaves its nz slots at class -1.
  NtftChains partial = t;
  partial.n_chains[0]--;
  const int* p_iky[3] = {partial.iky[0].data() + nz, partial.iky[1].data(), partial.iky[2].data()};
  const int* p_ikxdz[3] = {partial.ikxdz[0].data() + nz, partial.ikxdz[1].data(), partial.ikxdz[2].data()};
  const std::vector<ChainGridWord> partial_words = linked_chains::ntft_chain_grid_words(
      3, partial.n_links.data(), partial.n_chains.data(), p_iky, p_ikxdz, nakx, naky, nz);
  for (int z = 0; z < nz; z++) {
    const std::size_t g0 = static_cast<std::size_t>(naky)*nakx*z;
    set_ok = set_ok && partial_words[g0].c == -1 && partial_words[g0].word == 0u;
  }
  check(set_ok, tag + "every compact chain point once, (0, 0) included, and class -1 off the chains");
  check(word_ok, tag + "ntft_chain_grid_words' class and word + nLinks nChains idlm are linkedCopyNTFT's (idlm 0, 1, 2)");
}

int main() {
  check_launch();
  // The decks' layouts (nz = ntheta (2 nperiod - 1); jtwist of both signs, the sign follows the geometry), periodic
  // (jtwist = 2 nx: one link per chain) and small odd grids
  const Layout layouts[] = {
    {"cyc, jtwist 5", 192, 64, 5, 24, 13},     {"cyc, jtwist -5", 192, 64, -5, 24, 13},
    {"w7x, jtwist 1", 96, 96, 1, 48, 19},      {"w7x, jtwist -1", 96, 96, -1, 48, 19},
    {"lin_ke", 1, 22, 1, 96, 1},               {"lin_kbm", 1, 16, 1, 96, 1},
    {"lin_ma", 1, 46, -1, 96, 1},              {"cyc periodic", 192, 64, 384, 24, 1},
    {"nx 7 ny 10 jtwist 2", 7, 10, 2, 5, -1},  {"nx 16 ny 4 jtwist -3", 16, 4, -3, 1, -1},
    {"nx 4 ny 1 jtwist 1", 4, 1, 1, 3, -1},
  };
  for (const Layout& L : layouts) {
    const Chains ch = build(L);
    if (L.expected_classes >= 0)
      check(ch.n_classes == L.expected_classes, std::string(L.name) + ": " + std::to_string(ch.n_classes) +
            " classes, expected " + std::to_string(L.expected_classes));
    check_chain_points(L, ch);
    check_grid_words(L, ch);
    for (const auto& lm : {std::pair<int, int>{1, 1}, {1, 3}, {4, 8}, {3, 5}}) check_links(L, ch, lm.first, lm.second);
    for (int nl = 1; nl <= 4; nl++)
      for (int m_lo = 0; m_lo <= 9; m_lo++)
        for (int nm = 1; nm <= 8; nm++) check_abs_dz(L, ch, nl, m_lo, nm);
    std::cout << L.name << ": " << ch.n_classes << " classes\n";
  }
  for (const auto& d : {std::vector<int>{16, 16, 8}, {16, 16, 4}, {7, 10, 6}, {1, 22, 96}, {192, 64, 24}})
    check_ntft_grid_words(d[0], d[1], d[2]);
  std::cout << (failures == 0 ? "PASS" : "FAIL") << ": " << checks - failures << "/" << checks << " checks\n";
  return failures == 0 ? 0 : 1;
}
