#pragma once
// The grid on which test_guards' Fs69b.ChainWordRefusalStopsSetup reaches FS-69's chain-word refusal through
// GradParallelLinked's setup (gx-notes ab/GUARDS). test_guards_host checks on the CPU that Grids' own limits
// (state_index_violations) pass on it and that linked_chains::class_dims refuses it with the k_z operator's ghost slabs
// and not without them, so the stop the GPU test sees is the chain word's. nx 4, ny 1024, jtwist 4: Nakx 3, Naky 342,
// one class of 1026 one-link chains; nhermite 1 (one ghost slab on each side), nlaguerre 8; ntheta 200000 with nperiod 1
// is Nz 200000: the largest chain word is 4.72e9 (above 2^32 - 1), the state 1.64e9 elements (below 2^31 - 1).
constexpr int kFs69bNx = 4;
constexpr int kFs69bNy = 1024;
constexpr int kFs69bJtwist = 4;
constexpr int kFs69bNtheta = 200000;  // nperiod 1: Nz = ntheta (Parameters makes Nz even, 2 (ntheta / 2))
constexpr int kFs69bNlaguerre = 8;
constexpr int kFs69bNhermite = 1;
