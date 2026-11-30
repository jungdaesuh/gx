// NCCL gate of Grids (perf items APP-01 and S3): a run with one rank creates no NCCL unique id and no communicator and
// leaves the four ncclComm members null, so it pays none of NCCL's device memory or start-up time. On each rank of a
// run with more than one rank, Grids bootstraps one communicator, ncclComm (one unique id, made by rank 0, and
// ncclCommInitRankConfig with splitShare = 1 when every rank is on one node, else 0: NCCL then shares no resources
// with the children), splits the others from it with ncclCommSplit, in one order on every rank (the split is
// collective over the parent), holds them in its members, and destroys each exactly once, the parent last. Across the
// ranks of a layout the colors and keys give each child the membership and rank order of the per-communicator
// bootstrap it replaced.
// This binary defines the NCCL entry points Grids calls as recorders, which replace libnccl's for every caller linked
// into it; build it alone (make test_nccl_gate), never into a binary whose tests need a working NCCL. It also defines
// MPI_Comm_split_type, MPI_Comm_size and MPI_Comm_free over the MPI profiling interface (PMPI_*), so that the node
// query Grids makes reports a chosen number of ranks per node.
// Needs a GPU (Grids allocates device arrays) and only one process: the multi-rank cases run the nprocs > 1 branches of
// Grids as each rank in turn in a one-process MPI world, where MPI_Bcast from root 0 leaves the buffer unchanged; real
// NCCL is not exercised.
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>
#include "gtest/gtest.h"
#include "mpi.h"
#include "parameters.h"
#include "grids.h"

namespace {

// One ncclCommInitRank or ncclCommInitRankConfig call; split_share is -1 for ncclCommInitRank (no config).
struct Bootstrap { int nranks, rank, split_share; };
// One ncclCommSplit call; child is null for NCCL_SPLIT_NOCOLOR.
struct Split { ncclComm_t parent; int color, key; ncclComm_t child; };

// NCCL calls of one Grids lifetime: the number of unique ids, the bootstraps and splits in call order, and the
// communicators handed out (by either) and passed to ncclCommDestroy, in call order.
struct NcclCalls {
  int unique_ids = 0;
  std::vector<Bootstrap> bootstraps;
  std::vector<Split> splits;
  std::vector<ncclComm_t> created, destroyed;
};
NcclCalls nccl_calls;

// Grids' node query (MPI_Comm_split_type) in one lifetime: the calls, whether each was over MPI_COMM_WORLD with
// MPI_COMM_TYPE_SHARED, and how often the node communicator was freed. The node communicator handed back is a real
// duplicate of MPI_COMM_SELF, for which MPI_Comm_size reports node_ranks_reported.
struct NodeQuery { int calls = 0, freed = 0; bool world_shared = true; };
NodeQuery node_query;
MPI_Comm node_comm_handed_out = MPI_COMM_NULL;
int node_ranks_reported = 1;

// Distinct non-null communicator handles; their bytes are never accessed.
char comm_handles[16];

ncclComm_t new_handle()
{
  ncclComm_t comm = reinterpret_cast<ncclComm_t>(&comm_handles[nccl_calls.created.size() % sizeof(comm_handles)]);
  nccl_calls.created.push_back(comm);
  return comm;
}

}

ncclResult_t ncclGetUniqueId(ncclUniqueId* uniqueId)
{
  nccl_calls.unique_ids++;
  *uniqueId = ncclUniqueId{};
  return ncclSuccess;
}

ncclResult_t ncclCommInitRank(ncclComm_t* comm, int nranks, ncclUniqueId, int rank)
{
  nccl_calls.bootstraps.push_back({nranks, rank, -1});
  *comm = new_handle();
  return ncclSuccess;
}

ncclResult_t ncclCommInitRankConfig(ncclComm_t* comm, int nranks, ncclUniqueId, int rank, ncclConfig_t* config)
{
  nccl_calls.bootstraps.push_back({nranks, rank, config ? config->splitShare : -1});
  *comm = new_handle();
  return ncclSuccess;
}

ncclResult_t ncclCommSplit(ncclComm_t comm, int color, int key, ncclComm_t* newcomm, ncclConfig_t*)
{
  *newcomm = color == NCCL_SPLIT_NOCOLOR ? nullptr : new_handle();
  nccl_calls.splits.push_back({comm, color, key, *newcomm});
  return ncclSuccess;
}

ncclResult_t ncclCommDestroy(ncclComm_t comm)
{
  nccl_calls.destroyed.push_back(comm);
  return ncclSuccess;
}

int MPI_Comm_split_type(MPI_Comm comm, int split_type, int, MPI_Info, MPI_Comm* newcomm)
{
  node_query.calls++;
  node_query.world_shared = node_query.world_shared && comm == MPI_COMM_WORLD && split_type == MPI_COMM_TYPE_SHARED;
  const int rc = PMPI_Comm_dup(MPI_COMM_SELF, newcomm);
  node_comm_handed_out = *newcomm;
  return rc;
}

int MPI_Comm_size(MPI_Comm comm, int* size)
{
  if (comm != MPI_COMM_NULL && comm == node_comm_handed_out) {
    *size = node_ranks_reported;
    return MPI_SUCCESS;
  }
  return PMPI_Comm_size(comm, size);
}

int MPI_Comm_free(MPI_Comm* comm)
{
  if (*comm != MPI_COMM_NULL && *comm == node_comm_handed_out) {
    node_query.freed++;
    node_comm_handed_out = MPI_COMM_NULL;
  }
  return PMPI_Comm_free(comm);
}

namespace {

const std::string ONE_ION = "[species]\n z = [1.0]\n mass = [1.0]\n dens = [1.0]\n temp = [1.0]\n tprim = [2.0]\n"
  " fprim = [0.8]\n vnewk = [0.0]\n type = [\"ion\"]\n[Boltzmann]\n add_Boltzmann_species = true\n";
const std::string ION_ELECTRON = "[species]\n z = [1.0, -1.0]\n mass = [1.0, 2.7e-4]\n dens = [1.0, 1.0]\n"
  " temp = [1.0, 1.0]\n tprim = [2.0, 2.0]\n fprim = [0.8, 0.8]\n vnewk = [0.0, 0.0]\n type = [\"ion\", \"electron\"]\n"
  "[Boltzmann]\n add_Boltzmann_species = false\n";

// A linked s-alpha deck with nhermite = 8 (2 moments per rank at nprocs_m = 4) and the given species, written to
// <new temporary directory>/deck.in and removed with this object. Throws (a test failure under gtest) if the directory
// or the deck cannot be written.
class DeckFile {
public:
  DeckFile(int nspecies, const std::string& species) {
    std::string dir_template = (std::filesystem::temp_directory_path() / "gx_test_nccl_XXXXXX").string();
    if (mkdtemp(dir_template.data()) == nullptr)
      throw std::system_error(errno, std::generic_category(), "mkdtemp " + dir_template);
    dir_ = dir_template;
    stem_ = (dir_ / "deck").string();
    std::ofstream deck(stem_ + ".in");
    deck <<
      "[Dimensions]\n ntheta = 16\n nperiod = 1\n ny = 16\n nx = 16\n nhermite = 8\n nlaguerre = 2\n"
      " nspecies = " << nspecies << "\n"
      "[Domain]\n y0 = 10.0\n boundary = \"linked\"\n"
      "[Time]\n dt = 0.05\n nstep = 10\n"
      "[Initialization]\n"
      "[Forcing]\n"
      "[Geometry]\n geo_option = \"s-alpha\"\n" << species;
    deck.close();
    if (deck.fail()) {
      std::filesystem::remove_all(dir_);
      throw std::runtime_error("could not write the deck " + stem_ + ".in");
    }
  }
  ~DeckFile() { std::filesystem::remove_all(dir_); }
  char* name() { return stem_.data(); }
private:
  std::filesystem::path dir_;
  std::string stem_;
};

// The four ncclComm members of a constructed Grids.
struct GridsComms { ncclComm_t all, s, m, m0; };

// What one Grids lifetime did: its NCCL calls, its node query, and its communicator members after construction.
struct GridsLifetime { NcclCalls calls; NodeQuery node; GridsComms comms; };

// Constructs and destroys the Grids of the deck as rank iproc of nprocs ranks, node_ranks of them on its node.
GridsLifetime grids_lifetime(int iproc, int nprocs, int nspecies, const std::string& species, int node_ranks)
{
  DeckFile file(nspecies, species);
  Parameters pars(iproc, nprocs, MPI_COMM_WORLD);
  pars.get_nml_vars(file.name());
  nccl_calls = NcclCalls{};
  node_query = NodeQuery{};
  node_ranks_reported = node_ranks;
  Grids* grids = new Grids(&pars);
  const GridsComms comms{grids->ncclComm, grids->ncclComm_s, grids->ncclComm_m, grids->ncclComm_m0};
  delete grids;
  return {nccl_calls, node_query, comms};
}

// Each communicator created is destroyed exactly once and nothing else is destroyed: a leak, a double destroy (of an
// aliased communicator, say) or the destroy of a handle never created (a null ncclComm_m0, say) fails this. The split
// children share the parent's resources, so the parent (the bootstrapped communicator) must be destroyed last.
void expect_each_created_comm_destroyed_once_parent_last(NcclCalls calls, ncclComm_t parent)
{
  ASSERT_TRUE(!calls.destroyed.empty()) << "Grids destroyed no communicator";
  EXPECT_EQ(calls.destroyed.back(), parent) << "the parent ncclComm must be destroyed after its split children";
  std::sort(calls.created.begin(), calls.created.end());
  std::sort(calls.destroyed.begin(), calls.destroyed.end());
  EXPECT_EQ(std::adjacent_find(calls.created.begin(), calls.created.end()), calls.created.end())
    << "harness self-check: the recorder handed out one communicator handle twice";
  EXPECT_EQ(calls.destroyed, calls.created) << "Grids did not destroy exactly the communicators it created";
}

// The one bootstrap of a multi-rank Grids: one node query over MPI_COMM_WORLD (its communicator freed), then
// ncclCommInitRankConfig over all nprocs ranks as rank iproc, splitShare 1 when all nprocs are on one node, else 0.
void expect_one_bootstrap(const GridsLifetime& run, int iproc, int nprocs, int node_ranks)
{
  EXPECT_EQ(run.node.calls, 1) << "a multi-rank Grids asks MPI once for its node's ranks";
  EXPECT_TRUE(run.node.world_shared) << "the node query must split MPI_COMM_WORLD by MPI_COMM_TYPE_SHARED";
  EXPECT_EQ(run.node.freed, 1) << "the node communicator must be freed";
  EXPECT_EQ(run.calls.unique_ids, iproc == 0 ? 1 : 0) << "rank 0, and only rank 0, creates the one NCCL unique id";
  ASSERT_EQ(run.calls.bootstraps.size(), 1u) << "a multi-rank Grids bootstraps exactly one communicator";
  const Bootstrap b = run.calls.bootstraps[0];
  EXPECT_EQ(b.nranks, nprocs) << "the bootstrapped communicator spans every rank";
  EXPECT_EQ(b.rank, iproc) << "the bootstrapped communicator's rank is iproc";
  EXPECT_EQ(b.split_share, node_ranks == nprocs ? 1 : 0)
    << node_ranks << " of " << nprocs << " ranks on the node: the parent shares its resources (splitShare 1) exactly "
    "when every rank is on one node; a multi-node parent would cap an intra-node child's channels";
  for (const Split& sp : run.calls.splits)
    EXPECT_EQ(sp.parent, run.comms.all) << "every child must be split from ncclComm";
}

TEST(NcclGate, OneRankNeverCallsNccl) {
  const GridsLifetime run = grids_lifetime(0, 1, 1, ONE_ION, 1);
  EXPECT_EQ(run.node.calls, 0) << "a single-rank run asked MPI for its node's ranks";
  EXPECT_EQ(run.calls.unique_ids, 0) << "a single-rank run created an NCCL unique id";
  EXPECT_EQ(run.calls.bootstraps.size(), 0u) << "a single-rank run initialised an NCCL communicator";
  EXPECT_EQ(run.calls.splits.size(), 0u) << "a single-rank run split an NCCL communicator";
  EXPECT_EQ(run.calls.destroyed.size(), 0u) << "a single-rank run destroyed an NCCL communicator";
  EXPECT_EQ(run.comms.all, nullptr) << "a single-rank Grids holds a non-null ncclComm";
  EXPECT_EQ(run.comms.s, nullptr) << "a single-rank Grids holds a non-null ncclComm_s";
  EXPECT_EQ(run.comms.m, nullptr) << "a single-rank Grids holds a non-null ncclComm_m";
  EXPECT_EQ(run.comms.m0, nullptr) << "a single-rank Grids holds a non-null ncclComm_m0";
}

// Hermite split: nprocs = 2 > nspecies = 1 gives nprocs_s = 1, nprocs_m = 2. Rank 0 (iproc_m = 0) holds ncclComm and
// the children ncclComm_s, ncclComm_m and its own ncclComm_m0 (nprocs_m > 1), and destroys those four.
TEST(NcclGate, TwoRanksHermiteSplitRankZeroHoldsFourCommunicators) {
  const GridsLifetime run = grids_lifetime(0, 2, 1, ONE_ION, 2);
  expect_one_bootstrap(run, 0, 2, 2);
  EXPECT_EQ(run.calls.splits.size(), 3u) << "with nprocs_m > 1 every rank makes three splits";
  EXPECT_EQ(run.calls.created.size(), 4u) << "Hermite split, rank 0: four communicators expected";
  EXPECT_NE(run.comms.m0, nullptr) << "rank 0 (iproc_m = 0) of a Hermite split must hold its ncclComm_m0";
  EXPECT_NE(run.comms.m0, run.comms.all) << "with nprocs_m > 1, ncclComm_m0 must be its own communicator";
  expect_each_created_comm_destroyed_once_parent_last(run.calls, run.comms.all);
}

// Hermite split, rank 1: iproc_m = 1, iproc_s = 0. It still makes the ncclComm_m0 split (collective over ncclComm),
// with NCCL_SPLIT_NOCOLOR, so ncclComm_m0 stays null and is neither created nor destroyed.
TEST(NcclGate, TwoRanksHermiteSplitRankOneHasNoM0Communicator) {
  const GridsLifetime run = grids_lifetime(1, 2, 1, ONE_ION, 2);
  expect_one_bootstrap(run, 1, 2, 2);
  ASSERT_EQ(run.calls.splits.size(), 3u) << "with nprocs_m > 1 every rank makes three splits";
  EXPECT_EQ(run.calls.splits[2].color, NCCL_SPLIT_NOCOLOR) << "rank 1 (iproc_m = 1) is outside ncclComm_m0";
  EXPECT_EQ(run.calls.created.size(), 3u) << "Hermite split, rank 1: three communicators expected";
  EXPECT_EQ(run.comms.m0, nullptr) << "rank 1 (iproc_m = 1) must hold no ncclComm_m0";
  expect_each_created_comm_destroyed_once_parent_last(run.calls, run.comms.all);
}

// Species split: nprocs = 2 = nspecies gives nprocs_s = 2, nprocs_m = 1. ncclComm, ncclComm_s and ncclComm_m;
// ncclComm_m0 is an alias of ncclComm (nprocs_m == 1, no split), so three communicators are destroyed, ncclComm once.
TEST(NcclGate, TwoRanksSpeciesSplitHoldsThreeCommunicators) {
  const GridsLifetime run = grids_lifetime(0, 2, 2, ION_ELECTRON, 2);
  expect_one_bootstrap(run, 0, 2, 2);
  EXPECT_EQ(run.calls.splits.size(), 2u) << "with nprocs_m == 1 every rank makes two splits";
  EXPECT_EQ(run.calls.created.size(), 3u) << "species split, rank 0: three communicators expected";
  EXPECT_EQ(run.comms.m0, run.comms.all) << "with nprocs_m == 1, ncclComm_m0 must alias ncclComm";
  expect_each_created_comm_destroyed_once_parent_last(run.calls, run.comms.all);
}

// Child communicators of one split call (its index in call order), from every rank's (color, key): the members of each
// child in child-rank order (key, then parent rank, as NCCL orders them), the children sorted by first member. Ranks
// passing NCCL_SPLIT_NOCOLOR are in no child.
using Groups = std::vector<std::vector<int>>;
Groups split_groups(const std::vector<GridsLifetime>& ranks, size_t call)
{
  std::map<int, std::vector<std::pair<int, int>>> by_color;  // color -> (key, parent rank)
  for (size_t r = 0; r < ranks.size(); r++) {
    const Split sp = ranks[r].calls.splits.at(call);
    if (sp.color != NCCL_SPLIT_NOCOLOR) by_color[sp.color].push_back({sp.key, static_cast<int>(r)});
  }
  Groups groups;
  for (auto& [color, members] : by_color) {
    std::sort(members.begin(), members.end());
    std::vector<int> g;
    for (const auto& [key, rank] : members) g.push_back(rank);
    groups.push_back(g);
  }
  std::sort(groups.begin(), groups.end());
  return groups;
}

// One rank's destroys, as roles, must be a subsequence of [m0, m, s, ncclComm]: ncclCommDestroy is an intra-node
// collective of each communicator, so every rank must destroy in one total order, or two ranks can each wait in a
// different communicator's destroy (a hang). m0 counts only where it is its own communicator (not the alias, not null).
void expect_destroy_order_m0_m_s_all(const GridsLifetime& run, int rank)
{
  std::vector<ncclComm_t> order;
  if (run.comms.m0 != nullptr && run.comms.m0 != run.comms.all) order.push_back(run.comms.m0);
  order.insert(order.end(), {run.comms.m, run.comms.s, run.comms.all});
  size_t next = 0;
  for (ncclComm_t destroyed : run.calls.destroyed) {
    while (next < order.size() && order[next] != destroyed) next++;
    ASSERT_LT(next, order.size())
      << "rank " << rank << " destroys its communicators out of the order m0, m, s, ncclComm";
    next++;
  }
}

// Every rank of a layout, then the children its splits form against the membership and rank order of the bootstraps
// they replaced (8d3f196b: ncclComm_s = ncclCommInitRank(nprocs_m, ncclId_s[iproc_s], iproc_m), ncclComm_m =
// ncclCommInitRank(nprocs_s, ncclId_m[iproc_m], iproc_s), ncclComm_m0 = ncclCommInitRank(nprocs_s, ncclId_m0, iproc_s)
// where iproc_m == 0; rank = iproc_m + nprocs_m iproc_s), written out per layout. expected_m0 empty: no m0 split.
// node_ranks ranks per node: nprocs (one node, children share the parent's resources) or fewer (several nodes, none).
void expect_split_membership(int nprocs, int node_ranks, int nspecies, const std::string& species,
                             const Groups& expected_s, const Groups& expected_m, const Groups& expected_m0)
{
  std::vector<GridsLifetime> ranks;
  for (int r = 0; r < nprocs; r++) ranks.push_back(grids_lifetime(r, nprocs, nspecies, species, node_ranks));
  const size_t nsplits = expected_m0.empty() ? 2 : 3;
  for (int r = 0; r < nprocs; r++) {
    expect_one_bootstrap(ranks[r], r, nprocs, node_ranks);
    ASSERT_EQ(ranks[r].calls.splits.size(), nsplits) << "rank " << r << " must make every split (collective)";
    EXPECT_EQ(ranks[r].calls.splits[0].child, ranks[r].comms.s) << "rank " << r << ": split 0 is ncclComm_s";
    EXPECT_EQ(ranks[r].calls.splits[1].child, ranks[r].comms.m) << "rank " << r << ": split 1 is ncclComm_m";
    if (nsplits == 3)
      EXPECT_EQ(ranks[r].calls.splits[2].child, ranks[r].comms.m0) << "rank " << r << ": split 2 is ncclComm_m0";
    else
      EXPECT_EQ(ranks[r].comms.m0, ranks[r].comms.all) << "rank " << r << ": ncclComm_m0 must alias ncclComm";
    expect_each_created_comm_destroyed_once_parent_last(ranks[r].calls, ranks[r].comms.all);
    expect_destroy_order_m0_m_s_all(ranks[r], r);
  }
  EXPECT_EQ(split_groups(ranks, 0), expected_s) << "ncclComm_s membership or rank order differs from 8d3f196b's";
  EXPECT_EQ(split_groups(ranks, 1), expected_m) << "ncclComm_m membership or rank order differs from 8d3f196b's";
  if (nsplits == 3)
    EXPECT_EQ(split_groups(ranks, 2), expected_m0)
      << "ncclComm_m0 membership or rank order differs from 8d3f196b's";
}

// One node: the children share the parent's resources (splitShare 1).
TEST(NcclGate, MembershipTwoRanksHermiteSplit) {  // nprocs_s 1, nprocs_m 2
  expect_split_membership(2, 2, 1, ONE_ION, {{0, 1}}, {{0}, {1}}, {{0}});
}

TEST(NcclGate, MembershipTwoRanksSpeciesSplit) {  // nprocs_s 2, nprocs_m 1
  expect_split_membership(2, 2, 2, ION_ELECTRON, {{0}, {1}}, {{0, 1}}, {});
}

TEST(NcclGate, MembershipFourRanksBothSplits) {  // nprocs_s 2, nprocs_m 2
  expect_split_membership(4, 4, 2, ION_ELECTRON, {{0, 1}, {2, 3}}, {{0, 2}, {1, 3}}, {{0, 2}});
}

TEST(NcclGate, MembershipFourRanksHermiteSplit) {  // nprocs_s 1, nprocs_m 4
  expect_split_membership(4, 4, 1, ONE_ION, {{0, 1, 2, 3}}, {{0}, {1}, {2}, {3}}, {{0}});
}

// Several nodes: no sharing (splitShare 0), the same membership, order and destroy order.
TEST(NcclGate, MembershipTwoRanksHermiteSplitOnTwoNodes) {  // nprocs_s 1, nprocs_m 2; one rank per node
  expect_split_membership(2, 1, 1, ONE_ION, {{0, 1}}, {{0}, {1}}, {{0}});
}

TEST(NcclGate, MembershipFourRanksBothSplitsOnTwoNodes) {  // nprocs_s 2, nprocs_m 2; each species block on one node
  expect_split_membership(4, 2, 2, ION_ELECTRON, {{0, 1}, {2, 3}}, {{0, 2}, {1, 3}}, {{0, 2}});
}

}

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  const int status = RUN_ALL_TESTS();
  MPI_Finalize();
  return status;
}
