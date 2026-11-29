#pragma once
#include "gpu_defs.h"
#include "get_error.h"
#include <mpi.h>
#include <cstring>

// One time step recorded as a CUDA graph and replayed (B6 / APP-10). A step whose key repeats the previous step's runs
// as the graph recorded for that key (recorded from a private capture stream if the current graph has another key, so a
// key that returns after another one is recorded again). On one rank the graph is replayed on the legacy default stream
// (stream 0); on multiple ranks (NCCL stream-ordered collectives/P2P) it is captured with ThreadLocal mode after
// draining stream 0 and replayed on capture_stream_ (cudaStreamDefault, blocking, so it stays ordered against stream-0
// diagnostics, restarts, and ScratchArena poison). If capture or instantiation fails on any rank, all ranks
// collectively disable capture and fall back to uncaptured execution on stream 0.
// A step with a new key runs uncaptured: the first step of a run then loads every kernel, library module, and NCCL
// channel before any capture, and arguments that change at every step are never recorded. No CUDA resource exists
// before the first record.
class StepGraph {
 public:
  // What the step's work depends on that may change from step to step: dt (compared bit for bit) and the state and
  // field arrays the step reads and writes (MomentsG**, Fields*). Every other argument of the work must stay fixed for
  // the owner's lifetime: the objects in those arrays and the device memory they own, parameters, geometry and the
  // owner's buffers. A step that computes its dt on the device and takes none by value (StepDt) passes 0 for dt; its
  // record then also holds the linear frequencies by value (StepDt::issue, from Linear::get_max_frequency), so they
  // must stay fixed for the run too (Linear's contract).
  struct Key {
    double dt;
    const void* state;
    const void* fields;
  };

  StepGraph() = default;
  StepGraph(bool multi_rank, MPI_Comm comm) : multi_rank_(multi_rank), comm_(comm) {}
  ~StepGraph();
  StepGraph(const StepGraph&) = delete;
  StepGraph& operator=(const StepGraph&) = delete;

  // Opt-out gate for multi-rank NCCL CUDA Graph capture (GX_MGPU_GRAPH=0 disables it for Perlmutter A/B attribution;
  // default enabled on CUDA, unconditionally disabled on HIP). Single-rank graph capture is unaffected.
  static bool multi_rank_enabled();
  // Collectively negotiates multi-rank capture eligibility across `comm` via MPI_Allreduce(..., MPI_MIN) so ranks
  // with mismatched GX_MGPU_GRAPH never diverge before entering StepGraph. If `disagreed` is non-null, sets it true
  // when ranks had differing local settings.
  static bool negotiate_multi_rank_enabled(MPI_Comm comm, bool* disagreed = nullptr);

  enum class CaptureStatus : int {
    fatal = 0,
    recoverable_fail = 1,
    ok = 2,
  };

  using FatalHandler = void (*)(const char* msg);
  // Test-only hook replacing the default coordinated MPI_Abort/exit on a non-replayable capture error.
  static void set_fatal_handler_for_test(FatalHandler handler);

  // Configures collective multi-rank capture semantics (ThreadLocal mode, capture-stream replay, MPI_Allreduce fallback
  // coordination). Safe to call idempotently before run().
  void configure_multi_rank(bool multi_rank, MPI_Comm comm)
  {
    multi_rank_ = multi_rank;
    comm_ = comm;
  }

  // One step. issue(stream) issues the step's device work: with stream 0 (the legacy default stream) it runs it; with
  // the capture stream it records it, and must then put all its work on that stream (forking any other stream from it
  // and joining it back) and must not synchronise with or read from the device on the host. Uncaptured when key
  // differs from the previous step's or after a capture-failure fallback; else the graph recorded for key, recorded now
  // if it does not exist. If capture, issue-time recording, or instantiation fails recoverably on any rank, capture is
  // cancelled and disabled collectively and every rank runs one eager retry on stream 0. If a non-replayable/fatal
  // error occurs, all ranks reach consensus and abort collectively.
  template <typename Issue>
  void run(const Key& key, Issue&& issue)
  {
    if (capture_disabled_) {
      issue(static_cast<cudaStream_t>(0));
      return;
    }
    const bool repeated = steps_ > 0 && same(key, previous_);
    previous_ = key;
    steps_++;
    if (!repeated) {
      issue(static_cast<cudaStream_t>(0));
      return;
    }
    if (captures_ == 0 || !same(key, recorded_)) {
      const CaptureStatus begin_st = begin_capture();
      if (begin_st != CaptureStatus::ok) {
        if (begin_st == CaptureStatus::recoverable_fail) {
          issue(static_cast<cudaStream_t>(0));
        }
        return;
      }
      CaptureStatus issue_status = CaptureStatus::ok;
      cudaError_t issue_err = cudaSuccess;
      bool has_issue_detail = false;
      GxCaptureError issue_detail{};
      {
        gx_capture_detail::Scope capture_scope;
        try {
          issue(capture_stream_);
        } catch (const GxCaptureError& e) {
          const bool replayable = e.replayable && !gx_capture_detail::is_non_replayable();
          issue_status = replayable ? CaptureStatus::recoverable_fail : CaptureStatus::fatal;
          issue_err = e.cuda_err;
          issue_detail = e;
          issue_detail.replayable = replayable;
          if (gx_capture_detail::unwind_nccl_error() != ncclSuccess) {
            issue_detail.domain = "NCCL(unwind)";
            issue_detail.raw_code = static_cast<unsigned int>(gx_capture_detail::unwind_nccl_error());
          }
          has_issue_detail = true;
        }
      }
      const CaptureStatus end_st =
          end_capture(key, issue_status, issue_err, has_issue_detail ? &issue_detail : nullptr);
      if (end_st != CaptureStatus::ok) {
        if (end_st == CaptureStatus::recoverable_fail) {
          issue(static_cast<cudaStream_t>(0));
        }
        return;
      }
    }
    launch();
  }

  // the number of captures so far: one for each run of steps with one key (two or more steps) whose key is not the
  // current graph's
  int captures() const { return captures_; }
  bool capture_disabled() const { return capture_disabled_; }

 private:
  static bool same(const Key& a, const Key& b)
  {
    return std::memcmp(&a.dt, &b.dt, sizeof(double)) == 0 && a.state == b.state && a.fields == b.fields;
  }
  CaptureStatus begin_capture();
  CaptureStatus end_capture(const Key& key, CaptureStatus issue_status, cudaError_t issue_err,
                            const GxCaptureError* issue_detail);
  void launch();
  void disable_capture(const char* stage, cudaError_t err, const GxCaptureError* detail = nullptr);
  void abort_fatal(const char* stage, cudaError_t err, const GxCaptureError* detail = nullptr);

  // blocking (cudaStreamDefault): a legacy-stream use during a capture invalidates it, so a call missing its stream
  // fails the capture instead of running outside the graph; also orders multi-rank graph replay against stream-0 work
  cudaStream_t capture_stream_ = nullptr;
  cudaGraphExec_t exec_ = nullptr;
  Key recorded_ = {};  // the key of exec_
  Key previous_ = {};  // the key of the previous step
  long steps_ = 0;
  int captures_ = 0;
  bool multi_rank_ = false;
  bool capture_disabled_ = false;
  MPI_Comm comm_ = MPI_COMM_NULL;
};
