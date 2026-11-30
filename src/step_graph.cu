#include "step_graph.h"
#include "get_error.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

bool env_flag_enabled(const char* name)
{
  const char* val = std::getenv(name);
  if (!val || val[0] == '\0') return true;
  if (std::strcmp(val, "0") == 0 || std::strcmp(val, "false") == 0 || std::strcmp(val, "FALSE") == 0 ||
      std::strcmp(val, "off") == 0 || std::strcmp(val, "OFF") == 0) {
    return false;
  }
  return true;
}

StepGraph::FatalHandler g_fatal_handler = nullptr;

bool mpi_ready_for_comm(MPI_Comm comm)
{
  if (comm == MPI_COMM_NULL) return false;
  int mpi_init = 0;
  MPI_Initialized(&mpi_init);
  return mpi_init != 0;
}

StepGraph::CaptureStatus min_status(StepGraph::CaptureStatus a, StepGraph::CaptureStatus b)
{
  return static_cast<int>(a) < static_cast<int>(b) ? a : b;
}

StepGraph::CaptureStatus collective_min_status(StepGraph::CaptureStatus local, bool multi_rank, MPI_Comm comm)
{
  int local_vote = static_cast<int>(local);
  int all_vote = local_vote;
  if (multi_rank && mpi_ready_for_comm(comm)) {
    MPI_Allreduce(&local_vote, &all_vote, 1, MPI_INT, MPI_MIN, comm);
  }
  return static_cast<StepGraph::CaptureStatus>(all_vote);
}

bool stream_proven_not_capturing(cudaStream_t stream, cudaError_t* out_err)
{
  if (stream == nullptr) {
    if (out_err) *out_err = cudaSuccess;
    return true;
  }
  cudaStreamCaptureStatus post_status = cudaStreamCaptureStatusActive;
  const cudaError_t err_query = cudaStreamIsCapturing(stream, &post_status);
  if (err_query != cudaSuccess) {
    if (out_err) *out_err = err_query;
    return false;
  }
  if (post_status != cudaStreamCaptureStatusNone) {
    if (out_err) *out_err = cudaErrorStreamCaptureInvalidated;
    return false;
  }
  if (out_err) *out_err = cudaSuccess;
  return true;
}

}  // namespace

bool StepGraph::multi_rank_enabled()
{
#if defined(__HIPCC__)
  return false;
#else
  return env_flag_enabled("GX_MGPU_GRAPH");
#endif
}

bool StepGraph::negotiate_multi_rank_enabled(MPI_Comm comm, bool* disagreed)
{
  const bool local = multi_rank_enabled();
  if (disagreed) *disagreed = false;
  if (!mpi_ready_for_comm(comm)) return local;
  int size = 1;
  MPI_Comm_size(comm, &size);
  if (size <= 1) return local;
  int local_votes[2] = {local ? 1 : 0, local ? 0 : 1};
  int agreed_votes[2] = {0, 0};
  MPI_Allreduce(local_votes, agreed_votes, 2, MPI_INT, MPI_MIN, comm);
  if (disagreed) *disagreed = (agreed_votes[0] == 0 && agreed_votes[1] == 0);
  return agreed_votes[0] != 0;
}

void StepGraph::set_fatal_handler_for_test(FatalHandler handler)
{
  g_fatal_handler = handler;
}

StepGraph::~StepGraph()
{
  // Multi-rank graphs hold NCCL resources tied to communicators destroyed after Timestepper: wait for any in-flight
  // replay on capture_stream_ before destroying exec_ so teardown cannot race with ncclCommDestroy.
  if (multi_rank_ && exec_ && capture_stream_) {
    (void)cudaStreamSynchronize(capture_stream_);
  }
  if (exec_) cudaGraphExecDestroy(exec_);
  if (capture_stream_) cudaStreamDestroy(capture_stream_);
}

void StepGraph::disable_capture(const char* stage, cudaError_t err, const GxCaptureError* detail)
{
  if (exec_) {
    if (multi_rank_ && capture_stream_) (void)cudaStreamSynchronize(capture_stream_);
    (void)cudaGraphExecDestroy(exec_);
    exec_ = nullptr;
  }
  (void)cudaGetLastError();
  capture_disabled_ = true;
  int rank = 0;
  if (multi_rank_ && mpi_ready_for_comm(comm_)) {
    MPI_Comm_rank(comm_, &rank);
  }
  if (detail != nullptr) {
    std::fprintf(stderr,
                 "Warning (rank %d): StepGraph %s %s failure (code=%u, \"%s\" at %s:%d); "
                 "cancelling capture collectively.\n",
                 rank, stage, detail->domain, detail->raw_code, detail->func, detail->file, detail->line);
  }
  if (rank == 0) {
    std::fprintf(stderr,
                 "Warning: StepGraph %s failed (%s, code=%d); falling back to uncaptured execution on stream 0.\n",
                 stage, cudaGetErrorString(err), static_cast<int>(err));
  }
}

void StepGraph::abort_fatal(const char* stage, cudaError_t err, const GxCaptureError* detail)
{
  int rank = 0;
  const bool use_mpi = multi_rank_ && mpi_ready_for_comm(comm_);
  if (use_mpi) {
    MPI_Comm_rank(comm_, &rank);
  }
  char msg[512];
  if (detail != nullptr) {
    std::snprintf(msg, sizeof(msg),
                  "Fatal (rank %d): StepGraph %s non-replayable %s error (code=%u, \"%s\" at %s:%d); "
                  "aborting collectively.",
                  rank, stage, detail->domain, detail->raw_code, detail->func, detail->file, detail->line);
  } else {
    std::snprintf(msg, sizeof(msg),
                  "Fatal (rank %d): StepGraph %s non-replayable error (%s, code=%d); aborting collectively.",
                  rank, stage, cudaGetErrorString(err), static_cast<int>(err));
  }
  std::fprintf(stderr, "%s\n", msg);
  std::fflush(stderr);
  if (g_fatal_handler != nullptr) {
    g_fatal_handler(msg);
    return;
  }
  if (use_mpi) {
    MPI_Abort(comm_, EXIT_FAILURE);
  }
  (void)cudaDeviceReset();
  std::exit(EXIT_FAILURE);
}

StepGraph::CaptureStatus StepGraph::begin_capture()
{
#if defined(__HIPCC__)
  if (multi_rank_) {
    disable_capture("begin_capture", cudaErrorStreamCaptureInvalidated);
    return CaptureStatus::recoverable_fail;
  }
#endif
  cudaError_t err = cudaSuccess;
  if (!capture_stream_) {
    err = cudaStreamCreateWithFlags(&capture_stream_, cudaStreamDefault);
  }
  if (err == cudaSuccess && multi_rank_) {
    // Drain step 0's uncaptured NCCL collectives/P2P on stream 0 once before entering graph capture so non-graph and
    // graph NCCL operations never overlap across the capture boundary.
    err = cudaStreamSynchronize(static_cast<cudaStream_t>(0));
  }
  bool began = false;
  if (err == cudaSuccess) {
#if !defined(__HIPCC__)
    // Multi-rank NCCL 2.x capture (P2P + background proxy threads) uses ThreadLocal mode; single-rank keeps Global
    // mode so any unsafe host sync on this thread invalidates capture.
    const cudaStreamCaptureMode mode =
        multi_rank_ ? cudaStreamCaptureModeThreadLocal : cudaStreamCaptureModeGlobal;
#else
    const cudaStreamCaptureMode mode = cudaStreamCaptureModeGlobal;
#endif
    err = cudaStreamBeginCapture(capture_stream_, mode);
    began = (err == cudaSuccess);
  }
  CaptureStatus local_status = CaptureStatus::ok;
  if (!began) {
    local_status = gx_capture_detail::cuda_error_replayable_during_capture(err)
                       ? CaptureStatus::recoverable_fail
                       : CaptureStatus::fatal;
  }
  const CaptureStatus agreed = collective_min_status(local_status, multi_rank_, comm_);
  if (agreed != CaptureStatus::ok) {
    cudaError_t rb_err = cudaSuccess;
    bool rollback_ok = true;
    if (began) {
      cudaGraph_t discard = nullptr;
      const cudaError_t err_end = cudaStreamEndCapture(capture_stream_, &discard);
      const cudaError_t err_destroy = discard ? cudaGraphDestroy(discard) : cudaSuccess;
      if (err_end != cudaSuccess) {
        rollback_ok = false;
        rb_err = err_end;
      }
      if (err_destroy != cudaSuccess) {
        rollback_ok = false;
        if (rb_err == cudaSuccess) rb_err = err_destroy;
      }
    }
    cudaError_t query_err = cudaSuccess;
    if (!stream_proven_not_capturing(capture_stream_, &query_err)) {
      rollback_ok = false;
      if (rb_err == cudaSuccess) rb_err = query_err;
    }
    // If re-keying with an existing exec_, drain and destroy it before deciding whether eager retry is safe.
    if (exec_ != nullptr) {
      const cudaError_t err_old_sync =
          (multi_rank_ && capture_stream_) ? cudaStreamSynchronize(capture_stream_) : cudaSuccess;
      const cudaError_t err_old_destroy = cudaGraphExecDestroy(exec_);
      exec_ = nullptr;
      if (err_old_sync != cudaSuccess) {
        rollback_ok = false;
        if (rb_err == cudaSuccess) rb_err = err_old_sync;
      }
      if (err_old_destroy != cudaSuccess) {
        rollback_ok = false;
        if (rb_err == cudaSuccess) rb_err = err_old_destroy;
      }
    }

    if (agreed == CaptureStatus::fatal) {
      capture_disabled_ = true;
      abort_fatal("begin_capture", err != cudaSuccess ? err : rb_err);
      return CaptureStatus::fatal;
    }

    // Collectively verify every rank proved clean capture termination (cudaSuccess + CaptureStatusNone) and clean
    // discard before permitting eager retry; any rollback failure escalates to coordinated fatal abort.
    const CaptureStatus rb_local = rollback_ok ? CaptureStatus::recoverable_fail : CaptureStatus::fatal;
    const CaptureStatus rb_agreed = collective_min_status(rb_local, multi_rank_, comm_);
    if (rb_agreed == CaptureStatus::fatal) {
      capture_disabled_ = true;
      abort_fatal("begin_capture_rollback", rb_err != cudaSuccess ? rb_err : err);
      return CaptureStatus::fatal;
    }
    disable_capture("begin_capture", err != cudaSuccess ? err : cudaErrorStreamCaptureInvalidated);
    return CaptureStatus::recoverable_fail;
  }
  return CaptureStatus::ok;
}

StepGraph::CaptureStatus StepGraph::end_capture(const Key& key, CaptureStatus issue_status, cudaError_t issue_err,
                                                const GxCaptureError* issue_detail)
{
  cudaGraph_t graph = nullptr;
  const cudaError_t err_end = cudaStreamEndCapture(capture_stream_, &graph);

  // Confirm capture actually ended cleanly: BOTH query failure and any non-None status (Active OR Invalidated)
  // mean stream state is unknown and must escalate to fatal.
  cudaError_t err_query = cudaSuccess;
  const bool stream_clean = stream_proven_not_capturing(capture_stream_, &err_query);

  cudaGraphExec_t new_exec = nullptr;
  cudaError_t err_inst = cudaSuccess;
  if (issue_status == CaptureStatus::ok && err_end == cudaSuccess && graph != nullptr && stream_clean) {
    err_inst = cudaGraphInstantiateWithFlags(&new_exec, graph, 0);
  }

  // Never call checkCuda() before the collective vote: fold destroy errors into cleanup_status so peer ranks reach
  // MPI_Allreduce consensus instead of hanging.
  cudaError_t err_destroy = cudaSuccess;
  if (graph != nullptr) {
    err_destroy = cudaGraphDestroy(graph);
  }

  // Evaluate cleanup_status INDEPENDENTLY of issue_status, then combine by severity (min) so a recoverable issue
  // can never mask a fatal end/query/destroy/rekey cleanup error.
  CaptureStatus cleanup_status = CaptureStatus::ok;
  cudaError_t cleanup_err = cudaSuccess;
  auto record_cleanup = [&](CaptureStatus st, cudaError_t e) {
    if (static_cast<int>(st) < static_cast<int>(cleanup_status)) {
      cleanup_status = st;
      if (e != cudaSuccess) cleanup_err = e;
    } else if (cleanup_err == cudaSuccess && e != cudaSuccess && st != CaptureStatus::ok) {
      cleanup_err = e;
    }
  };

  if (!stream_clean) {
    record_cleanup(CaptureStatus::fatal, err_query);
  }
  if (err_end != cudaSuccess) {
    record_cleanup(gx_capture_detail::cuda_error_replayable_during_capture(err_end)
                       ? CaptureStatus::recoverable_fail
                       : CaptureStatus::fatal,
                   err_end);
  }
  if (err_destroy != cudaSuccess) {
    const bool replayable_destroy = (issue_status == CaptureStatus::ok)
                                    && gx_capture_detail::cuda_error_replayable_during_capture(err_destroy);
    record_cleanup(replayable_destroy ? CaptureStatus::recoverable_fail : CaptureStatus::fatal, err_destroy);
  }
  if (issue_status == CaptureStatus::ok && err_end == cudaSuccess && stream_clean) {
    if (graph == nullptr) {
      record_cleanup(CaptureStatus::recoverable_fail, cudaErrorStreamCaptureInvalidated);
    } else if (err_inst != cudaSuccess) {
      record_cleanup(gx_capture_detail::cuda_error_replayable_during_capture(err_inst)
                         ? CaptureStatus::recoverable_fail
                         : CaptureStatus::fatal,
                     err_inst);
    } else if (new_exec == nullptr) {
      record_cleanup(CaptureStatus::recoverable_fail, cudaErrorStreamCaptureInvalidated);
    }
  }

  // Re-key: drain (multi-rank) and destroy any pre-existing executable BEFORE the collective vote so a drain or
  // destroy failure participates in consensus instead of calling process-local checkCuda() after peers proceed.
  // Single-rank keeps asynchronous destroy (no pre-destroy sync, matching cuGraphExecDestroy / B6 contract).
  if (exec_ != nullptr) {
    const cudaError_t err_old_sync =
        (multi_rank_ && capture_stream_ != nullptr) ? cudaStreamSynchronize(capture_stream_) : cudaSuccess;
    const cudaError_t err_old_destroy = cudaGraphExecDestroy(exec_);
    exec_ = nullptr;
    if (err_old_sync != cudaSuccess) {
      record_cleanup(CaptureStatus::fatal, err_old_sync);
    }
    if (err_old_destroy != cudaSuccess) {
      record_cleanup(CaptureStatus::fatal, err_old_destroy);
    }
  }

  const CaptureStatus local_status = min_status(issue_status, cleanup_status);
  const CaptureStatus agreed = collective_min_status(local_status, multi_rank_, comm_);

  if (agreed == CaptureStatus::fatal) {
    if (new_exec) (void)cudaGraphExecDestroy(new_exec);
    capture_disabled_ = true;
    const bool cleanup_fatal = (cleanup_status == CaptureStatus::fatal && issue_status != CaptureStatus::fatal);
    const cudaError_t err = cleanup_fatal
                                ? (cleanup_err != cudaSuccess ? cleanup_err : cudaErrorStreamCaptureInvalidated)
                                : (issue_status != CaptureStatus::ok
                                       ? issue_err
                                       : (cleanup_err != cudaSuccess ? cleanup_err : cudaErrorStreamCaptureInvalidated));
    const char* stage = cleanup_fatal ? "end_capture"
                                      : (issue_status != CaptureStatus::ok ? "issue" : "end_capture");
    abort_fatal(stage, err, cleanup_fatal ? nullptr : issue_detail);
    return CaptureStatus::fatal;
  }

  if (agreed != CaptureStatus::ok) {
    cudaError_t err_ne = cudaSuccess;
    if (new_exec) {
      err_ne = cudaGraphExecDestroy(new_exec);
      new_exec = nullptr;
    }
    const CaptureStatus ne_local = (err_ne == cudaSuccess) ? CaptureStatus::recoverable_fail : CaptureStatus::fatal;
    const CaptureStatus ne_agreed = collective_min_status(ne_local, multi_rank_, comm_);
    if (ne_agreed == CaptureStatus::fatal) {
      capture_disabled_ = true;
      abort_fatal("end_capture_cleanup", err_ne != cudaSuccess ? err_ne : cudaErrorStreamCaptureInvalidated);
      return CaptureStatus::fatal;
    }
    const cudaError_t err = issue_status != CaptureStatus::ok
                                ? issue_err
                                : (cleanup_err != cudaSuccess ? cleanup_err : cudaErrorStreamCaptureInvalidated);
    const char* stage = (issue_status != CaptureStatus::ok) ? "issue" : "end_capture";
    disable_capture(stage, err, issue_detail);
    return CaptureStatus::recoverable_fail;
  }

  exec_ = new_exec;
  recorded_ = key;
  captures_++;
  return CaptureStatus::ok;
}

void StepGraph::launch()
{
  checkCuda(cudaGraphLaunch(exec_, multi_rank_ ? capture_stream_ : static_cast<cudaStream_t>(0)));
}
