#pragma once
#include "gpu_defs.h"
#include <cstring>

// One time step recorded as a CUDA graph and replayed (B6). A step whose key repeats the previous step's runs as the
// graph recorded for that key (recorded from a private capture stream if the current graph has another key, so a key
// that returns after another one is recorded again) and replayed on the legacy default stream, where the uncaptured
// step runs, so it is ordered against the rest of GX (diagnostics, restart writes, the next step) as that step is.
// A step with a new key runs uncaptured: the first step of a run then loads every kernel and library module before any
// capture, and arguments that change at every step are never recorded. No CUDA resource exists before the first record.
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
  ~StepGraph();
  StepGraph(const StepGraph&) = delete;
  StepGraph& operator=(const StepGraph&) = delete;

  // One step. issue(stream) issues the step's device work: with stream 0 (the legacy default stream) it runs it; with
  // the capture stream it records it, and must then put all its work on that stream (forking any other stream from it
  // and joining it back) and must not synchronise with or read from the device on the host. Uncaptured when key
  // differs from the previous step's; else the graph recorded for key, recorded now if it does not exist. A capture or
  // launch that fails exits through checkCuda.
  template <typename Issue>
  void run(const Key& key, Issue&& issue)
  {
    const bool repeated = steps_ > 0 && same(key, previous_);
    previous_ = key;
    steps_++;
    if (!repeated) {
      issue(static_cast<cudaStream_t>(0));
      return;
    }
    if (captures_ == 0 || !same(key, recorded_)) {
      begin_capture();
      issue(capture_stream_);
      end_capture(key);
    }
    launch();
  }

  // the number of captures so far: one for each run of steps with one key (two or more steps) whose key is not the
  // current graph's
  int captures() const { return captures_; }

 private:
  static bool same(const Key& a, const Key& b)
  {
    return std::memcmp(&a.dt, &b.dt, sizeof(double)) == 0 && a.state == b.state && a.fields == b.fields;
  }
  void begin_capture();
  void end_capture(const Key& key);
  void launch();

  // blocking (cudaStreamDefault): a legacy-stream use during a capture invalidates it, so a call missing its stream
  // fails the capture instead of running outside the graph
  cudaStream_t capture_stream_ = nullptr;
  cudaGraphExec_t exec_ = nullptr;
  Key recorded_ = {};  // the key of exec_
  Key previous_ = {};  // the key of the previous step
  long steps_ = 0;
  int captures_ = 0;
};
