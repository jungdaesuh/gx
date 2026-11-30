#include "step_graph.h"
#include "get_error.h"

StepGraph::~StepGraph()
{
  if (exec_) cudaGraphExecDestroy(exec_);
  if (capture_stream_) cudaStreamDestroy(capture_stream_);
}

void StepGraph::begin_capture()
{
  if (!capture_stream_) checkCuda( cudaStreamCreateWithFlags(&capture_stream_, cudaStreamDefault) );
  // global mode: a potentially unsafe call from this thread (a synchronising one) fails the capture
  checkCuda( cudaStreamBeginCapture(capture_stream_, cudaStreamCaptureModeGlobal) );
}

void StepGraph::end_capture(const Key& key)
{
  cudaGraph_t graph = nullptr;
  checkCuda( cudaStreamEndCapture(capture_stream_, &graph) );
  // No synchronisation before the destroy: an executable graph still in flight from an earlier launch "will not be
  // terminated, but rather freed asynchronously on completion" (cuGraphExecDestroy, which cudaGraphExecDestroy wraps:
  // cuda.h of CUDA 12.9, lines 21628-21633; of CUDA 13.1, lines 21428-21433). A host wait here would stall each re-key.
  if (exec_) checkCuda( cudaGraphExecDestroy(exec_) );
  exec_ = nullptr;
  checkCuda( cudaGraphInstantiateWithFlags(&exec_, graph, 0) );
  checkCuda( cudaGraphDestroy(graph) );
  recorded_ = key;
  captures_++;
}

void StepGraph::launch()
{
  checkCuda( cudaGraphLaunch(exec_, 0) );
}
