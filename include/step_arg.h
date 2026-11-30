#pragma once
#include <array>
#include <cstddef>

// An argument of a time step's device work that depends on dt (B6 part 2b): its value, which the kernel takes at its
// launch (a step whose dt the host computed), or the address in device memory where a kernel earlier in stream order
// stored it (a step whose dt is computed on the device, StepDt in step_dt.h), which the kernel reads. Implicit from a
// value, so a caller that has the value passes it as before.
template <class T>
struct StepArg {
  T value{};             // when at == nullptr
  const T* at = nullptr; // device memory, written earlier in stream order

  StepArg(T v) : value(v) {}
  static StepArg in_device(const T* p)
  {
    StepArg a{T{}};
    a.at = p;
    return a;
  }
  bool on_device() const { return at != nullptr; }
};

// N dt-dependent arguments (each a T) of one operation that reads them together: all their values, or all their
// addresses in device memory (StepArg's two cases for the whole set), so that a set mixing the two cannot be formed
template <class T, std::size_t N>
class StepArgSet {
 public:
  static StepArgSet values(const std::array<T, N>& v) { return StepArgSet(v, {}, false); }
  static StepArgSet in_device(const std::array<const T*, N>& at) { return StepArgSet({}, at, true); }
  bool on_device() const { return on_device_; }
  const T& value(std::size_t i) const { return value_[i]; }  // when !on_device()
  const T* at(std::size_t i) const { return at_[i]; }        // when on_device()

 private:
  StepArgSet(const std::array<T, N>& v, const std::array<const T*, N>& at, bool on_device)
      : value_(v), at_(at), on_device_(on_device) {}
  std::array<T, N> value_;
  std::array<const T*, N> at_;
  bool on_device_;
};
