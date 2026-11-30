// CPU unit test of the time-trace diagnostics' schedule (include/diagnostic_schedule.h, FS-30): which loop calls write
// TurbulentHeating and the growth rate, and which save the previous state (fields_old, G_old) they difference against.
// run_gx's time loop is replayed as it runs (diagnostics loop(counter, time, dt = the stepper's get_dt()) before every
// step, the step, checkpoint_after_step's last_step, counter++, and one more loop call after the last step), with the
// stepper's dt behaviour: with fixed_dt every step takes the input dt; otherwise each step takes its own dt <= dt_max
// and get_dt() before a step returns the previous step's dt. A write at counter w must read the state saved at counter
// w - 1, the one-step difference the diagnostics divide by that step's dt.
// Cases: the first write (counter 1) for several nwrite (FS-30's report said it reads a zero G_old; it reads counter 0's
// state); runs ending at nstep and at t_max with fixed dt; adaptive dt shrinking and growing; the base's failure: an
// adaptive step that grows past the previous dt and crosses t_max; fixed dt above dt_max; runs whose last step lands on
// t_max exactly (binary fractions, so the sums are exact): they end there and the call after that step writes the final
// record from the state one step before, as a run that crosses t_max does; a randomized sweep.
// Exit status 0 when every check passes; each failure prints one line.
#include "diagnostic_schedule.h"
#include "restart_schedule.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

int checks = 0;
int failures = 0;

void check(bool ok, const std::string& what)
{
  ++checks;
  if (!ok) {
    ++failures;
    std::cout << "FAIL: " << what << "\n";
  }
}

struct Run {
  bool fixed_dt;
  double dt_in;                  // [Time] dt: the fixed step, and get_dt() before the first adaptive step
  double dt_max;                 // [Time] dt_max: no adaptive step is longer
  double t_max;
  int nstep;
  int nwrite;
  std::vector<double> step_dt;   // adaptive: the dt of step k (k = 0, 1, ...); unused with fixed_dt
};

struct Write {
  int counter;
  int saved_counter;  // the counter whose state the previous-state snapshot holds; -1 before any save
};

struct Replay {
  std::vector<Write> writes;
  int steps = 0;
  bool ended_at_t_max = false;
};

Replay replay(const Run& run)
{
  Replay out;
  int saved = -1;
  double time = 0.;
  double get_dt = run.dt_in;
  auto loop = [&](int counter) {
    if (trace_write_due(counter, run.nwrite, time, run.t_max)) out.writes.push_back({counter, saved});
    if (previous_state_save_due(counter, run.nwrite, time, next_step_dt_bound(run.fixed_dt, get_dt, run.dt_max),
                                run.t_max)) {
      saved = counter;
    }
  };
  int counter = 0;
  while (counter < run.nstep && time < run.t_max) {
    loop(counter);
    const double dt = run.fixed_dt ? run.dt_in : run.step_dt.at(static_cast<size_t>(counter));
    time += dt;
    get_dt = dt;
    const StepCheckpoint step = checkpoint_after_step(false, counter, run.nstep, 1, time >= run.t_max);
    counter++;
    if (step.last_step) loop(counter);
  }
  out.steps = counter;
  out.ended_at_t_max = time >= run.t_max;
  return out;
}

// Every write reads the state of the counter before it; returns the number of writes that do not.
int stale_writes(const Replay& r, const std::string& label, bool report)
{
  int stale = 0;
  for (const Write& w : r.writes) {
    if (w.saved_counter != w.counter - 1) {
      ++stale;
      if (report) {
        std::cout << "  " << label << ": write at counter " << w.counter << " reads the state of counter "
                  << w.saved_counter << "\n";
      }
    }
  }
  return stale;
}

// Fixed dt: the first write reads counter 0 (FS-30's reported zero G_old does not occur), every write reads w - 1.
void first_write_and_fixed_dt()
{
  for (int nwrite : {1, 2, 3, 10, 100}) {
    const Run run{true, 0.05, 0.05, 1.e20, 250, nwrite, {}};
    const Replay r = replay(run);
    const std::string label = "fixed dt, nstep end, nwrite " + std::to_string(nwrite);
    check(!r.writes.empty() && r.writes.front().counter == 1 && r.writes.front().saved_counter == 0,
          label + ": the first write is at counter 1 and reads counter 0's state");
    check(stale_writes(r, label, true) == 0, label + ": every write reads the state one step before it");
    check(!r.ended_at_t_max && r.steps == 250, label + ": the run ends at nstep");
  }
  // t_max between two steps and on a step boundary that is not a write step
  for (double t_max : {7.03, 7.0, 2.5}) {
    for (int nwrite : {1, 4, 100}) {
      const Run run{true, 0.05, 0.05, t_max, 1000000, nwrite, {}};
      const Replay r = replay(run);
      const std::string label = "fixed dt, t_max " + std::to_string(t_max) + ", nwrite " + std::to_string(nwrite);
      check(r.ended_at_t_max, label + ": the run ends at t_max");
      check(stale_writes(r, label, true) == 0, label + ": every write reads the state one step before it");
    }
  }
  // fixed dt above dt_max (dt_max does not limit a fixed step): the bound is the fixed dt
  const Run above{true, 0.1, 0.03, 4.95, 1000000, 100, {}};
  const Replay r = replay(above);
  check(r.ended_at_t_max && !r.writes.empty() && r.writes.back().counter == r.steps,
        "fixed dt 0.1 > dt_max 0.03, t_max 4.95: the last call writes");
  check(stale_writes(r, "fixed dt above dt_max", true) == 0,
        "fixed dt 0.1 > dt_max 0.03: every write reads the state one step before it");
}

// Adaptive dt: the base saved before the last step only if time + (the previous step's dt) > t_max, so a last step
// longer than the one before it, crossing t_max, made the final write read the save of the last nwrite boundary.
void adaptive_dt()
{
  // shrinking dt (the base's test is then conservative): t_max crossed on a non-write step
  {
    std::vector<double> dts;
    for (int k = 0; k < 400; ++k) dts.push_back(0.04 * (1. - 0.001 * k));
    const Run run{false, 0.05, 0.05, 9.1, 1000000, 100, dts};
    const Replay r = replay(run);
    check(r.ended_at_t_max, "adaptive shrinking dt: the run ends at t_max");
    check(stale_writes(r, "adaptive shrinking dt", true) == 0,
          "adaptive shrinking dt: every write reads the state one step before it");
  }
  // the base's failure: steps of 0.02, the last one 0.03; after 250 steps time is 5.0 (to rounding), t_max = 5.025:
  // the base tested 5.0 + 0.02 > 5.025 (false) and did not save; the step ends at 5.03 > t_max and the final write
  // read counter 200's state
  {
    std::vector<double> dts(250, 0.02);
    dts.push_back(0.03);
    const Run run{false, 0.05, 0.05, 5.025, 1000000, 100, dts};
    const Replay r = replay(run);
    check(r.ended_at_t_max && r.steps == 251, "adaptive growing last step: the run ends at t_max after 251 steps");
    check(!r.writes.empty() && r.writes.back().counter == 251, "adaptive growing last step: the last call writes");
    check(stale_writes(r, "adaptive growing last step", true) == 0,
          "adaptive growing last step: the final write reads counter 250's state (the base read counter 200's)");
  }
  // the same with nwrite = 1 (every call saves after it writes) and with the growing step on a write boundary
  for (int nwrite : {1, 250, 251}) {
    std::vector<double> dts(250, 0.02);
    dts.push_back(0.03);
    const Run run{false, 0.05, 0.05, 5.025, 1000000, nwrite, dts};
    const Replay r = replay(run);
    const std::string label = "adaptive growing last step, nwrite " + std::to_string(nwrite);
    check(stale_writes(r, label, true) == 0, label + ": every write reads the state one step before it");
  }
}

// A last step that lands on t_max exactly ends the run there (checkpoint_after_step: time >= t_max); the call after it
// must write the final record, reading the state one step before, as when the step crosses t_max. Every dt and t_max
// below is a binary fraction, so each sum of steps is exact and time == t_max holds after the last step.
void exact_t_max_landing()
{
  struct Landing { double dt; double t_max; int steps; };
  for (const Landing& c : {Landing{0.5, 1.0, 2}, Landing{0.25, 3.0, 12}, Landing{0.125, 2.0, 16}}) {
    for (int nwrite : {1, 5, 12, 100}) {
      const Run run{true, c.dt, c.dt, c.t_max, 1000000, nwrite, {}};
      const Replay r = replay(run);
      const std::string label = "exact t_max landing, fixed dt " + std::to_string(c.dt) + ", t_max " +
                                std::to_string(c.t_max) + ", nwrite " + std::to_string(nwrite);
      check(r.ended_at_t_max && r.steps == c.steps, label + ": the run ends at t_max after " +
                                                    std::to_string(c.steps) + " steps");
      check(!r.writes.empty() && r.writes.back().counter == r.steps, label + ": the last call writes");
      check(stale_writes(r, label, true) == 0, label + ": every write reads the state one step before it");
    }
  }
  // adaptive: three steps of 0.25, then a growing step of 0.5 (= dt_max) that lands on t_max = 1.25
  for (int nwrite : {1, 3, 100}) {
    const Run run{false, 0.25, 0.5, 1.25, 1000000, nwrite, {0.25, 0.25, 0.25, 0.5}};
    const Replay r = replay(run);
    const std::string label = "exact t_max landing, adaptive growing last step, nwrite " + std::to_string(nwrite);
    check(r.ended_at_t_max && r.steps == 4, label + ": the run ends at t_max after 4 steps");
    check(!r.writes.empty() && r.writes.back().counter == 4, label + ": the last call writes");
    check(stale_writes(r, label, true) == 0, label + ": every write reads the state one step before it");
  }
}

// Randomized sweep: dt in (0.2, 1] dt_max, t_max anywhere in the run, nwrite in {1, 2, 7, 50}
void sweep()
{
  uint64_t s = 0x9E3779B97F4A7C15ull;
  auto next = [&]() {  // xorshift64*
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return static_cast<double>((s * 0x2545F4914F6CDD1Dull) >> 11) / 9007199254740992.;
  };
  int runs = 0, writes = 0, t_max_ends = 0;
  for (int trial = 0; trial < 4000; ++trial) {
    const double dt_max = 0.01 + 0.09 * next();
    std::vector<double> dts;
    for (int k = 0; k < 300; ++k) dts.push_back(dt_max * (0.2 + 0.8 * next()));
    const int nwrite = std::vector<int>{1, 2, 7, 50}[trial % 4];
    const double t_max = 300 * 0.2 * dt_max * next() + 0.5 * dt_max;
    const Run run{false, dt_max * next(), dt_max, t_max, 300, nwrite, dts};
    const Replay r = replay(run);
    ++runs;
    writes += static_cast<int>(r.writes.size());
    t_max_ends += r.ended_at_t_max ? 1 : 0;
    check(stale_writes(r, "sweep trial " + std::to_string(trial), true) == 0,
          "sweep trial " + std::to_string(trial) + ": every write reads the state one step before it");
  }
  std::cout << "sweep: " << runs << " runs, " << writes << " writes, " << t_max_ends << " runs ended at t_max\n";
  check(t_max_ends > runs / 2, "sweep: most runs end at t_max (the case the schedule must cover)");
}

}  // namespace

int main()
{
  first_write_and_fixed_dt();
  adaptive_dt();
  exact_t_max_landing();
  sweep();
  std::cout << checks - failures << " of " << checks << " checks passed\n";
  return failures == 0 ? 0 : 1;
}
