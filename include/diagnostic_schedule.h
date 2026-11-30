#pragma once
// When Diagnostics_GK::loop writes the time-trace diagnostics and when it saves the previous state (fields_old and
// G_old) that the next write differences against (FS-30). run_gx calls loop(counter, time) before every step and once
// after the last one. A write at counter w reads the snapshot saved at counter w - 1 (TurbulentHeating's and the growth
// rate's one-step difference over the dt of the step w - 1 -> w), so the snapshot must be saved at every counter after
// which the next call can write. Saving at more counters is harmless: a write reads only the latest snapshot.
// The CPU test unit_tests/src/test_diagnostic_schedule.cpp replays run_gx's loop with these functions.

// True on the steps that write a diagnostic due every `every` steps: counter = 1, 1 + every, ... (every >= 2), and
// every step after the first for every = 1, which counter % every == 1 alone would never select.
constexpr bool write_due(int counter, int every)
{
  return counter > 0 && counter % every == 1 % every;
}

// The run has reached t_max: run_gx's loop ends after the step that brings time to t_max or past it
// (checkpoint_after_step's last_step, time >= t_max), and the call after that step writes the final record. Every
// earlier call has time < t_max (the loop's condition), so only that last call can see it true. A step that lands on
// t_max exactly (a fixed dt dividing t_max in binary, e.g. dt = 0.25, t_max = 1) ends the run as one that crosses it.
constexpr bool run_reached_t_max(double time, double t_max)
{
  return time >= t_max;
}

// The time traces are written at the due counters and once more when the run has reached t_max (the call after the
// step that ended it there).
constexpr bool trace_write_due(int counter, int nwrite, double time, double t_max)
{
  return write_due(counter, nwrite) || run_reached_t_max(time, t_max);
}

// The largest dt the next step can take. With fixed_dt the step takes dt, the stepper's dt passed to loop. Otherwise
// every stepper clamps its CFL dt to dt_max (cfl_dt for RK3 and RK4, SSPx2::EulerStep, SSPx3::EulerStep,
// Ketcheson10::EulerStep), while dt is the previous step's, which the next step may exceed.
constexpr double next_step_dt_bound(bool fixed_dt, double dt, double dt_max)
{
  return fixed_dt ? dt : dt_max;
}

// Save the previous state at counter when the call at counter + 1 can write: it is due (counter % nwrite == 0), or
// the next step can end the run at t_max. time + next_dt_bound rounds no lower than the step's own time + dt (rounding
// is monotonic), so every step that reaches t_max, landing on it or crossing it, is preceded by a save.
constexpr bool previous_state_save_due(int counter, int nwrite, double time, double next_dt_bound, double t_max)
{
  return counter % nwrite == 0 || run_reached_t_max(time + next_dt_bound, t_max);
}
