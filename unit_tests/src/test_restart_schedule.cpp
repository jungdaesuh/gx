// CPU unit test of run_gx's checkpoint schedule (include/restart_schedule.h, FS-44): checkpoint_after_step and
// final_checkpoint_due, the two functions run_gx's time loop calls. The loop is replayed as run_gx runs it (counter
// from 0, checkpoint_after_step after each step, the loop ending on its last_step, then the final write), and the steps
// after which a restart file is written are compared with the documented schedule (docs/Inputs.rst: every nsave
// steps): nsave, 2 nsave, ... below the last step, then the last step once. Cases: nsave dividing nstep, not dividing
// it, nsave = 1, nsave = nstep, nsave > nstep (the gate decks: nsave 10000), a t_max stop and save_for_restart = false;
// and final_checkpoint_due after a diverged run or a refused step.
// Exit status 0 when every check passes; each failure prints one line.
#include "restart_schedule.h"

#include <iostream>
#include <string>
#include <vector>

namespace {

int checks = 0;
int failures = 0;

void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    std::cout << "FAIL: " << what << "\n";
  }
}

std::string str(const std::vector<int>& v) {
  std::string s = "{";
  for (size_t i = 0; i < v.size(); i++) s += (i ? ", " : "") + std::to_string(v[i]);
  return s + "}";
}

// completed-step counts after which run_gx writes the restart file; t_stop: the step whose time reaches t_max
std::vector<int> replay(bool save, int nstep, int nsave, int t_stop) {
  std::vector<int> writes;
  int counter = 0;
  while (counter < nstep) {
    const StepCheckpoint step = checkpoint_after_step(save, counter, nstep, nsave, counter + 1 == t_stop);
    if (step.write) writes.push_back(step.completed);
    counter++;
    if (step.last_step) break;
  }
  if (final_checkpoint_due(save, false, false)) writes.push_back(counter);
  return writes;
}

std::vector<int> documented(bool save, int nstep, int nsave, int t_stop) {
  std::vector<int> writes;
  if (!save) return writes;
  const int last = t_stop > 0 && t_stop < nstep ? t_stop : nstep;
  for (int k = nsave; k < last; k += nsave) writes.push_back(k);
  writes.push_back(last);
  return writes;
}

}  // namespace

int main() {
  struct Case { bool save; int nstep, nsave, t_stop; };
  const Case cases[] = {
    {true, 300, 100, 0},    // nsave divides nstep
    {true, 300, 70, 0},     // it does not
    {true, 5, 1, 0},        // every step
    {true, 300, 300, 0},    // nsave = nstep
    {true, 5000, 10000, 0}, // nsave > nstep: the gate decks
    {true, 1, 1, 0},        // one step
    {true, 300, 100, 150},  // t_max reached after step 150
    {true, 300, 100, 200},  // t_max reached on a multiple of nsave
    {false, 300, 100, 0},   // save_for_restart = false
  };
  for (const Case& c : cases) {
    const std::vector<int> got = replay(c.save, c.nstep, c.nsave, c.t_stop);
    const std::vector<int> want = documented(c.save, c.nstep, c.nsave, c.t_stop);
    check(got == want, "nstep " + std::to_string(c.nstep) + ", nsave " + std::to_string(c.nsave) + ", t_max stop " +
                           std::to_string(c.t_stop) + ": writes after " + str(got) + ", want " + str(want));
  }
  check(!final_checkpoint_due(true, true, false) && !final_checkpoint_due(true, false, true) &&
        final_checkpoint_due(true, false, false) && !final_checkpoint_due(false, false, false),
        "final write only for a finite, unrefused run with save_for_restart");
  std::cout << checks - failures << " of " << checks << " checks passed\n";
  return failures == 0 ? 0 : 1;
}
