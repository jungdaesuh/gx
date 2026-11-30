// CPU unit test of the restart-file probe's rules (include/restart_probe.h, FS-44), which
// Diagnostics::restart_check_writable applies: each must refuse only an input on which restart_write's create of
// "<target>.partial" or its rename(2) onto the target is certain to fail.
//   probe_template: the probe name has the length of "<target>.partial"; on a scratch directory, mkstemp of the template
//     succeeds exactly when creating "<target>.partial" does, for basenames around NAME_MAX.
//   target_state: absent only on ENOENT; checked over errno values and on real paths (a missing file, a path through a
//     regular file).
//   target_type_refused: only a directory, over every file type.
//   judge_target_path (lstat): on the scratch directory, the probe passes exactly when rename(2) of a regular file onto
//     the entry succeeds, for a directory, a FIFO, a regular file, a self-link, a loop pair, a 41-link chain ending at a
//     directory and a link to a directory (links judged as links, as rename replaces them).
//   sticky_rename_refused and judge_target: the whole truth table, and lstat results built per case: the entry's own
//     owner decides (own link to another user's file passes, another user's link to own file is refused).
//   restart_name_refused: only an empty name.
//   probe_failure_inconclusive: ENOSPC and EDQUOT continue (noted), every other mkstemp errno is refused; under ENOSPC a
//     directory target and a failing sticky check still refuse (the target is judged either way).
// Every filesystem call that sets up a case is checked.
// Exit status 0 when every check passes; each failure prints one line.
#include "restart_probe.h"

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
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

// creates path (O_CREAT | O_EXCL); returns 0 or the errno, removing the file on success
int create_errno(const std::string& path) {
  const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (fd < 0) return errno;
  close(fd);
  unlink(path.c_str());
  return 0;
}

// mkstemp on the template; returns 0 or the errno, removing the file on success
int mkstemp_errno(const std::string& tmpl) {
  std::vector<char> name(tmpl.begin(), tmpl.end());
  name.push_back('\0');
  const int fd = mkstemp(name.data());
  if (fd < 0) return errno;
  close(fd);
  unlink(name.data());
  return 0;
}

// rename(2) of a fresh regular file onto target; returns 0 or the errno
int rename_errno(const std::string& dir, const std::string& target) {
  const std::string src = dir + "/source.partial";
  const int fd = open(src.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) return errno;
  close(fd);
  const int rc = rename(src.c_str(), target.c_str());
  const int err = rc == 0 ? 0 : errno;
  unlink(src.c_str());
  return err;
}

}  // namespace

int main() {
  // probe_template: same length as the writer's name
  for (const std::string& target : std::vector<std::string>{"x", "run.restart.nc", "/scratch/a/b/c.restart.nc", std::string(247, 'a')})
    check(probe_template(target).size() == (target + ".partial").size(),
          "probe name as long as <target>.partial for a " + std::to_string(target.size()) + "-character target");

  // scratch directory for the filesystem checks
  const char* tmp = std::getenv("TMPDIR");
  std::string scratch_tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/gx_test_restart_probe.XXXXXX";
  std::vector<char> scratch_name(scratch_tmpl.begin(), scratch_tmpl.end());
  scratch_name.push_back('\0');
  if (mkdtemp(scratch_name.data()) == nullptr) {
    std::cout << "FAIL: mkdtemp(" << scratch_tmpl << "): " << std::strerror(errno) << "\n";
    return 1;
  }
  const std::string dir(scratch_name.data());

  // mkstemp of the template succeeds exactly when the writer's create does: basenames of 240 to 256 characters
  // (with ".partial", 248 to 264: across NAME_MAX = 255 on Linux filesystems)
  for (int len = 240; len <= 256; len++) {
    const std::string target = dir + "/" + std::string(len, 'r');
    const int writer = create_errno(target + ".partial");
    const int probe = mkstemp_errno(probe_template(target));
    check((writer == 0) == (probe == 0), "basename of " + std::to_string(len) + " characters: writer's create " +
                                             (writer ? std::strerror(writer) : "succeeds") + ", probe " +
                                             (probe ? std::strerror(probe) : "succeeds"));
  }

  // target_state over errno values
  check(target_state(0, 0) == TargetState::present, "lstat succeeds: present");
  check(target_state(-1, ENOENT) == TargetState::absent, "ENOENT: absent");
  for (const int err : {ENOTDIR, ENAMETOOLONG, ELOOP, EACCES, EOVERFLOW, EIO})
    check(target_state(-1, err) == TargetState::unusable, std::string(std::strerror(err)) + ": unusable");
  // ... and on real paths, through judge_target_path (lstat)
  {
    const uid_t me = geteuid();
    check(judge_target_path(dir + "/missing.restart.nc", dir, me, false).verdict == TargetVerdict::writable,
          "a missing file is writable");
    const std::string file = dir + "/plain";
    const int fd = open(file.c_str(), O_WRONLY | O_CREAT, 0600);
    check(fd >= 0, "create " + file);
    if (fd >= 0) close(fd);
    const std::string through = file + "/x.restart.nc";
    const TargetJudgement j = judge_target_path(through, file, me, false);
    check(j.verdict == TargetVerdict::unusable && j.lstat_errno == ENOTDIR && create_errno(through + ".partial") != 0,
          "a path through a regular file is unusable (ENOTDIR), and the writer's create fails there too");
    check(unlink(file.c_str()) == 0, "unlink " + file);
  }

  // target_type_refused over the file types
  check(target_type_refused(S_IFDIR | 0755), "a directory is refused");
  for (const mode_t type : {S_IFREG, S_IFIFO, S_IFSOCK, S_IFCHR, S_IFBLK, S_IFLNK})
    check(!target_type_refused(type | 0644), "file type " + std::to_string(type) + " passes");

  // judge_target_path against rename(2) on the scratch directory: a directory, a FIFO, a regular file, and symbolic
  // links that checkpoint_target cannot resolve or that point to a directory (round-2 review F1): a self-link, a loop
  // pair, a 41-link chain ending at a directory (past checkpoint_target's 40-hop walk), a link to a directory
  {
    const uid_t me = geteuid();
    const std::string d = dir + "/target_dir", f = dir + "/target_fifo", r = dir + "/target_regular";
    check(mkdir(d.c_str(), 0700) == 0, "mkdir " + d);
    check(mkfifo(f.c_str(), 0600) == 0, "mkfifo " + f);
    const int fd = open(r.c_str(), O_WRONLY | O_CREAT, 0600);
    check(fd >= 0, "create " + r);
    if (fd >= 0) close(fd);
    const std::string self = dir + "/self_link", loop_a = dir + "/loop_a", loop_b = dir + "/loop_b";
    const std::string to_dir = dir + "/link_to_dir";
    check(symlink("self_link", self.c_str()) == 0, "symlink " + self);
    check(symlink("loop_b", loop_a.c_str()) == 0 && symlink("loop_a", loop_b.c_str()) == 0, "symlink loop pair");
    check(symlink("target_dir", to_dir.c_str()) == 0, "symlink " + to_dir);
    // chain_0 -> chain_1 -> ... -> chain_40 -> target_dir: 41 links
    for (int k = 0; k < 41; k++) {
      const std::string link = dir + "/chain_" + std::to_string(k);
      const std::string next = k == 40 ? std::string("target_dir") : "chain_" + std::to_string(k + 1);
      check(symlink(next.c_str(), link.c_str()) == 0, "symlink " + link);
    }
    struct Case { std::string path; bool writable; };
    const Case cases[] = {{d, false}, {f, true}, {r, true}, {self, true}, {loop_a, true}, {dir + "/chain_0", true},
                          {to_dir, true}};
    for (const Case& c : cases) {
      const TargetJudgement j = judge_target_path(c.path, dir, me, false);
      const bool writable = j.verdict == TargetVerdict::writable;
      const int err = rename_errno(dir, c.path);
      check(writable == c.writable && writable == (err == 0),
            c.path + ": probe " + (writable ? "passes" : "refuses") + ", rename(2) " +
                (err ? std::strerror(err) : "succeeds"));
    }
    for (const std::string& t : {f, r, self, loop_a, loop_b, to_dir}) unlink(t.c_str());
    for (int k = 0; k < 41; k++) unlink((dir + "/chain_" + std::to_string(k)).c_str());
    check(rmdir(d.c_str()) == 0, "rmdir " + d);
  }

  // sticky_rename_refused: the whole truth table; refused only in a sticky directory, by a caller that owns neither the
  // entry nor the directory and lacks CAP_FOWNER
  const uid_t me = 1000, other = 2000, owner = 3000;
  int table = 0;
  for (int sticky = 0; sticky < 2; sticky++)
    for (int owns_target = 0; owns_target < 2; owns_target++)
      for (int owns_dir = 0; owns_dir < 2; owns_dir++)
        for (int cap = 0; cap < 2; cap++) {
          const bool want = sticky && !owns_target && !owns_dir && !cap;
          const bool got = sticky_rename_refused(sticky, me, owns_target ? me : other, owns_dir ? me : owner, cap);
          check(got == want, "sticky " + std::to_string(sticky) + ", owns entry " + std::to_string(owns_target) +
                                 ", owns directory " + std::to_string(owns_dir) + ", CAP_FOWNER " +
                                 std::to_string(cap) + ": " + (got ? "refused" : "passes"));
          table++;
        }
  check(table == 16, "16 rows of the sticky truth table");
  check(!sticky_rename_refused(true, 0, other, owner, true), "root (CAP_FOWNER) passes in a sticky directory");
  // judge_target with lstat results built per case: the entry's own owner decides, not its referent's
  check(judge_target(0, 0, S_IFLNK | 0777, me, true, owner, me, false) == TargetVerdict::writable,
        "own link (to another user's file) in a sticky directory passes");
  check(judge_target(0, 0, S_IFLNK | 0777, other, true, owner, me, false) == TargetVerdict::sticky_refused,
        "another user's link (to own file) in a sticky directory is refused");
  check(judge_target(0, 0, S_IFLNK | 0777, other, true, owner, me, true) == TargetVerdict::writable,
        "another user's link with CAP_FOWNER passes");
  check(judge_target(0, 0, S_IFDIR | 0755, me, false, owner, me, false) == TargetVerdict::directory,
        "a real directory is refused");
  check(judge_target(-1, ENOENT, 0, 0, false, 0, me, false) == TargetVerdict::writable, "an absent target passes");
  check(judge_target(-1, EACCES, 0, 0, false, 0, me, false) == TargetVerdict::unusable, "lstat EACCES fails closed");

  // empty restart_to_file (round-2 review F4)
  check(restart_name_refused("") && !restart_name_refused("run.restart.nc"), "only an empty name is refused");

  // a probe that runs out of space or quota is inconclusive: the run continues with a note (round-3 review F1, F2);
  // every other mkstemp errno is refused
  for (const int err : {ENOSPC, EDQUOT})
    check(probe_failure_inconclusive(err), std::string(std::strerror(err)) + ": continues, noted");
  for (const int err : {EACCES, EROFS, ENAMETOOLONG, ENOENT, ENOTDIR, ELOOP, EEXIST, EMFILE, EIO, EPERM})
    check(!probe_failure_inconclusive(err), std::string(std::strerror(err)) + ": refused");
  // under ENOSPC the target is still judged, as restart_check_writable does after the note: a directory or a failing
  // sticky check refuses, a writable target passes
  {
    const uid_t other = 2000, owner = 3000, self = 1000;
    struct Case { const char* name; TargetVerdict verdict; bool refused; };
    const Case cases[] = {
      {"directory", judge_target(0, 0, S_IFDIR | 0755, self, false, owner, self, false), true},
      {"another user's file in a sticky directory", judge_target(0, 0, S_IFREG | 0644, other, true, owner, self, false),
       true},
      {"own file", judge_target(0, 0, S_IFREG | 0644, self, true, owner, self, false), false},
      {"absent", judge_target(-1, ENOENT, 0, 0, false, 0, self, false), false},
    };
    for (const Case& c : cases) {
      const bool create_refused = !probe_failure_inconclusive(ENOSPC);
      const bool refused = create_refused || c.verdict != TargetVerdict::writable;
      check(refused == c.refused, std::string("ENOSPC, ") + c.name + ": " + (refused ? "refused" : "continues"));
    }
  }

  rmdir(dir.c_str());
  std::cout << checks - failures << " of " << checks << " checks passed\n";
  return failures == 0 ? 0 : 1;
}
