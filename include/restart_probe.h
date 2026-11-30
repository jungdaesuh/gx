#pragma once
// Rules of the setup probe of the restart file's write path (FS-44, Diagnostics::restart_check_writable).
// restart_write creates "<target>.partial" in the target's directory and renames it onto the target with rename(2).
// The probe refuses only an input on which that create or that rename is certain to fail, so no input that
// restart_write would have written is refused; where it cannot tell (no space or quota for its own file), it notes that
// and goes on. Not covered, because only the write itself shows them: free space and quota for the data, the HDF5
// create, and an existing "<target>.partial" that cannot be replaced.
// Plain C++ with POSIX calls, tested without a GPU in unit_tests/src/test_restart_probe.cpp.
#include <cerrno>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

// An empty restart_to_file names no file: the writer's rename onto "" fails (ENOENT).
inline bool restart_name_refused(const std::string& name) { return name.empty(); }

// mkstemp template in the target's directory, as long as the writer's "<target>.partial" (".p" + 6 X = ".partial"), so
// that NAME_MAX and PATH_MAX are met exactly as the writer meets them.
inline std::string probe_template(const std::string& target) { return target + ".pXXXXXX"; }

// A failed mkstemp of the probe for lack of space or quota (ENOSPC, EDQUOT) says nothing certain about the writer:
// space can free up before the checkpoint, and the writer may reuse an existing "<target>.partial" (through a link, or
// by truncation) without a new inode. The probe then skips the create test, notes it, and still judges the target.
constexpr bool probe_failure_inconclusive(int mkstemp_errno)
{
  return mkstemp_errno == ENOSPC || mkstemp_errno == EDQUOT;
}

// What lstat(target) says about the directory entry rename(2) replaces: absent only on ENOENT. Any other errno fails
// closed (refused); after a successful mkstemp in the same directory, or one that failed with ENOSPC or EDQUOT (the
// directory was searched and the create permitted), it cannot occur, because the directory is searchable and the
// target's name is shorter than the probe's.
enum class TargetState { absent, present, unusable };
constexpr TargetState target_state(int lstat_rc, int lstat_errno)
{
  return lstat_rc == 0 ? TargetState::present : lstat_errno == ENOENT ? TargetState::absent : TargetState::unusable;
}

// rename(2) of a regular file onto a directory fails (EISDIR); any other entry (regular file, FIFO, socket, device,
// symbolic link, whatever it points to) is replaced. target_mode is lstat's, so a link is judged as a link.
constexpr bool target_type_refused(mode_t target_mode) { return S_ISDIR(target_mode); }

// rename(2) onto an existing entry in a sticky directory fails (EPERM) unless the caller owns that entry (lstat's
// st_uid: a link's own owner) or the directory, or has CAP_FOWNER (man 2 rename; the kernel's check_sticky).
constexpr bool sticky_rename_refused(bool dir_sticky, uid_t euid, uid_t entry_uid, uid_t dir_uid, bool cap_fowner)
{
  return dir_sticky && euid != entry_uid && euid != dir_uid && !cap_fowner;
}

// The verdict on the target, from lstat of the target and stat of its directory.
enum class TargetVerdict { writable, unusable, directory, sticky_refused };
struct TargetJudgement {
  TargetVerdict verdict;
  int lstat_errno;  // for unusable
};

constexpr TargetVerdict judge_target(int lstat_rc, int lstat_errno, mode_t entry_mode, uid_t entry_uid,
                                     bool dir_sticky, uid_t dir_uid, uid_t euid, bool cap_fowner)
{
  switch (target_state(lstat_rc, lstat_errno)) {
  case TargetState::absent: return TargetVerdict::writable;
  case TargetState::unusable: return TargetVerdict::unusable;
  case TargetState::present: break;
  }
  if (target_type_refused(entry_mode)) return TargetVerdict::directory;
  if (sticky_rename_refused(dir_sticky, euid, entry_uid, dir_uid, cap_fowner)) return TargetVerdict::sticky_refused;
  return TargetVerdict::writable;
}

// judge_target on the filesystem: lstat(target), which sees the entry rename(2) replaces (not a link's referent), and
// stat(dir). A directory stat that fails gives no sticky refusal.
inline TargetJudgement judge_target_path(const std::string& target, const std::string& dir, uid_t euid, bool cap_fowner)
{
  struct stat st_target = {};
  const int rc = lstat(target.c_str(), &st_target);
  const int err = rc == 0 ? 0 : errno;
  struct stat st_dir = {};
  const bool dir_known = rc == 0 && stat(dir.c_str(), &st_dir) == 0;
  return {judge_target(rc, err, st_target.st_mode, st_target.st_uid, dir_known && (st_dir.st_mode & S_ISVTX) != 0,
                       st_dir.st_uid, euid, cap_fowner),
          err};
}
