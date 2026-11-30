#include "ncdf.h"
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

void gx_init_file_io()
{
  setenv("HDF5_USE_FILE_LOCKING", "FALSE", 0);
}

int gx_fsync_path(const std::string& path, int flags)
{
  const int fd = open(path.c_str(), flags);
  if (fd < 0) return errno;
  const int err = fsync(fd) == 0 ? 0 : errno;
  close(fd);
  return err;
}

int gx_create_file(const char* path, bool parallel, MPI_Comm comm, int* ncidp)
{
  return parallel ? nc_create_par(path, NC_CLOBBER | NC_NETCDF4, comm, MPI_INFO_NULL, ncidp)
                  : nc_create(path, NC_CLOBBER | NC_NETCDF4, ncidp);
}

int gx_open_file(const char* path, bool parallel, MPI_Comm comm, int* ncidp)
{
  return parallel ? nc_open_par(path, NC_WRITE, comm, MPI_INFO_NULL, ncidp) : nc_open(path, NC_WRITE, ncidp);
}

int gx_set_collective(bool parallel, int ncid, int varid)
{
  return parallel ? nc_var_par_access(ncid, varid, NC_COLLECTIVE) : NC_NOERR;
}

NetCDF::NetCDF(Parameters* pars, Grids* grids, Geometry* geo, string suffix) :
  parallel(pars->parallel_io), path_(pars->run_name + suffix), pars_(pars), grids_(grids), geo_(geo)
{
  // create netcdf file
  int retval;
  bool appending = false;
  const char* strb = path_.c_str(); // run_name + suffix; suffix = ".out.nc" by default

  // Append if this is a restart, we are appending on restart, and the file exists and we have access
  appending  = pars_->restart && pars_->append_on_restart
                 && ( access(strb, F_OK) == 0 ) && ( access(strb, R_OK | W_OK ) == 0 );

  // So every process determines we're appending/not-appending before creating the file
  MPI_Barrier( pars_->mpcom );

  if (appending) {
    // if restarting and output file already exists, open it so that we can append
    if (retval = gx_open_file(strb, parallel, pars_->mpcom, &fileid)) ERR(retval);
  } else { // no restart or not appending or restarting but no existing output file
    if (retval = gx_create_file(strb, parallel, pars_->mpcom, &fileid)) ERR(retval);
    pars_->append_on_restart = false; // Clobber any other logic that thinks we're still appending to this file
  }
  open_sync_fd();
  if (pars_->iproc == 0) printf("netCDF file %s: %s\n", strb, parallel ? "parallel (MPI-IO)" : "serial");

  // get netcdf handles for the dimensions
  nc_dims = new NcDims(pars_, grids_, fileid, appending );

  // set-up and write grid variables (e.g. ky, kx, etc) to netcdf
  nc_grids = new NcGrids(grids_, nc_dims, fileid, appending, parallel);

  // set-up and write geometry variables to netcdf
  if ( appending ) {
    nc_geo = nullptr;
  } else {
    nc_geo = new NcGeo(grids_, geo_, nc_dims, fileid);
  }

  nc_diagnostics = new NcDiagnostics( fileid, appending );
}

NetCDF::~NetCDF()
{
  delete nc_dims;
  delete nc_grids;
  if (nc_geo) delete nc_geo;
  delete nc_diagnostics;

  // close netcdf file
  close_nc_file();  
  fflush(NULL);
}

// On a parallel file the MPI-IO driver's flush runs MPI_File_sync (an fsync of its own descriptor) in every flush that
// is not the closing one: at every end of definitions (each implicit enddef, so several times while the header and grid
// variables are defined), in every nc_sync, and inside nc_close before nc_close's final writes. The serial (sec2)
// driver has no flush callback, so a serial file is fsynced through sync_fd_, a read-only descriptor on the inode HDF5
// writes: once after all the definitions (sync_defined), after every nc_sync, and after nc_close's writes. That equals
// the base at every record boundary and is stronger at close (the base's last writes were not fsynced). sync_fd_ is
// opened right after the create or open: no path lookup afterwards, so a moved, unlinked or recreated path neither
// stops the run nor redirects the fsync. A read-only descriptor suffices: Linux fsync(2) flushes the data and metadata
// of "the file referred to by the file descriptor" and fails with EBADF only for an invalid descriptor (the restart
// writer's fsync of its .partial file uses O_RDONLY the same way). A failed fsync exits 2, as a failed MPI_File_sync
// failed nc_sync and ERR exited 2 in the base.
void NetCDF::open_sync_fd() {
  if (parallel) return;
  sync_fd_ = open(path_.c_str(), O_RDONLY);
  if (sync_fd_ < 0) {
    printf("Error: cannot open %s for fsync: %s\n", path_.c_str(), std::strerror(errno));
    exit(2);
  }
}

void NetCDF::fsync_serial() const {
  if (parallel) return;
  if (fsync(sync_fd_) != 0) {
    printf("Error: cannot fsync %s: %s\n", path_.c_str(), std::strerror(errno));
    exit(2);
  }
}

void NetCDF::sync_defined() {
  if (parallel) return; // the MPI-IO driver already fsynced at each end of definitions
  sync();
}

void NetCDF::close_nc_file() {
  int retval;
  if (retval = nc_close(fileid)) ERR(retval);
  fsync_serial();
  if (!parallel) close(sync_fd_);
}

void NetCDF::sync() {
  int retval;
  if (retval = nc_sync(fileid)) ERR(retval);
  fsync_serial();
}
