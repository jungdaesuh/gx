Inputs
======

.. _input_file:

The GX input file
------------------

The main GX input file is parsed with `toml <https://github.com/ToruNiina/toml11>`_. Input file names should be suffixed with ``.in``, such as ``example.in``. Such an input file can be run via

.. code-block:: bash

  [/path/to/]gx example.in

This will generate an output file in NetCDF format called ``example.nc``.

The toml standard allows one to group related input variables. There are multiple
ways to specify such groupings. Since there are sample input files provided
with GX, here we will pick one particular syntactical pattern. Users are free
to use anything that is compatible with the `toml <https://github.com/ToruNiina/toml11>`_ standard.

A real-valued parameter accepts an integer as well as a float: ``t_max = 200`` and ``t_max = 200.0`` are the same.
An integer parameter accepts a float whose value is an integer, such as ``nstep = 1e5``. Any other type mismatch, for
example ``nstep = 1.5``, ``hyper = 1`` or a number in quotes, stops the run with an error that names the group, the
parameter and the value given.

Example input files can be found in the :ref:`quickstart` pages, and in the ``benchmarks`` `directory <https://bitbucket.org/gyrokinetics/gx/src/gx/benchmarks/>`_ in the GX repository.

A typical input file will be of the form

.. code-block:: toml

  debug = false
  
  [Dimensions]
  nx = ...
  ...

  [Domain]
  ...

  ...

Most of the parameters belong to groups, e.g. ``[Dimensions]`` or ``[Domain]``. 

In the following we describe each possible input parameter in each group. In practice, many of these parameters can be left unspecified so that default values are used.

``debug`` is a special parameter that does not belong to a group, and must be specified at the top of the input file before any groups:

.. list-table::
   :widths: 20, 20, 50, 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - *none*
     - ``debug``
     - If true, print debug information to standard out
     - **false**

Dimensions
++++++++++

The ``[Dimensions]`` group controls the number of grid-points/spectral basis functions in each dimension, and the number of evolved kinetic species.

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Dimensions]``
     - ``nx``
     - The number of real-space grid points in the *x* direction. Related to the number of de-aliased Fourier modes ``nkx`` via ``nkx = 1 + 2*(nx-1)/3``. Recommended for nonlinear calculations (instead of ``nkx``).
     - 
   * - ``[Dimensions]``
     - ``ny``
     - The number of real-space grid points in the *y* direction. Related to the number of de-aliased Fourier modes ``nky`` via ``nky =  1 + (ny-1)/3``. Recommended for nonlinear calculations (instead of ``nky``).
     - 
   * - ``[Dimensions]``
     - ``nkx``
     - The number of (de-aliased) Fourier modes in the *x* direction. Recommended for linear calculations (instead of ``nx``).
     - 
   * - ``[Dimensions]``
     - ``nky``
     - The number of (de-aliased) Fourier modes in the *y* direction. Recommended for linear calculations (instead of ``ny``).
     - 
   * - ``[Dimensions]``
     - ``ntheta``
     - The number of grid points used in the *z* direction.
     - **32**
   * - ``[Dimensions]``
     - ``nhermite``
     - The number of Hermite basis functions used (:math:`v_\parallel` resolution)
     - **4**
   * - ``[Dimensions]``
     - ``nlaguerre``
     - The number of Laguerre basis functions used (:math:`\mu B` resolution)
     - **2**
   * - ``[Dimensions]``
     - ``nspecies``
     - The number of kinetic species used.
     - **1**
   * - ``[Dimensions]``
     - ``nperiod``
     - The number of poloidal turns used. ``nperiod=1`` recommended for nonlinear calculations.
     - **1**

Domain
++++++

The ``[Domain]`` group controls the physical extents of the simulation domain and the boundary conditions.

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Domain]``
     - ``y0``
     - Controls box length in the binormal coordinate :math:`y` via :math:`L_y = 2\pi \texttt{y0}` (in units of :math:`\rho_\mathrm{ref}`). Also controls the minimum :math:`k_y`, so that :math:`k_{y\,\mathrm{min}}\rho_\mathrm{ref} = 1/\texttt{y0}`. 
     - **10.0**
   * - ``[Domain]``
     - ``jtwist``
     - The twist-and-shift boundary condition is controlled by ``jtwist``. This also effectively sets ``x0`` via :math:`\texttt{x0} = \texttt{y0}\,|\texttt{jtwist}|/|F|`, where
       :math:`F = \hat{s}\,(g_{21}/g_{22})_\mathrm{left} - \hat{s}\,(g_{21}/g_{22})_\mathrm{right}` is the generalized twist-and-shift factor
       (Martin et al., PPCF 60 (2018) 095008, eq. 22), with :math:`g_{21}/g_{22}` = ``gds21/gds22`` taken at the two ends of the flux tube.
       For a tube whose ends are symmetric (Miller, s-alpha, and stellarator-symmetric field lines such as VMEC or DESC at ``alpha = 0``), :math:`F = 2\hat{s}\,(g_{21}/g_{22})_\mathrm{left}`, which is :math:`2\pi\hat{s}` for one poloidal turn of an axisymmetric tube; the result is the same as before.
       Asymmetric tubes (for example field lines with ``alpha`` :math:`\neq 0`, or asymmetric cuts) now use the generalized factor, which does not depend on ``zeta_center``.
       Typically, if the magnetic shear :math:`\hat{s}` is finite, you should leave ``jtwist`` unset, or set it to an integer close to :math:`F`, which will make :math:`\texttt{x0}\approx \texttt{y0}` (the default behavior).
       The sign of ``jtwist`` sets the direction of the linkage and must be that of :math:`F`. Only the magnitude of an input ``jtwist`` is the user's choice: if its sign differs from that of :math:`F`, GX uses :math:`\mathrm{sign}(F)\,|\texttt{jtwist}|` and prints a warning. If ``x0`` is given alone, the sign comes from :math:`F` as well.
     - If finite magnetic shear: :math:`\texttt{round}(F)`, or :math:`\mathrm{sign}(F)` if that rounds to 0

       If zero magnetic shear: :math:`2\, \texttt{nx}`
   * - ``[Domain]``
     - ``x0``
     - Controls box length in the radial coordinate :math:`x` via :math:`L_x = 2\pi \texttt{x0}` (in units of :math:`\rho_\mathrm{ref}`). Also controls the minimum :math:`k_x`, so that :math:`k_{x\,\mathrm{min}}\rho_\mathrm{ref} = 1/\texttt{x0}`. Typically ``jtwist`` should be set instead of ``x0`` if the magnetic shear is finite.
       If ``x0`` is set, ``jtwist`` is reset to :math:`\texttt{round}(F\,\texttt{x0}/\texttt{y0})`, or :math:`\mathrm{sign}(F)` if that rounds to 0; its sign follows :math:`F`. ``x0`` is then adjusted to match that integer ``jtwist``.
     - If finite magnetic shear: :math:`\texttt{y0}\,|\texttt{jtwist}|/|F|`

       If zero magnetic shear: :math:`\texttt{y0}`
   * - ``[Domain]``
     - ``boundary``
     - | Controls the boundary condition in the :math:`z` (parallel) direction. The following options are possible: 
       | - ``"linked"``: twist-and-shift BC, with generalization for non-axisymmetric geometry (Martin et al 2018).
       | - ``"forced periodic"`` (or simply ``"periodic"``): use periodic BCs with no cutting of flux tube. 
       | - ``"exact periodic"``: cut flux tube at a location where gds21 = 0, and then use periodic BCs (currently for VMEC geometry only). 
       | - ``"continuous drifts"``: cut flux tube at a location where gbdrift0 = 0, and then use (generalized) twist-and-shift BC (currently for VMEC geometry only). 
       | - ``"fix aspect"``: cut flux tube at a location where y0/x0 takes the desired value, and then use (generalized) twist-and-shift BC (VMEC geometry only).
     - **"linked"**
   * - ``[Domain]``
     - ``zp``
     - Number of :math:`2\pi` segments in the :math:`z` (parallel) direction. Usually ``nperiod`` should be set instead.
     - :math:`2\,\texttt{nperiod}-1`
   * - ``[Domain]``
     - ``nonTwist``
     - If true, use the non-twisting flux tube (NTFT) parallel boundary condition instead of the standard linked twist-and-shift. See the note on cuFFT sizes below.
     - **false**

With ``nonTwist = true``, every linked chain is Fourier transformed with cuFFT callbacks. NVIDIA's cuFFT documentation
(`section 2.9.1 <https://docs.nvidia.com/cuda/cufft/index.html>`_) lists callbacks as unsupported for transform sizes
with a prime factor of 127 or more. At setup, GX (rank 0) prints a warning for each chain length whose largest prime
factor is >= 127; the run continues (lengths 137 and 229 were verified on cuFFT 11.4.1). Choose ``nx``, ``ny``,
``ntheta`` and ``jtwist`` to avoid such lengths. Any cuFFT plan, create or execution failure stops the run and prints
the cuFFT error name.

Physics
+++++++

Parameters that control physics options are specified in the ``[Physics]`` group:

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Physics]``
     - ``beta``
     - This is the reference beta value, :math:`\beta_\mathrm{ref} = 8\pi n_\mathrm{ref} T_\mathrm{ref}/B^2`. Typically it would be approximately
       half of the total beta. If ``beta > 0.0`` then electromagnetic terms will be used (depending on ``fapar`` and ``fbpar`` values); otherwise, if ``beta <= 0.``, it is ignored and the calculation is electrostatic.
     - **0.0**
   * - ``[Physics]``
     - ``nonlinear_mode``
     - Set to true to include nonlinear terms in the equations. 
     - **false**
   * - ``[Physics]``
     - ``fphi``
     - Factor multiplying electrostatic potential :math:`\Phi`
     - **1.0**
   * - ``[Physics]``
     - ``fapar``
     - Factor multiplying electromagnetic vector potential :math:`A_\parallel`
     - **0.0**
   * - ``[Physics]``
     - ``fbpar``
     - Factor multiplying electromagnetic compressional fluctuation :math:`\delta B_\parallel`
     - **0.0**
   * - ``[Physics]``
     - ``g_exb``
     - Background flow shear rate :math:`\gamma_E = (\rho/q)\,d\omega/d\rho` (GS2 convention), in units of :math:`v_\mathrm{ref}/L_\mathrm{ref}`, where :math:`\omega` is the toroidal rotation frequency.
       With ``pvg_factor*g_exb != 0``, it drives the parallel-velocity-gradient (PVG) term (see :ref:`flow_shear`), whatever the value of ``ExBshear``, and the geometry must provide :math:`I = R B_\zeta` and ``rhoc``.
     - **0.0**
   * - ``[Physics]``
     - ``ExBshear``
     - If true, include the ExB shearing of the turbulence by ``g_exb`` (time-dependent radial wavenumber :math:`k_x^* = k_x - k_y\,\texttt{g\_exb}\,t`). If false while ``g_exb != 0``, only the PVG drive acts (unless ``pvg_factor = 0``). The fields :math:`\phi`, :math:`A_\parallel`, :math:`B_\parallel` are remapped in :math:`k_x` together with the distribution function. Each remap call must shift :math:`k_x^*` by less than one cell, :math:`k_{y,\max}\,|\texttt{g\_exb}|\,\Delta t < 1/x_0` (``rk4`` remaps twice per step, with :math:`\Delta t/2`); otherwise the run stops with exit status 2 (see below).
     - **true** if ``g_exb != 0``, else **false**
   * - ``[Physics]``
     - ``ExBshear_phase``
     - If true, include the phase correction of the ExB-sheared modes in the nonlinear term. Only relevant for nonlinear calculations with ``ExBshear = true``.
     - **true**
   * - ``[Physics]``
     - ``pvg_factor``
     - Factor multiplying the PVG drive of ``g_exb`` only; its shear rate is ``pvg_factor*g_exb``. ExB shearing stays controlled by ``ExBshear`` and ``g_exb``. ``pvg_factor = 0`` turns the PVG drive and its time-step term off, which gives pure ExB shear (the model earlier versions of GX effectively ran); the geometry then needs neither :math:`I` nor ``rhoc``.
     - **1.0**

.. _flow_shear:

Flow shear
~~~~~~~~~~

A sheared toroidal flow enters through ``g_exb``. It has two effects:

- **ExB shear** (when ``ExBshear = true``): the radial wavenumber of each mode advances as :math:`k_x^* = k_x - k_y\,\texttt{g\_exb}\,t`.
- **Parallel-velocity-gradient (PVG) drive** (whenever ``pvg_factor*g_exb != 0``): a drive :math:`-i k_y P\, x\,\langle\chi\rangle F_M` with
  :math:`P = I\,|q|\,\texttt{pvg\_factor}\,\texttt{g\_exb}/(\texttt{rhoc}\, v_{t,s} B)` and :math:`x = v_\parallel/v_{t,s}`. It acts on the electrostatic part of :math:`\langle\chi\rangle` and, when ``fapar`` or ``fbpar`` are on, on its electromagnetic parts.
  This drive is included by default (``pvg_factor = 1.0``); earlier versions of GX omitted it. :math:`I` enters with the sign the geometry writes in GX's frame, :math:`q` as a magnitude. In the Miller frame (:math:`I > 0`) this is the GS2 and stella convention. Files in VMEC's own orientation have :math:`I < 0` (for example the W7-X and tokamak wouts shipped with GX); their PVG drive has the opposite sign relative to the ExB shear from that of an :math:`I > 0` file, as the physics of the mirrored frame requires.
  ``pvg_factor`` scales it; ``pvg_factor = 0`` removes it and its time-step term.

The PVG drive needs :math:`I = R B_\zeta/(L_\mathrm{ref} B_\mathrm{ref})` (``R_geo``) and the surface label ``rhoc`` = :math:`r/a`. GX checks them only when ``pvg_factor*g_exb != 0``; it then stops with an error if :math:`I` or ``rhoc`` is missing, or if ``rhoc <= 0``. A ``rhoc`` in the geometry file overrides the ``[Geometry] rhoc`` input. The sources are:

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - ``geo_option``
     - Source of :math:`I` and ``rhoc``
   * - ``"miller"``
     - The module writes ``R_geo`` and ``rhoc`` as eik header columns. The Miller frame has :math:`I > 0`, so ``[Geometry] R_geo <= 0`` stops the geometry module (and the run) for any ``g_exb``. Otherwise never stops.
   * - ``"vmec_c"``
     - Written by the module to its eik or NetCDF file (never stops): :math:`I` is the angle average of the covariant :math:`B_\zeta` (the :math:`m = n = 0` mode of ``bsubvmnc``, Boozer :math:`G`) in units of :math:`L_\mathrm{ref} B_\mathrm{ref}`, and ``rhoc`` = :math:`\sqrt{s}`. For a stellarator this models rigid toroidal rotation; GX prints a note.
   * - ``"slab"``, or the legacy ``[Geometry] slab = true`` with ``"s-alpha"``, ``"const-curv"`` or ``igeo = 0``
     - :math:`I` is the ``[Geometry] RBzeta`` input with its sign (as GS2's ``btor_slab``; ``RBzeta = 0`` gives a flow perpendicular to :math:`\mathbf{B}`, i.e. no PVG drive) and ``rhoc`` is the ``[Geometry] rhoc`` input. Stops if either is absent.
   * - ``"s-alpha"``, ``"const-curv"`` (without ``slab = true``)
     - :math:`I` = ``Rmaj`` and ``rhoc`` = ``eps*Rmaj``. Any ``[Geometry] rhoc`` input is replaced by this value (GX prints a note if they differ). Stops if ``rhoc <= 0``.
   * - ``"eik"`` (a reused file), ``"nc"``, ``"vmec"``/``"pyvmec"``, ``"gs2_geo"``
     - :math:`I` from the file's ``R_geo`` (an eik header column or a NetCDF scalar); ``rhoc`` from the file, else the ``[Geometry] rhoc`` input. Stops if the file has no ``R_geo``, or if neither the file nor the input gives ``rhoc``. The pyvmec module writes ``R_geo`` (Boozer :math:`G/(B_\mathrm{ref} a)`) and ``rhoc`` (:math:`\sqrt{s}`) into its eik.nc file; gs2_geo files and older files may lack them.
   * - ``"desc"``
     - The module writes the eik header columns ``R_geo`` and ``rhoc`` (``rhotor``). Never stops.

``RBzeta`` may only be set in a slab, ``geo_option = "slab"`` or the legacy ``[Geometry] slab = true`` with ``"s-alpha"``, ``"const-curv"`` or ``igeo = 0``; on any other geometry it stops the run.

For pure ExB shear without the PVG drive, set ``pvg_factor = 0``.


Time
+++++

Parameters that control the time-stepping are set in the ``[Time]`` group:

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Time]``
     - ``dt``
     - The maximum timestep allowed. The actual timestep will be set by stability constraints.
     - **0.05**
   * - ``[Time]``
     - ``nstep``
     - The number of timesteps to take. Set this or ``t_max`` to control the length of the simulation.
     - 
   * - ``[Time]``
     - ``t_max``
     - End time of the simulation, in code units. Set this or ``nstep`` to control the length of the simulation.
     - 
   * - ``[Time]``
     - ``t_add``
     - If restarting the simulation, run for an additional ``t_add`` time units.
     - 
   * - ``[Time]``
     - ``scheme``
     - | This string variable chooses the time-stepping scheme to be used. Choices are:
       | ``"rk3"``: 3rd order Runge-Kutta (recommended)
       | ``"rk4"``: 4th order Runge-Kutta
       | ``"sspx3"``: 3rd order SSP Runge-Kutta with extended stability 
       | ``"k10"``: Ketcheson's 10 stage, 4th order low-storage method. Useful for problems with memory constraints.
       | ``"sspx2"``: 2nd order SSP Runge-Kutta
       | Any other value stops the run with an error.
     - **"rk3"**
   * - ``[Time]``
     - ``stages``
     - The number of Runge-Kutta stages to be used for certain time-stepping schemes. Not relevant
       for most choices of ``scheme``. 
     - **10**    
   * - ``[Time]``
     - ``cfl``
     - Safety cushion factor on timestep size. The timestep used will be the computed allowable timestep multiplied by ``cfl``. If encountering numerical issues, decreasing ``cfl`` is one of the first things to try!
     - **0.9**    

Initialization
+++++++++++++++

The ``[Initialization]`` group controls the initial conditions. 

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Initialization]``
     - ``init_field``
     - The initial perturbation is applied to this component of the distribution function: one of ``"density"``, ``"upar"``, ``"tpar"``, ``"tperp"``, ``"qpar"``, ``"qperp"`` or ``"all"``. Any other value stops the run with an error.
     - **"density"**    
   * - ``[Initialization]``
     - ``init_amp``
     - The amplitude of the initial perturbation.
     - **1.0e-5**    
   * - ``[Initialization]``
     - ``ikpar_init``
     - Parallel wavenumber of the initial perturbation
     - **0**
   * - ``[Initialization]``
     - ``init_electrons_only``
     - Only apply initial perturbations to electrons (when using a kinetic electron species)
     - **false**
   * - ``[Initialization]``
     - ``random_init``
     - Use completely random initial conditions (e.g. no mode structure in :math:`z`)
     - **false**
   * - ``[Initialization]``
     - ``gaussian_init``
     - Use a gaussian initial condition in :math:`z` with an envelope of :math:`a + b*sin(z-z0)`
     - **false**
   * - ``[Initialization]``
     - ``gaussian_envelope_constant_coefficient``
     - Coefficient :math:`a` in the above expression for gaussian initial condition
     - **1.0**
   * - ``[Initialization]``
     - ``gaussian_envelope_sine_coefficient``
     - Coefficient :math:`b` in the above expression for gaussian initial condition
     - **0.0**
   * - ``[Initialization]``
     - ``gaussian_width``
     - Width (in z) of the gaussian initial condition
     - **0.5**

Geometry
++++++++

The ``[Geometry]`` group controls the simulation geometry. 

.. For more details about geometry options, see :ref:`geo`.

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Geometry]``
     - ``geo_option``
     - String specifying the geometry setup. Options are ``{"s-alpha", "miller", "vmec", "pyvmec", "vmec_c", "desc", "eik", "nc", "slab", "const-curv", "gs2_geo"}``. ``"vmec"`` and ``"pyvmec"`` both run the Python VMEC module.
     - **"miller"**
   * - ``[Geometry]``
     - ``bgrad_option``
     - How file-based geometries compute the mirror-force coefficient ``bgrad``: ``"spectral"`` (stock GX periodic FFT of ``bmag``) or ``"analytic"`` (file ``bgrad`` with per-source fallback). See :ref:`bgrad`.
     - **"spectral"**

Each ``geo_option`` has some parameters that control the geometry specification. The following groups of parameters are the parameters that can/should be specified for a particular choice of ``geo_option``. All parameters live in the ``[Geometry]`` block. Note that some parameters overlap between different ``geo_option``'s.

geo_option = "miller"
~~~~~~~~~~~~~~~~~~~~~~~~~~

This option specifies a local Miller equilibrium for a tokamak.

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Geometry]``
     - ``Rmaj``
     - The ratio of the major radius at the center of the flux surface to the equilibrium-scale reference length, :math:`R/L_\mathrm{ref}`. 
       The choice of ``Rmaj`` can effectively choose the definition of :math:`L_\mathrm{ref}`.
       Setting ``Rmaj = 1.0`` effectively sets :math:`L_\mathrm{ref} = R`. 
       Setting ``Rmaj`` to the aspect ratio :math:`R/a` (with :math:`a` the minor radius) effectively sets :math:`L_\mathrm{ref} = a`.
     - **1.0**
   * - ``[Geometry]``
     - ``qinp``
     - The magnetic safety factor, :math:`q = (r/R)(B_t/B_p)`.
     - **1.4**
   * - ``[Geometry]``
     - ``shat``
     - The global magnetic shear, :math:`\hat{s} = (r/q) dq/dr`. 
     - **0.8**
   * - ``[Geometry]``
     - ``shift``
     - This characterizes the
       Shafranov shift and is sometimes called alpha. It should normally be a non-negative number.
     - **0.0**
   * - ``[Geometry]``
     - ``rhoc``
     - Flux surface label given by ratio of midplane diameter to the reference length, :math:`\rho = r/L_\mathrm{ref}`. Also the ``rhoc`` of the flow-shear drive (see :ref:`flow_shear`).
     - 
   * - ``[Geometry]``
     - ``R_geo``
     - Major radius of magnetic field reference point, normalized to :math:`L_\mathrm{ref}` (i.e. :math:`B_t(R_\mathrm{geo}) = B_\mathrm{ref}`). The module writes it to the eik file as :math:`I = R B_\zeta/(L_\mathrm{ref} B_\mathrm{ref})` for the flow-shear drive. Must be > 0; otherwise the Miller module stops.
     - 
   * - ``[Geometry]``
     - ``akappa``
     - Elongation of flux surface. 
     - 
   * - ``[Geometry]``
     - ``akappri``
     - Radial gradient of elongation of flux surface.
     - 
   * - ``[Geometry]``
     - ``tri``
     - Triangularity of flux surface.
     - 
   * - ``[Geometry]``
     - ``tripri``
     - Radial gradient of triangularity of flux surface.
     - 
   * - ``[Geometry]``
     - ``betaprim``
     - Radial gradient of equilibrium pressure. Used in the calculation of the Shafranov shift. 
     - 

geo_option = "vmec"
~~~~~~~~~~~~~~~~~~~~~~~~~~

This option (also ``geo_option = "pyvmec"``) generates the geometry from a VMEC equilibrium output file in NetCDF format with the Python VMEC module. This is typically used for stellarators. See also the ``boundary`` parameter in ``[Domain]``, where some options are only available for VMEC geometry. The C++ VMEC module is selected with ``geo_option = "vmec_c"`` (below).

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Geometry]``
     - ``vmec_file``
     - (Path to) the VMEC equilibrium NetCDF output file.
     - 
   * - ``[Geometry]``
     - ``alpha``
     - Field line label. 
     - **0.0**
   * - ``[Geometry]``
     - ``npol``
     - Number of poloidal turns. May be reduced based on ``boundary``.
     - **1.0**
   * - ``[Geometry]``
     - ``desired_normalized_toroidal_flux`` or ``torflux``
     - Flux surface label given by :math:`\rho = \sqrt{\Psi/\Psi_{LCFS}}`, where :math:`\Psi` is the toroidal flux.
     - **0.25**
   * - ``[Geometry]``
     - ``vmec_surface_option``
     - Controls how the flux surface is chosen. 0 = use exact radius requested. 1 = use nearest value of the VMEC half grid. 2 = use nearest value of the VMEC full grid.
     - **0**
   * - ``[Geometry]``
     - ``which_crossing``
     - For ``boundary = "exact periodic"``, ``boundary = "continuous drifts"``, or ``boundary = "fix aspect"``, this controls which crossing of the relevant quantity to cut the flux tube at. Negative values count from the end of the flux tube.
       With ``npol_min``, only crossings beyond :math:`\texttt{npol\_min}\,\pi` are counted, from 0.
     - **-1**; **0** if ``npol_min`` is set
   * - ``[Geometry]``
     - ``npol_min``
     - Minimum half-length of the tube in poloidal turns: the field line is built on :math:`[-2\,\texttt{npol\_min}\,\pi, 2\,\texttt{npol\_min}\,\pi]` (Boozer angle) and, with a cut, the tube is cut at a crossing beyond :math:`\texttt{npol\_min}\,\pi`.
     - unset
   * - ``[Geometry]``
     - ``verbose``
     - Set to 1 to print lots of information from VMEC geometry module.
     - **0**

geo_option = "vmec_c"
~~~~~~~~~~~~~~~~~~~~~~~~~~

This option generates the geometry from a VMEC equilibrium output file with the C++ VMEC module, which writes an eik file or a NetCDF file and then reads it. The cut options of ``boundary`` in ``[Domain]`` (``"exact periodic"``, ``"continuous drifts"``, ``"fix aspect"``) are available. The module evaluates every coefficient directly from the Fourier representation of the equilibrium, locates the cut crossings independently of ``ntheta`` and writes the mirror-force coefficient ``bgrad``, :math:`I` (``R_geo``) and ``rhoc`` to its output. Equilibria without stellarator symmetry (``lasym``) are supported.

With a cut, the right end of the tube is the crossing selected by ``which_crossing``, and the left end is the crossing of the opposite level (for ``"fix aspect"``: :math:`-m` for :math:`+m`; zero for the other two options) nearest to the mirror image of the right end, so both ends are allowed end points. The left end is searched for on :math:`\theta < 0`, or on :math:`\theta < -\texttt{npol\_min}\,\pi` when ``npol_min`` is set. On a stellarator-symmetric field line the tube is symmetric. If the inversion from PEST to VMEC :math:`\theta` fails its residual check, the module stops with a message.

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Geometry]``
     - ``vmec_file``
     - (Path to) the VMEC equilibrium NetCDF output file, prefixed by ``vmec_path``.
     -
   * - ``[Geometry]``
     - ``desired_normalized_toroidal_flux`` or ``torflux``
     - Flux surface label :math:`s = \Psi/\Psi_{LCFS}`. The flow-shear ``rhoc`` written by the module is :math:`\sqrt{s}`. A value outside :math:`[0, 1]`, or NaN, stops the module.
     - **0.25**
   * - ``[Geometry]``
     - ``vmec_surface_option``
     - Controls how the flux surface is chosen. 0 = use exact radius requested. 1 = use nearest value of the VMEC half grid. 2 = use nearest value of the VMEC full grid.
     - **0**
   * - ``[Geometry]``
     - ``alpha``
     - Field line label, :math:`\alpha = \theta_\mathrm{PEST} - \iota\zeta`.
     - :math:`-\iota\,\texttt{zeta\_center}`
   * - ``[Geometry]``
     - ``zeta_center``
     - Toroidal angle of the centre of the tube (origin of the secular term of :math:`\nabla\alpha`).
     - **0.0**
   * - ``[Geometry]``
     - ``npol``
     - Half-length of the tube in poloidal turns without a cut: the tube is :math:`[-\texttt{npol}\,\pi, \texttt{npol}\,\pi]` in PEST :math:`\theta`. With a cut and no ``npol_min``, crossings are searched for on this range. Not used with a cut and ``npol_min``. It must be finite and :math:`> 0`, or the module stops.
     - **1**
   * - ``[Geometry]``
     - ``npol_min``
     - Only with a cut (``boundary`` = ``"exact periodic"``, ``"continuous drifts"`` or ``"fix aspect"``): crossings are searched for on :math:`[-2\,\texttt{npol\_min}\,\pi, 2\,\texttt{npol\_min}\,\pi]` in PEST :math:`\theta`, and both ends of the tube lie beyond :math:`\pm\texttt{npol\_min}\,\pi`.
       Without a cut, ``npol_min`` is ignored and the tube is :math:`[-\texttt{npol}\,\pi, \texttt{npol}\,\pi]` (unlike ``geo_option = "vmec"``, which then uses :math:`\pm 2\,\texttt{npol\_min}\,\pi`).
       It must be finite and :math:`\ge 0`, or the module stops; a negative value no longer means off.
     - **0** (off)
   * - ``[Geometry]``
     - ``which_crossing``
     - Selects the crossing for the right end of a cut tube.
       Without ``npol_min``: :math:`k > 0` is the :math:`k`-th crossing at :math:`\theta > 0`, counted outward from the centre; 0 is not allowed.
       With ``npol_min``: :math:`k \ge 0` is the :math:`(k+1)`-th crossing beyond :math:`\texttt{npol\_min}\,\pi` (0-based, as in ``geo_option = "vmec"``).
       In both cases :math:`k < 0` counts inward from the end of the searched range (-1 = outermost). An unavailable value stops the module with the allowed range.
     - **-1**; **0** with ``npol_min`` and a cut
   * - ``[Geometry]``
     - ``usenc``
     - If true, the module writes a NetCDF geometry file; otherwise an eik file. Both carry the same information.
     - **true**
   * - ``[Geometry]``
     - ``verbose``
     - Set to 1 to print lots of information from the VMEC geometry module, including the crossings found and the tube ends.
     - **0**

geo_option = "eik"
~~~~~~~~~~~~~~~~~~~~~~~~~~

Read the geometry arrays from a text file in GS2's eik.out format.

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Geometry]``
     - ``geo_file``
     - (Path to) eik geometry file.
     - "eik.out"

The eik file is plain text. Its first two lines are a header line of column names and one line of values,
``ntgrid nperiod ntheta drhodpsi rmaj shat kxfac q`` followed by optional columns. Then come four blocks, each a
heading line and ``ntheta+1`` rows: ``gbdrift gradpar grho tgrid``, ``cvdrift gds2 bmag tgrid``,
``gds21 gds22 tgrid`` and ``cvdrift0 gbdrift0 tgrid``.

- **Optional header columns** are matched by the name the header line gives them, so their order does not matter.
  GX uses ``R_geo`` (:math:`I = R B_\zeta/(L_\mathrm{ref} B_\mathrm{ref})`, needed when ``pvg_factor*g_exb != 0``),
  ``rhoc`` (overrides ``[Geometry] rhoc``), ``B_ref``, ``a_ref``, ``grhoavg`` and ``surfarea``; other names (for
  example ``scale``) are ignored. If the header line does not name every value, the extra values are read in the
  legacy order ``B_ref a_ref grhoavg surfarea``.
- **Optional bgrad block.** After the last block, a heading line exactly ``bgrad tgrid`` followed by ``ntheta+1``
  rows ``<bgrad> <tgrid>`` gives the mirror-force coefficient :math:`\texttt{bgrad} = \texttt{gradpar}\,d\ln B/dz`.
  Its ``tgrid`` must match the other blocks; a short or misaligned block stops the run. Any other trailing line is
  ignored, so files without the block are read as before.

The number of points along the tube must match the file: the input's ``ntheta`` times :math:`2\,\texttt{nperiod}-1` must equal the file's ``ntheta`` times :math:`2\,\texttt{nperiod}-1`, or the run stops. The file's ``nperiod`` replaces the input's; GX does not require the two to be equal (the Miller module, for example, writes ``nperiod = 1`` with all the points).

.. _bgrad:

Mirror-force coefficient bgrad
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For file-based geometries (``"miller"``, ``"vmec"``/``"pyvmec"``, ``"vmec_c"``, ``"desc"``, ``"gs2_geo"``, ``"eik"`` and
``"nc"``), ``[Geometry] bgrad_option`` selects how GX computes :math:`\texttt{bgrad} = \texttt{gradpar}\,d\ln B/dz`:

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Geometry]``
     - ``bgrad_option``
     - ``"spectral"`` computes ``bgrad`` with GX's periodic FFT derivative of ``bmag`` (matching stock GX).
       ``"analytic"`` uses the geometry file's ``bgrad`` (eik ``bgrad tgrid`` block or NetCDF variable ``bgrad`` on
       ``z``) when present, and otherwise falls back by geometry source.
     - ``"spectral"``

When ``bgrad_option = "analytic"`` and the geometry file does not provide ``bgrad``, GX computes it from ``bmag`` by a
method chosen by the geometry source:

- **Spectral derivative**, for sources whose tube is periodic in ``bmag``: ``"miller"``, ``"eik"``, ``"nc"`` and
  ``"gs2_geo"``.
- **Spline derivative**, for generated tubes that need not be periodic: ``"vmec"``/``"pyvmec"``, ``"desc"`` and
  ``"vmec_c"``.

In practice ``"vmec"``/``"pyvmec"`` (NetCDF variable ``bgrad``), ``"desc"`` (eik ``bgrad tgrid`` block) and
``"vmec_c"`` (both, for ``usenc = true`` and ``false``) write ``bgrad`` computed analytically from the equilibrium,
so ``bgrad_option = "analytic"`` uses the file's ``bgrad``. The spline applies only to a file from these modules that
has no ``bgrad``. Analytic geometries (``"s-alpha"``, ``"slab"``, ``"const-curv"``) always use their analytic formula.


geo_option = "nc"
~~~~~~~~~~~~~~~~~~~~~~~~~~

Read the geometry arrays from a NetCDF file.

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Geometry]``
     - ``geo_file``
     - (Path to) NetCDF geometry file.
     - 

Besides the geometry arrays, GX reads these optional variables when present: the scalars ``R_geo``
(:math:`I`, needed when ``pvg_factor*g_exb != 0``) and ``rhoc`` (overrides ``[Geometry] rhoc``), and ``bgrad`` on the ``z``
dimension (see :ref:`bgrad`).
     

geo_option = "s-alpha", geo_option = "const-curv"
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Geometry]``
     - ``eps``
     - Flux surface label given by the inverse aspect ratio of the surface in question, :math:`\epsilon = r/R`.
     - **0.167**
   * - ``[Geometry]``
     - ``Rmaj``
     - The ratio of the major radius at the center of the flux surface to the equilibrium-scale reference length, :math:`R/L_\mathrm{ref}`.  The choice of ``Rmaj`` can effectively choose the definition of :math:`L_\mathrm{ref}`. Setting ``Rmaj = 1.0`` effectively sets :math:`L_\mathrm{ref} = R`. Setting ``Rmaj`` to the aspect ratio :math:`R/a` (with :math:`a` the minor radius) effectively sets :math:`L_\mathrm{ref} = a`.
     - **1.0**
   * - ``[Geometry]``
     - ``qinp``
     - The magnetic safety factor, :math:`q = (r/R)(B_t/B_p)`.
     - **1.4**
   * - ``[Geometry]``
     - ``shat``
     - The global magnetic shear, :math:`\hat{s} = (r/q) dq/dr`. 
     - **0.8**
   * - ``[Geometry]``
     - ``shift``
     - This characterizes the Shafranov shift and is sometimes called alpha. It should normally be a non-negative number.
     - **0.0**
   * - ``[Geometry]``
     - ``RBzeta``
     - Only for a slab (``geo_option = "slab"``, or the legacy ``slab = true`` with ``geo_option = "s-alpha"`` or ``"const-curv"`` or ``igeo = 0``): :math:`I = R B_\zeta/(L_\mathrm{ref} B_\mathrm{ref})` for the flow-shear drive (see :ref:`flow_shear`). Required, together with ``rhoc``, when ``pvg_factor*g_exb != 0``; 0 means a flow perpendicular to :math:`\mathbf{B}`. Setting it outside a slab stops the run.
     -

For ``geo_option = "s-alpha"``, the flow-shear drive uses :math:`I` = ``Rmaj`` and ``rhoc`` = ``eps*Rmaj``; with the legacy ``slab = true`` it is a slab, which uses ``RBzeta`` and the ``rhoc`` input instead.


geo_option = "gs2_geo"
~~~~~~~~~~~~~~~~~~~~~~~~~~

This option calls GS2's eiktest executable to run GS2's geometry module directly. This is useful for generating geometry from a g-eqdsk equilibrium file, which is currently not natively supported in GX. This option requires separately building GS2's eiktest and setting ``GS2_PATH`` in the Makefile. For parameter definitions, see the GS2 documentation, or see the comments at the top of src/geo/geometry.f90 in the GS2 source code.

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Geometry]``
     - ``rhoc``
     - Value of flux surface label :math:`\rho`, depending on choice of ``irho``
     - **0.5**    
   * - ``[Geometry]``
     - ``irho``
     - | Choose flux surface label:
       | case (1) :: sqrt(toroidal flux)/sqrt(toroidal flux of LCFS)
       | case (2) :: diameter/(diameter of LCFS).  recommended
       | case (3) :: poloidal flux/(poloidal flux of LCFS)
     - **2**    
   * - ``[Geometry]``
     - ``eqfile``
     - (Path to) numerical equilibrium file to read
     -     
   * - ``[Geometry]``
     - ``iflux``
     - Use ``iflux=1`` to use a numerical equilibrium (EFIT, CHEASE, etc)
     - **0**    
   * - ``[Geometry]``
     - ``geoType``
     - 
     - **0**    
   * - ``[Geometry]``
     - ``delrho``
     - 
     - **0.01**    
   * - ``[Geometry]``
     - ``bishop``
     - 
     - **0**    
   * - ``[Geometry]``
     - ``isym``
     - 
     - **0**    
   * - ``[Geometry]``
     - ``s_hat_input``
     - 
     - **1.0**    
   * - ``[Geometry]``
     - ``p_prime_input``
     - 
     - **-2.0**    
   * - ``[Geometry]``
     - ``invLp_input``
     - 
     - **5.0**    
   * - ``[Geometry]``
     - ``alpha_input``
     - 
     - **0.0**    
   * - ``[Geometry]``
     - ``efit_eq``
     - Set true to use an EFIT (e.g. g-eqdsk) equilibrium.
     - **false**    
   * - ``[Geometry]``
     - ``dfit_eq``
     - 
     - **false**    
   * - ``[Geometry]``
     - ``gen_eq``
     - 
     - **false**    
   * - ``[Geometry]``
     - ``ppl_eq``
     - 
     - **false**    
   * - ``[Geometry]``
     - ``local_eq``
     - 
     - **false**    
   * - ``[Geometry]``
     - ``idfit_eq``
     - 
     - **false**    
   * - ``[Geometry]``
     - ``chs_eq``
     - 
     - **false**    
   * - ``[Geometry]``
     - ``transp_eq``
     - 
     - **false**    
   * - ``[Geometry]``
     - ``gs2d_eq``
     - 
     - **false**    

Species
+++++++

The ``[species]`` group specifies parameters like charge, mass, and gradients of each kinetic species. A gyrokinetic run needs this group; without it the run stops with an error (KREHM runs do not use it). For each parameter, an array is provided with entries for each species. Note that only the first ``nspecies`` elements will be read. For example, a typical ``[species]`` group might look like

.. code-block:: toml

  # it is okay to have extra species data here; only the first nspecies elements of each item are used
  [species]
   z     = [ 1.0,      -1.0     ]         # charge (normalized to Z_ref)
   mass  = [ 1.0,       2.7e-4  ]         # mass (normalized to m_ref)
   dens  = [ 1.0,       1.0     ]         # density (normalized to dens_ref)
   temp  = [ 1.0,       1.0     ]         # temperature (normalized to T_ref)
   tprim = [ 2.49,      2.49    ]         # temperature gradient, L_ref/L_T
   fprim = [ 0.8,       0.8     ]         # density gradient, L_ref/L_n
   vnewk = [ 0.0,       0.0     ]         # collision frequency
   type  = [ "ion",  "electron" ]         # species type

If ``nspecies=1``, only the first values of each table will be used (to set up the ion species). If ``nspecies=2`` the electron data will be used as well.

For electron-ion collisions, the first species of type ``"ion"`` in input order is the main ion: it supplies the ion charge for :math:`\nu_{ei} = Z_i \nu_{ee}` and the ion flow, whatever the position of the electrons in the list. If no kinetic ion is present, the ions are treated as immobile with :math:`Z = 1`.

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[species]``
     - ``z``
     - The charge (normalized to :math:`Z_\mathrm{ref}`)
     -
   * - ``[species]``
     - ``mass``
     - The mass (normalized to :math:`m_\mathrm{ref}`)
     -
   * - ``[species]``
     - ``dens``
     - The density (normalized to :math:`n_\mathrm{ref}`)
     -
   * - ``[species]``
     - ``temp``
     - The temperature (normalized to :math:`T_\mathrm{ref}`)
     - **1.0**
   * - ``[species]``
     - ``tprim``
     - Temperature gradient, :math:`L_\mathrm{ref}/L_T`
     -
   * - ``[species]``
     - ``fprim``
     - Density gradient, :math:`L_\mathrm{ref}/L_n`
     - 
   * - ``[species]``
     - ``vnewk``
     - The collision frequency
     - **0.0**
   * - ``[species]``
     - ``type``
     - The type of species: exactly ``"ion"`` or ``"electron"``. Any other string (for example ``"ions"`` or ``"Ion"``) stops the run with an error.
     - (required)

Boltzmann
++++++++++

The ``[Boltzmann]`` group sets up a Boltzmann species, which can be either electrons (e.g. for ITG calculations) or ions (e.g. for ETG calculations).

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Boltzmann]``
     - ``add_Boltzmann_species``
     - If true, include a species with a Boltzmann response
     - **false**
   * - ``[Boltzmann]``
     - ``Boltzmann_type``
     - Specify the Boltzmann species type. Choose either ``"electrons"`` or ``"ions"``.
     - **"electrons"**
   * - ``[Boltzmann]``
     - ``tau_fac``
     - Set the value of :math:`\tau = T_\mathrm{ref}/T_\mathrm{Boltzmann}` (which is usually :math:`\tau = T_\mathrm{kinetic}/T_\mathrm{Boltzmann}`).
     - **1.0**

Dissipation
+++++++++++

The ``[Dissipation]`` group controls numerical dissipation parameters, including (mostly experimental) closure models. For more details, see :ref:`diss` and :ref:`closures`.

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Dissipation]``
     - ``hypercollisions``
     - If true, use hypercollision model to provide hyper-dissipation at grid-scales in velocity space. For details, see :ref:`diss`.
     - **false**
   * - ``[Dissipation]``
     - ``nu_hyper_l``
     - If ``hypercollisions=true``, sets strength of Laguerre hypercollisions at grid-scales in :math:`\mu B`. 
     - **0.5**
   * - ``[Dissipation]``
     - ``nu_hyper_m``
     - If ``hypercollisions=true``, sets strength of Hermite hypercollisions at grid-scales in :math:`v_\parallel`. 
     - **0.5**
   * - ``[Dissipation]``
     - ``p_hyper_l``
     - If ``hypercollisions=true``, sets exponent of Laguerre hypercollisions.
     - **6**
   * - ``[Dissipation]``
     - ``p_hyper_m``
     - If ``hypercollisions=true``, sets exponent of Hermite hypercollisions.
     - **6**
   * - ``[Dissipation]``
     - ``hyper``
     - If true, use a simple hyperdiffusivity model to provide hyper-dissipation at grid-scales in the perpendicular dimensions. Recommended only for nonlinear calculations. For details, see :ref:`diss`.
     - **false**
   * - ``[Dissipation]``
     - ``D_hyper``
     - If ``hyper=true``, sets strength of hyperdiffusivity
     - **0.5**
   * - ``[Dissipation]``
     - ``p_hyper``
     - If ``hyper=true``, sets exponent of hyperdiffusivity to ``2*p_hyper``.
     - **2**
   * - ``[Dissipation]``
     - ``HB_hyper``
     - If true, use the Hammett-Belli hyperdiffusivity model to provide hyper-dissipation at grid-scales in the perpendicular dimensions. Recommended only for nonlinear calculations. For details, see :ref:`diss`.
     - **false**
   * - ``[Dissipation]``
     - ``D_HB``
     - If ``HB_hyper=true``, sets the strength of the H-B hyperdiffusivity model.
     - **1.0**
   * - ``[Dissipation]``
     - ``w_osc``
     - If ``HB_hyper=true``, sets the frequency parameter in the H-B model.
     - **0.0**
   * - ``[Dissipation]``
     - ``p_HB``
     - If ``HB_hyper=true``, sets the exponent for the H-B model,
       where 2 corresponds to the fourth power of k.
     - **2**
   * - ``[Dissipation]``
     - ``closure_model``
     - Closure model to use. For options, see :ref:`closures`.
     - **"none"**
   * - ``[Dissipation]``
     - ``smith_par_q``
     - A parameter for ``closure_model = "smith_par"``: the number of highest Hermite moments used in the closure. Must satisfy ``1 <= smith_par_q <= nhermite``; otherwise the run stops. ``smith_par`` is not available when the Hermite moments are split over ranks; the run then stops with an error.
     - **3**
   * - ``[Dissipation]``
     - ``smith_perp_q``
     - A parameter for ``closure_model = "smith_perp"``: the number of highest Laguerre moments used in the closure. Must satisfy ``1 <= smith_perp_q <= nlaguerre``, and coefficients must exist for the (``nlaguerre``, ``smith_perp_q``) pair; otherwise the run stops.
     - **3**


.. _restart_group:

Restart
+++++++

The ``[Restart]`` group controls reading and writing of data for restarting (continuing) from previous runs. **Warning**: restart capability is currently limited. See this `issue <https://bitbucket.org/gyrokinetics/gx/issues/1/append-on-restart-instead-of-overwrite.>`_.

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Restart]``
     - ``restart``
     - Set to true to continue the simulation from a previous run. The simulation will be initialized to the previous state by reading data from the file specified by ``restart_from_file``.
     - **false**
   * - ``[Restart]``
     - ``save_for_restart``
     - Set to true to write information needed for a future restart. File is written every ``nsave`` timesteps.
     - **true**
   * - ``[Restart]``
     - ``restart_to_file``
     - Filename to write data needed for restarting the present run. Each write goes to a ``.partial`` file next to the file it replaces, and is renamed onto that file only when it is complete and on disk, so a crash or an error during the write keeps the previous restart file. If ``restart_to_file`` is a symbolic link, the link is kept and its target is written, also when the target does not exist yet; the ``.partial`` file then sits next to the target. The directory of the file written (the link's target, for a link) must therefore be writable. The path is resolved on rank 0 and broadcast to all ranks.
     - **"[input_stem].restart.nc"**
   * - ``[Restart]``
     - ``restart_from_file``
     - Filename for a file written from a previous run, to be read and used to continue (restart) the previous run.
     - **"[input_stem].restart.nc"**
   * - ``[Restart]``
     - ``nsave``
     - Restart data will be written every ``nsave`` steps.
     - max(1, :math:`\texttt{nstep}`/10)
   * - ``[Restart]``
     - ``scale``
     - Multiply all variables in the restart data by a factor of ``scale``. 
     - **1.0**

GX checks the distribution function for non-finite values (NaN or Inf) every ``nwrite`` steps, before each restart write and at the end of the run. If it finds any, the run stops, exits with status 1 and does not write a restart file, so the last good restart file is kept. If the ExB shear per remap call reaches one :math:`k_x` cell (see ``ExBshear``), the run stops before that step, exits with status 2 and likewise does not write a restart file. In a Trinity coupling both statuses return NaN fluxes.

Diagnostics
+++++++++++

The ``[Diagnostics]`` group controls the diagnostic quantities that are computed and written to the NetCDF output file. For more details about diagnostic quantities and options, see :ref:`diag`.

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Diagnostics]``
     - nwrite
     - Write diagnostics every ``nwrite`` timesteps: at steps 1, 1 + ``nwrite``, 1 + 2 ``nwrite``, ..., and at the end (``t_max``). ``nwrite = 1`` writes every step. This also sets how often GX checks the solution for non-finite values (see :ref:`Restart <restart_group>`).
       Must be an integer >= 1; otherwise the run stops with "Error: nwrite = N is invalid; it must be an integer >= 1."
     - **1000**
   * - ``[Diagnostics]``
     - nwrite_big
     - Write the large arrays (``moments``, ``fields``) every ``nwrite_big`` timesteps, on the same pattern as ``nwrite``. Must be an integer >= 1; otherwise the run stops with "Error: nwrite_big = N is invalid; it must be an integer >= 1."
     - 100 ``nwrite``
   * - ``[Diagnostics]``
     - omega
     - Write instantaneous estimates of the complex frequency for each Fourier component of the electrostatic potential.
     - **false**
   * - ``[Diagnostics]``
     - free_energy
     - Write the total free energy (integrated over the phase-space domain and summed over species) as a function of time. 
     - **true**
   * - ``[Diagnostics]``
     - fluxes
     - Write the turbulent fluxes for each species. 
     - **false**
   * - ``[Diagnostics]``
     - fixed_amplitude
     - Periodically rescale amplitude of phi to avoid overflow. Only for linear calculations.
     - **false**
   * - ``[Diagnostics]``
     - all_zonal_scalars
     - Write quantities such as the RMS value of the zonal component of the ExB velocity as function of time.
       This is a shortcut for turning on all such writes, instead of specifying them individually (below).
     - **false**
   * - ``[Diagnostics]``
     - avg_zvE
     - Write the RMS value of the zonal component of ExB velocity as a function time.
     - **false**
   * - ``[Diagnostics]``
     - avg_zkvE
     - Write the RMS value of the zonal component of the shear of the ExB velocity as a function time.
     - **false**
   * - ``[Diagnostics]``
     - avg_zkden
     - Write the RMS value of the zonal component of the guiding center
       radial density gradient as a function of time.
     - **false**
   * - ``[Diagnostics]``
     - avg_zkUpar
     - Write the RMS value of the zonal component of the guiding center
       parallel velocity as a function of time.
     - **false**
   * - ``[Diagnostics]``
     - avg_zkTpar
     - Write the RMS value of the zonal component of the guiding center
       parallel temperature as a function of time.
     - **false**
   * - ``[Diagnostics]``
     - avg_zkTperp
     - Write the RMS value of the zonal component of the guiding center
       perpendicular temperature as a function of time.
     - **false**
   * - ``[Diagnostics]``
     - avg_zkqpar
     - Write the RMS value of the zonal component of the guiding center
       parallel-parallel heat flux as a function of time.
     - **false**
   * - ``[Diagnostics]``
     - all_zonal
     - Write quantities such as the zonal component of the ExB velocity as function of *x* and time.
       This is a shortcut for turning on all such writes, instead of specifying them individually (below).
     - **false**
   * - ``[Diagnostics]``
     - vE
     - Write the zonal component of ExB velocity as a function of *x* and time.
     - **false**
   * - ``[Diagnostics]``
     - kvE
     - Write the zonal component of the shear of the ExB velocity as a function of *x* and time.
     - **false**
   * - ``[Diagnostics]``
     - kden
     - Write the zonal component of the radial gradient of the guiding center
       density as a function of *x* and time.
     - **false**
   * - ``[Diagnostics]``
     - kUpar
     - Write the zonal component of the radial gradient of the guiding center
       parallel velocity as a function of *x* and time.
     - **false**
   * - ``[Diagnostics]``
     - kTpar
     - Write the zonal component of the radial gradient of the guiding center
       parallel temperature as a function of *x* and time.
     - **false**
   * - ``[Diagnostics]``
     - kTperp
     - Write the zonal component of the radial gradient of the guiding center
       perpendicular temperature as a function of *x* and time.
     - **false**
   * - ``[Diagnostics]``
     - kqpar
     - Write the zonal component of the radial gradient of the guiding center
       parallel-parallel heat flux as a function of *x* and time.
     - **false**
   * - ``[Diagnostics]``
     - all_non_zonal
     - Write quantities such as the non-zonal *y*-component of the ExB velocity as function of *x* and time.
       This is a shortcut for turning on all such writes, instead of specifying them individually (below).
     - **false**
   * - ``[Diagnostics]``
     - xyvEx
     - Write the *x*-component of the ExB velocity as a function of *x*, *y*, and time.
     - **false**
   * - ``[Diagnostics]``
     - xyvEy
     - Write the non-zonal *y*-component of the ExB velocity as a function of *x*, *y*, and time.
     - **false**
   * - ``[Diagnostics]``
     - xykvE
     - Write the non-zonal part of the shear of the *y*-component of the ExB velocity as a function of *x* and time.
     - **false**
   * - ``[Diagnostics]``
     - xyden
     - Write the non-zonal component of the guiding center density as a function of *x* and time.       
     - **false**
   * - ``[Diagnostics]``
     - xyUpar
     - Write the non-zonal component of the guiding center parallel velocity as a function of *x* and time.
     - **false**
   * - ``[Diagnostics]``
     - xyTpar
     - Write the non-zonal component of the guiding center parallel temperature as a function of *x* and time.
     - **false**
   * - ``[Diagnostics]``
     - xyTperp
     - Write the non-zonal component of the guiding center perpendicular temperature as a function of *x* and time.
     - **false**
   * - ``[Diagnostics]``
     - xyqpar
     - Write the non-zonal component of the guiding center parallel-parallel heat flux as a function of *x* and time.
     - **false**

The ``[Expert]`` group controls parameters reserved for expert users.

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Expert]``
     - i_share
     - Number of (kx, ky, z) points per thread block of the linear solver's main kernel. 0 chooses it automatically,
       with the split of the kernel's Hermite loop across threads, for the GPU at run time; negative values are
       rejected. Results do not depend on it. The output file records the requested value; the launch shape used is
       printed in the log.
     - **0**
   * - ``[Expert]``
     - nreal 
     - Enforce the reality condition every ``nreal`` timesteps. 
     - **1**
   * - ``[Expert]``
     - dealias_kz
     - If true, dealias in :math:`k_z`. Only available for ``boundary="periodic"``.
     - **false**
   * - ``[Expert]``
     - local_limit
     - If true, run calculation in local limit, where :math:`k_z` is a scalar parameter given by :math:`k_z = 1.0/\texttt{zp}`.
     - **false**
   * - ``[Expert]``
     - init_single
     - Only initialize a single Fourier mode if true
     - **false**
   * - ``[Expert]``
     - ikx_single
     - Index of the kx mode to be initialized if ``init_single`` is true
     - **0**
   * - ``[Expert]``
     - iky_single
     - Index of the ky mode to be initialized if ``init_single`` is true
     - **1**
   * - ``[Expert]``
     - phi_ext
     - Value of phi to use for a Rosenbluth-Hinton test
     - **0.0**
   * - ``[Expert]``
     - source
     - Used to specify various kinds of tests
     - **"default"**

Forcing
+++++++

Add forcing with the ``[Forcing]`` group. Not generally implemented. 

.. list-table::
   :widths: 20 20 50 10
   :width: 100
   :header-rows: 1

   * - Group
     - Variable
     - Description
     - Default
   * - ``[Forcing]``
     - forcing_type
     - Picks among the forcing options
     - **"Kz"**
   * - ``[Forcing]``
     - stir_field
     - Determines which moment of the GK equation is forced: one of ``"density"``, ``"upar"``, ``"tpar"``, ``"tperp"``, ``"qpar"``, ``"qperp"``, ``"ppar"`` or ``"pperp"``. Any other value stops the run with an error.
     - **"density"**
   * - ``[Forcing]``
     - forcing_amp
     - Amplitude of the forcing
     - **1.0**
   * - ``[Forcing]``
     - forcing_index
     - Index of the forcing
     - **1**
   * - ``[Forcing]``
     - no_fields
     - Turn off the field terms in the GK equation if this is true
     - **false**
