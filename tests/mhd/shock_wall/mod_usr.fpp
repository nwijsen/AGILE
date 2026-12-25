#:mute
#:include "mod_gpu_directives.fpp"
#:endmute

!> Planar MHD shock made by an inflow that reflects off a wall.
!>
!> Upstream plasma enters at x = xprobmin1 (a 'special' boundary) and hits a
!> perfectly conducting wall at x = xprobmax1; a fast shock runs back
!> upstream at speed u2, leaving the plasma at rest behind it (the
!> simulation frame is the downstream rest frame). The shock normal is x and
!> the upstream field lies in the x-y plane at angle theta_bn to it.
!>
!> The shock is given by its Alfven Mach number in the upstream frame,
!> mach_a, so that a sweep in theta_bn keeps its strength. solve_rh finds
!> the fast-shock solution of the oblique Rankine-Hugoniot relations in the
!> normal incidence frame (upstream (u1,0,0), downstream (u2,vy2,0)); in the
!> downstream rest frame the inflow is (vin,-vy2,0), vin = u1 - u2.
!>
!> The run starts from that solution (init_mode = 'shock'): the plasma at
!> rest from the wall to x_shock0, the inflow beyond, the jump smoothed over
!> shock_width = 0.75 cells. init_mode = 'inflow' fills the domain with the
!> inflow and lets the shock form at the wall, which leaves a 5% density dip
!> at the wall (wall heating) and a larger slow wave.
!>
!> The wall is 'asymm' for the three momenta and 'symm' for the rest:
!> no-slip (v = 0, hence E = 0), the field free to pass. In one dimension
!> this mirror (x -> -x, v -> -v, B -> B) is an exact symmetry of ideal MHD,
!> so the solution is the single fast shock; a free-slip wall would split a
!> slow shock off it in an oblique case.
!>
!> Units: the upstream plasma defines them (unit_numberdensity = n_up,
!> unit_temperature = t_up), so rho1 = p1 = 1 and the upstream beta is
!> 2/B1**2. The defaults are the solar wind at 1 AU.
!>
!> Waves: the inflow can carry linear eigenmodes of the upstream plasma
!> (wave_mode = 'fast', 'alfven', 'slow' or 'entropy'),
!> dq = wave_dq cos(k.x - omega t + phi0), k = 2 pi wave_k, from the
!> closed-form MHD eigenvectors, checked against the linearised equations
!> (set_waves). A wave vector along the shock ripples it. By default a wave
!> fills the upstream at t = 0; wave_front starts a train instead, moving at
!> the group velocity. Up to nwave_max waves add up: the wave_* parameters
!> take one value per wave, wave_k three. shock_waves.py gives the linear
!> response of the shock and plot_waves.py compares a run with it.
!>
!> ripple_amp and ripple_k displace the shock at t = 0 to x_shock0 +
!> ripple_amp cos(2 pi ripple_k y): without a wave, a free ripple. The field
!> bends with it, so that div B = 0 (ripple_field). front_dt > 0 writes the
!> Fourier components of the plasma in a window that moves with the front to
!> <base_filename>_front.dat (front_sample).
!>
!> With check_rh (the default), check_shock compares the solution at
!> time_max with the exact one: the shock position and the averages of the
!> primitive variables over the middle half of the downstream and upstream
!> regions, to rh_tol, and stops the run (so the test fails) if any is off.
!> With waves, check_wave compares the shape of the upstream perturbation
!> with their eigenvectors instead, to wave_tol, and the amplitude of each.
!> write_profile = T writes the primitive variables along x at time_max.
module mod_usr
  use mod_agile
  use mod_physics

  implicit none

  ! .. &usr_list ..
  !> upstream hydrogen number density (cm^-3)
  double precision :: n_up = 5.0d0
  !> upstream temperature (K)
  double precision :: t_up = 1.0d5
  !> upstream field strength (nT)
  double precision :: b_up = 5.0d0
  !> unit of length (km)
  double precision :: l_unit = 1.0d4
  !> angle between the upstream field and the shock normal (degrees)
  double precision :: theta_bn = 45.0d0
  !> Alfven Mach number of the shock in the upstream rest frame
  double precision :: mach_a = 3.0d0
  !> 'shock': start from the exact solution, downstream at rest between
  !> x_shock0 and the wall, inflow beyond. 'inflow': start with the inflow
  !> everywhere and let the shock form at the wall (wall heating included)
  character(len=20) :: init_mode = 'shock'
  !> initial shock position for init_mode = 'shock' (code units); the
  !> default, any value outside the domain, puts it 1/8 of the domain
  !> length from the wall
  double precision :: x_shock0 = -1.0d30
  !> init_mode = 'shock': the primitive variables go from upstream to
  !> downstream over a tanh of this width, in cells of the finest level
  !> (0: a step). 0.75 leaves the smallest start-up error, see initonegrid_usr
  double precision :: shock_width = 0.75d0
  !> compare the solution at time_max with the Rankine-Hugoniot solution
  logical :: check_rh = .true.
  !> relative tolerance of that comparison
  double precision :: rh_tol = 1.0d-2
  !> at time_max, also write the profile along x to a text file
  logical :: write_profile = .false.
  !> most waves the inflow can carry at once
  integer, parameter :: nwave_max = 8
  !> the waves the inflow carries: 'none', 'fast', 'alfven', 'slow', 'entropy'.
  !> This and the next six hold one value per wave
  character(len=20) :: wave_mode(nwave_max) = 'none'
  !> the amplitude: |dv| over the phase speed for fast, Alfven and slow
  !> waves (the wave's Mach number), drho/rho1 for the entropy mode
  double precision :: wave_amp(nwave_max) = 1.0d-2
  !> wave vector / 2 pi (wavelengths per unit length) along x, y, z, by
  !> default (4, 0, 0); along y and z a whole number of wavelengths must fit
  !> in the periodic domain
  double precision :: wave_k(3,nwave_max)
  !> +1: the phase moves along +k relative to the upstream plasma, -1:
  !> along -k. Either way the super-fast inflow carries it into the shock
  integer :: wave_dir(nwave_max) = 1
  !> phase at x = 0, t = 0 (degrees)
  double precision :: wave_phase(nwave_max) = 0.0d0
  !> x of the front of the wave train at t = 0, from where it moves with the
  !> group velocity; the default fills the whole upstream region
  double precision :: wave_front(nwave_max) = 1.0d30
  !> width of the front (code units); 0 means one wavelength
  double precision :: wave_width(nwave_max) = 0.0d0
  !> check_wave: largest departure of the upstream perturbation at time_max
  !> from the shape of the eigenvectors, in units of the largest wave_amp
  double precision :: wave_tol = 2.0d-2
  !> amplitude of the initial displacement of the shock along x (code units)
  double precision :: ripple_amp = 0.0d0
  !> its wave number along y over 2 pi: a whole number of wavelengths must
  !> fit in the periodic domain
  double precision :: ripple_k = 0.0d0
  !> time between two records of <base_filename>_front.dat (0: none)
  double precision :: front_dt = 0.0d0
  !> how far behind the front the records reach (code units)
  double precision :: front_length = 0.6d0

  ! .. derived, code units, wall (= downstream rest) frame ..
  !> upstream state: density, pressure, field; the inflow velocity is
  !> (vin,-vy2,0)
  double precision :: rho1, p1, vin, vy2, bx, by1
  ${GPU_DECLARE_CREATE('rho1, p1, vin, vy2, bx, by1')}$
  !> downstream state, at rest. vy2 is also its tangential velocity in the
  !> normal incidence frame
  double precision :: rho2, p2, by2
  !> normal speeds in the shock frame; the shock moves at -u2 in the wall frame
  double precision :: u1, u2
  !> where the shock is at t = 0
  double precision :: x_start
  !> cell size on the finest level along x
  double precision :: dx_finest
  !> upstream fast speed along the shock normal
  double precision :: cf1

  ! .. the incident waves, each dq = wave_dq cos(wave_kvec.x - wave_omega t +
  ! wave_phi0) times 0.5 (1 - tanh((x - wave_x0 - wave_vgx t)/wave_w)) ..
  !> how many there are
  integer :: nwaves = 0
  !> primitive amplitude (rho, v1, v2, v3, p, b1, b2, b3)
  double precision :: wave_dq(8,nwave_max) = 0.0d0
  !> wave vector, frequency in the wall frame, phase at the origin
  double precision :: wave_kvec(3,nwave_max) = 0.0d0
  double precision :: wave_omega(nwave_max) = 0.0d0, wave_phi0(nwave_max) = 0.0d0
  !> front at t = 0, its speed (group velocity along x) and width
  double precision :: wave_x0(nwave_max) = 1.0d30, wave_vgx(nwave_max) = 0.0d0
  double precision :: wave_w(nwave_max) = 1.0d0
  ${GPU_DECLARE_CREATE('nwaves, wave_dq, wave_kvec, wave_omega, wave_phi0, wave_x0, wave_vgx, wave_w')}$

  !> the Fourier components of the front's record: how many, and their
  !> (k_y, k_z) (set_front_modes)
  integer :: nfront = 0
  double precision :: front_k(2,nwave_max*(nwave_max+1)) = 0.0d0

contains

  subroutine usr_init()
    use mod_comm_lib, only: mpistop
    integer :: n

    call params_read_user(par_files)

    select case (trim(init_mode))
    case ('inflow', 'shock')
    case default
       call mpistop("&usr_list init_mode must be 'inflow' or 'shock'")
    end select
    do n = 1, nwave_max
       select case (trim(wave_mode(n)))
       case ('none')
       case ('fast', 'alfven', 'slow', 'entropy')
          if (n > nwaves + 1) call mpistop("&usr_list wave_mode: 'none' &
             &before another wave")
          nwaves = n
       case default
          call mpistop("&usr_list wave_mode must be 'none', 'fast', 'alfven', &
             &'slow' or 'entropy'")
       end select
    end do

    ! The upstream plasma sets the units, so rho1 = p1 = 1. phys_activate
    ! derives the rest (unit_velocity, unit_magneticfield, ...) from these.
    unit_numberdensity = n_up
    unit_temperature   = t_up
    unit_length        = l_unit*1.0d5

    usr_set_parameters => set_shock_parameters
    usr_init_one_grid  => initonegrid_usr
    if (nwaves > 1) usr_init_one_grid => initonegrid_waves
    usr_special_bc     => specialbound_usr
    if (check_rh .or. write_profile .or. front_dt > 0.0d0) &
       usr_process_global => check_and_record

    call phys_activate()
    call fix_units()

  end subroutine usr_init

  !> phys_units derives the other units from unit_numberdensity and
  !> unit_temperature only when unit_numberdensity /= 1 (and
  !> unit_temperature /= 1): n_up = 1 cm^-3 would leave unit_pressure = 1
  !> and an upstream beta off by orders of magnitude. In that case set them
  !> here, with the formulas phys_units uses otherwise; in every other case
  !> this changes nothing.
  subroutine fix_units()
    double precision :: a, b, pres

    a = 1.0d0 + 4.0d0*He_abundance
    b = 1.0d0 + H_ion_fr + He_abundance*(He_ion_fr*(He_ion_fr2 + 1.0d0) + 1.0d0)
    pres = b*unit_numberdensity*kB_cgs*unit_temperature
    if (abs(unit_pressure - pres) <= 1.0d-12*pres) return

    unit_density       = a*mp_cgs*unit_numberdensity
    unit_pressure      = pres
    unit_velocity      = sqrt(unit_pressure/unit_density)
    unit_time          = unit_length/unit_velocity
    unit_mass          = unit_density*unit_length**3
    unit_magneticfield = sqrt(4.0d0*dpi*unit_pressure)
    ${GPU_UPDATE_DEVICE('unit_density, unit_pressure, unit_velocity, unit_time, unit_mass, unit_magneticfield')}$

  end subroutine fix_units

  !> Read the &usr_list namelist from every par file given on the command
  !> line. par_files is filled by read_arguments, which runs before usr_init.
  subroutine params_read_user(files)
    use mod_global_parameters, only: unitpar
    character(len=*), dimension(:), intent(in) :: files
    integer :: n
    namelist /usr_list/ n_up, t_up, b_up, l_unit, theta_bn, mach_a, &
       init_mode, x_shock0, shock_width, check_rh, rh_tol, write_profile, &
       wave_mode, wave_amp, wave_k, wave_dir, wave_phase, wave_front, &
       wave_width, wave_tol, ripple_amp, ripple_k, front_dt, front_length

    wave_k      = 0.0d0
    wave_k(1,:) = 4.0d0
    do n = 1, size(files)
       open(unitpar, file=trim(files(n)), status='old')
       read(unitpar, usr_list, end=111)
111    close(unitpar)
    end do

  end subroutine params_read_user

  !> Upstream and downstream states from the shock parameters. Runs after
  !> read_par_files, so mhd_gamma and the domain are known.
  subroutine set_shock_parameters()
    use mod_comm_lib, only: mpistop
    double precision :: bmag, theta, cs1, va1, ca, r

    if (ndir /= 3) call mpistop('shock_wall needs ndir = 3')

    rho1  = n_up/unit_numberdensity
    p1    = (n_up/unit_numberdensity)*(t_up/unit_temperature)
    bmag  = b_up*1.0d-5/unit_magneticfield
    theta = theta_bn*dpi/180.0d0
    bx    = bmag*cos(theta)
    by1   = bmag*sin(theta)
    ! exactly parallel or perpendicular, without round-off in the other component
    if (abs(cos(theta)) < 1.0d-12) bx  = 0.0d0
    if (abs(sin(theta)) < 1.0d-12) by1 = 0.0d0

    ! fast magnetosonic speed along the normal
    cs1 = sqrt(mhd_gamma*p1/rho1)
    va1 = bmag/sqrt(rho1)
    ca  = cs1**2 + va1**2
    cf1 = sqrt(0.5d0*(ca + sqrt(ca**2 - 4.0d0*cs1**2*bx**2/rho1)))

    u1 = mach_a*va1
    if (u1 <= cf1*(1.0d0 + 1.0d-6)) then
       if (mype == 0) write(unitterm,'(a,es12.4,a,es12.4)') &
          ' shock_wall: shock speed u1 =', u1, ' is below the fast speed', cf1
       call mpistop('shock_wall: mach_a too low for a fast shock at this theta_bn')
    end if

    call solve_rh(mhd_gamma, rho1, p1, bx, by1, u1, r, u2, by2, vy2, p2)
    rho2 = r*rho1
    vin  = u1 - u2

    if (trim(init_mode) == 'shock') then
       if (x_shock0 <= xprobmin1 .or. x_shock0 >= xprobmax1) then
          x_start = xprobmax1 - 0.125d0*(xprobmax1 - xprobmin1)
       else
          x_start = x_shock0
       end if
    else
       x_start = xprobmax1
    end if

    dx_finest = (xprobmax1 - xprobmin1)/dble(domain_nx1*2**(refine_max_level-1))

    if (abs(ripple_amp) > 0.0d0) then
       if (trim(init_mode) /= 'shock' .or. shock_width <= 0.0d0 .or. &
          ripple_k <= 0.0d0 .or. nwaves > 0) &
          call mpistop("shock_wall: ripple_amp needs init_mode = 'shock', &
          &shock_width > 0, ripple_k > 0 and wave_mode = 'none'")
       if (abs(ripple_k*(xprobmax2 - xprobmin2) &
          - anint(ripple_k*(xprobmax2 - xprobmin2))) > 1.0d-8) &
          call mpistop('shock_wall: ripple_k must fit whole wavelengths in y')
    end if
    if (front_dt > 0.0d0) then
       if (refine_max_level > 1) &
          call mpistop('shock_wall: front_dt needs refine_max_level = 1')
       call set_front_modes()
       if (nfront == 0) call mpistop('shock_wall: front_dt needs ripple_k or &
          &a wave with wave_k(2:3)')
    end if

    if (mype == 0) call print_shock(bmag, cs1, va1, r)
    call set_waves()

    ${GPU_UPDATE_DEVICE('rho1, p1, vin, vy2, bx, by1')}$
    ${GPU_UPDATE_DEVICE('nwaves, wave_dq, wave_kvec, wave_omega, wave_phi0, wave_x0, wave_vgx, wave_w')}$

  end subroutine set_shock_parameters

  !> Fast-shock solution of the ideal MHD Rankine-Hugoniot relations, in the
  !> normal incidence frame: upstream velocity (u1,0,0) and field (bx,by1,0).
  !> For a trial compression ratio r, the jumps in mass flux, tangential
  !> momentum flux and tangential electric field give u2, by2 and vy2 in
  !> closed form, and the normal momentum flux gives p2; the energy flux is
  !> left as the residual. Its root above the trivial r = 1 and below both
  !> the strong-shock limit and the switch to intermediate shocks
  !> (r = u1**2/v_Ax**2, where by2 would change sign) is the fast shock.
  subroutine solve_rh(gam, rho1, p1, bx, by1, u1, r, u2, by2, vy2, p2)
    use mod_comm_lib, only: mpistop
    double precision, intent(in)  :: gam, rho1, p1, bx, by1, u1
    double precision, intent(out) :: r, u2, by2, vy2, p2
    ! .. local ..
    integer, parameter :: nscan = 4000, nbisect = 200
    double precision   :: rmax, ra, rb, fa, fb, rc, fc, f
    integer            :: i
    logical            :: found

    rmax = (gam + 1.0d0)/(gam - 1.0d0)
    if (bx /= 0.0d0) rmax = min(rmax, u1**2*rho1/bx**2)

    ! the first sign change above r = 1 brackets the fast shock
    found = .false.
    ra = 1.0d0 + 1.0d-7*(rmax - 1.0d0)
    call rh_jump(ra, fa)
    do i = 1, nscan
       rb = 1.0d0 + (rmax - 1.0d0)*(1.0d-7 + (1.0d0 - 2.0d-7)*dble(i)/dble(nscan))
       call rh_jump(rb, fb)
       if (sign(1.0d0, fa) /= sign(1.0d0, fb)) then
          found = .true.
          exit
       end if
       ra = rb
       fa = fb
    end do
    if (.not. found) call mpistop('shock_wall: no fast-shock solution of the &
       &Rankine-Hugoniot relations')

    do i = 1, nbisect
       rc = 0.5d0*(ra + rb)
       call rh_jump(rc, fc)
       if (sign(1.0d0, fc) == sign(1.0d0, fa)) then
          ra = rc
          fa = fc
       else
          rb = rc
       end if
    end do
    r = 0.5d0*(ra + rb)
    call rh_jump(r, f)

  contains

    !> Downstream state and energy-flux residual for compression ratio rr
    subroutine rh_jump(rr, res)
      double precision, intent(in)  :: rr
      double precision, intent(out) :: res
      double precision :: mflux, fe1, fe2

      mflux = rho1*u1
      u2    = u1/rr
      by2   = by1*rr*(u1**2 - bx**2/rho1)/(u1**2 - rr*bx**2/rho1)
      vy2   = bx*(by2 - by1)/mflux
      p2    = p1 + mflux*(u1 - u2) + 0.5d0*(by1**2 - by2**2)
      fe1   = u1*(0.5d0*rho1*u1**2 + gam/(gam - 1.0d0)*p1 + by1**2)
      fe2   = u2*(0.5d0*rr*rho1*(u2**2 + vy2**2) + gam/(gam - 1.0d0)*p2 &
              + by2**2) - bx*vy2*by2
      res   = fe2 - fe1

    end subroutine rh_jump

  end subroutine solve_rh

  !> Summary of the shock, in code and physical units
  subroutine print_shock(bmag, cs1, va1, r)
    double precision, intent(in) :: bmag, cs1, va1, r
    double precision :: vkms
    character(len=*), parameter :: f1 = '(2x,a32,es14.6)'
    character(len=*), parameter :: f2 = '(2x,a32,es14.6,a,f10.3,a)'

    vkms = unit_velocity*1.0d-5

    write(unitterm,'(a)') ' ---------------- shock_wall: MHD shock against a wall ----------------'
    write(unitterm,f1) 'upstream n (cm^-3)', n_up
    write(unitterm,f1) 'upstream T (K)', t_up
    write(unitterm,f1) 'upstream |B| (nT)', b_up
    write(unitterm,f1) 'unit of length (km)', l_unit
    write(unitterm,f1) 'unit of time (s)', unit_time
    write(unitterm,f1) 'unit of velocity (km/s)', vkms
    write(unitterm,f1) 'theta_Bn (deg)', theta_bn
    write(unitterm,f1) 'plasma beta', 2.0d0*p1/bmag**2
    write(unitterm,f2) 'sound speed', cs1, ' (', cs1*vkms, ' km/s)'
    write(unitterm,f2) 'Alfven speed', va1, ' (', va1*vkms, ' km/s)'
    write(unitterm,f2) 'fast speed along the normal', cf1, ' (', cf1*vkms, ' km/s)'
    write(unitterm,f1) 'Alfven Mach number', u1/va1
    write(unitterm,f1) 'fast Mach number', u1/cf1
    write(unitterm,f1) 'sonic Mach number', u1/cs1
    write(unitterm,f1) 'compression ratio rho2/rho1', r
    write(unitterm,f1) 'p2/p1', p2/p1
    write(unitterm,f1) 'T2/T1', (p2/rho2)/(p1/rho1)
    write(unitterm,f1) 'B2/B1', sqrt(bx**2 + by2**2)/bmag
    write(unitterm,f1) 'theta_Bn downstream (deg)', atan2(abs(by2), abs(bx))*180.0d0/dpi
    write(unitterm,f2) 'inflow v_x (wall frame)', vin, ' (', vin*vkms, ' km/s)'
    write(unitterm,f2) 'inflow v_y (wall frame)', -vy2, ' (', -vy2*vkms, ' km/s)'
    write(unitterm,f2) 'shock speed (wall frame, -x)', u2, ' (', u2*vkms, ' km/s)'
    write(unitterm,f1) 'shock starts at x', x_start
    if (abs(ripple_amp) > 0.0d0) then
       write(unitterm,f1) 'displaced by, amplitude', ripple_amp
       write(unitterm,f1) 'the same in cells', ripple_amp/dx_finest
       write(unitterm,f1) 'the same times k_y', 2.0d0*dpi*ripple_k*ripple_amp
    end if
    write(unitterm,'(a)') ' ----------------------------------------------------------------------'

  end subroutine print_shock

  !> The waves the inflow carries: each a linear eigenmode of the upstream
  !> plasma, dq = wave_dq cos(k.x - wave_omega t + wave_phi0) in the wall
  !> frame, times the envelope of its front. The eigenvectors are checked
  !> against the linearised equations, so the inflow is an exact linear wave
  !> for any k.
  subroutine set_waves()
    use mod_comm_lib, only: mpistop
    double precision :: kv(3), kmag, c, cp, cm, dq(8), dqx(8), ub(3), dk(3), lt, res
    integer          :: idir, n

    do n = 1, nwaves
       if (abs(wave_dir(n)) /= 1) call mpistop('shock_wall: wave_dir must be 1 or -1')
       ! the y and z extents must hold whole wavelengths: they are periodic
       do idir = 2, 3
          if (idir == 2) lt = xprobmax2 - xprobmin2
          if (idir == 3) lt = xprobmax3 - xprobmin3
          if (abs(wave_k(idir,n)*lt - anint(wave_k(idir,n)*lt)) > 1.0d-6) then
             if (mype == 0) write(unitterm,'(2(a,i0),a,es12.4)') ' shock_wall: &
                &wave ', n, ': wave_k(', idir, ') times the domain size is ', &
                wave_k(idir,n)*lt
             call mpistop('shock_wall: wave_k(2:3) must fit whole wavelengths &
                &in the periodic y and z extent')
          end if
       end do
       kv   = 2.0d0*dpi*wave_k(:,n)
       kmag = norm2(kv)
       if (kmag == 0.0d0) call mpistop('shock_wall: wave_k is zero')

       call upstream_eigenmode(wave_mode(n), kv, wave_dir(n), c, dq)
       if (all(dq == 0.0d0)) call mpistop('shock_wall: this wave_mode does not &
          &propagate along wave_k (Alfven and slow waves need k.B /= 0)')
       res = eigen_residual(kv, wave_dir(n)*c, dq)
       if (.not. res <= 1.0d-10) then
          if (mype == 0) write(unitterm,'(a,es10.2)') ' shock_wall: eigenvector &
             &residual', res
          call mpistop('shock_wall: the wave is not an eigenmode of the upstream &
             &plasma')
       end if
       wave_kvec(:,n) = kv
       wave_dq(:,n)   = wave_amp(n)*dq
       ub = [vin, -vy2, 0.0d0]
       wave_omega(n) = dot_product(kv, ub) + wave_dir(n)*c*kmag

       ! group velocity along x, d omega/d k_x: the speed of the front
       dk = [1.0d-5*kmag, 0.0d0, 0.0d0]
       call upstream_eigenmode(wave_mode(n), kv + dk, wave_dir(n), cp, dqx)
       call upstream_eigenmode(wave_mode(n), kv - dk, wave_dir(n), cm, dqx)
       wave_vgx(n) = vin + wave_dir(n)*(cp*norm2(kv + dk) &
          - cm*norm2(kv - dk))/(2.0d0*dk(1))

       wave_phi0(n) = wave_phase(n)*dpi/180.0d0
       wave_x0(n)   = wave_front(n)
       wave_w(n)    = wave_width(n)
       if (wave_w(n) <= 0.0d0) wave_w(n) = 2.0d0*dpi/kmag

       if (mype == 0) call print_wave(n, c)
    end do

  end subroutine set_waves

  !> Phase speed c >= 0 (plasma frame) and eigenvector dq = (drho, dv, dp,
  !> dB) of the upstream mode `mode` with wave vector kv, its phase
  !> moving along s*kv (s = +-1). The closed-form eigenvectors of Roe &
  !> Balsara (1996) in the frame of n = k/|k|, the field's part normal to it
  !> (e_t) and their cross product (e_g): fast and slow waves mix the
  !> compressive and the e_t parts through alpha_f and alpha_s, the Alfven
  !> wave is along e_g. Normalised to |dv| = c, or drho = rho1 for the
  !> entropy mode. c = 0 (with dq = 0) if the mode does not propagate along
  !> k, e.g. Alfven and slow waves with k normal to B.
  subroutine upstream_eigenmode(mode, kv, s, c, dq)
    character(len=*), intent(in)  :: mode
    double precision, intent(in)  :: kv(3)
    integer, intent(in)           :: s
    double precision, intent(out) :: c, dq(8)
    ! .. local ..
    double precision :: nv(3), b0(3), bt(3), et(3), eg(3), bn, a2, ca2, can2
    double precision :: d, cf2, cs2, af, as, sg, sr, vnorm

    nv  = kv/norm2(kv)
    b0  = [bx, by1, 0.0d0]
    bn  = dot_product(b0, nv)
    bt  = b0 - bn*nv
    if (norm2(bt) > 1.0d-12*max(norm2(b0), tiny(1.0d0))) then
       et = bt/norm2(bt)
    else
       ! k along B: the transverse polarisation is free; take the part of y
       ! normal to k (of z if k is along y)
       et = [0.0d0, 1.0d0, 0.0d0] - nv(2)*nv
       if (norm2(et) < 1.0d-6) et = [0.0d0, 0.0d0, 1.0d0] - nv(3)*nv
       et = et/norm2(et)
    end if
    eg = [nv(2)*et(3) - nv(3)*et(2), nv(3)*et(1) - nv(1)*et(3), &
          nv(1)*et(2) - nv(2)*et(1)]

    a2   = mhd_gamma*p1/rho1
    ca2  = dot_product(b0, b0)/rho1
    can2 = bn**2/rho1
    d    = sqrt(max((a2 + ca2)**2 - 4.0d0*a2*can2, 0.0d0))
    cf2  = 0.5d0*(a2 + ca2 + d)
    cs2  = max(0.5d0*(a2 + ca2 - d), 0.0d0)
    if (cf2 - cs2 > 1.0d-12*cf2) then
       af = sqrt(max(a2 - cs2, 0.0d0)/(cf2 - cs2))
       as = sqrt(max(cf2 - a2, 0.0d0)/(cf2 - cs2))
    else
       af = 1.0d0
       as = 0.0d0
    end if
    sg = sign(1.0d0, bn)
    sr = sqrt(rho1)

    dq = 0.0d0
    select case (trim(mode))
    case ('fast')
       c = sqrt(cf2)
       dq(1)   = rho1*af
       dq(2:4) = s*(af*c*nv - as*sqrt(cs2)*sg*et)
       dq(5)   = rho1*a2*af
       dq(6:8) = as*sqrt(a2)*sr*et
    case ('slow')
       c = sqrt(cs2)
       dq(1)   = rho1*as
       dq(2:4) = s*(as*c*nv + af*sqrt(cf2)*sg*et)
       dq(5)   = rho1*a2*as
       dq(6:8) = -af*sqrt(a2)*sr*et
    case ('alfven')
       c = abs(bn)/sr
       dq(2:4) = -s*sg*eg
       dq(6:8) = sr*eg
    case default                      ! entropy
       c = 0.0d0
       dq(1) = rho1
       return
    end select

    vnorm = norm2(dq(2:4))
    if (c < 1.0d-8*sqrt(cf2) .or. vnorm == 0.0d0) then
       c  = 0.0d0
       dq = 0.0d0
    else
       dq = dq*(c/vnorm)
    end if

  end subroutine upstream_eigenmode

  !> Largest residual of the linearised ideal MHD equations for dq exp(i(k.x
  !> - om t)), om = c |k|, about the upstream plasma at rest (c: the phase
  !> speed along k in its frame), with everything in units of rho1, cf1 and
  !> |k|, relative to the size of dq in the same units. Includes k.dB = 0.
  double precision function eigen_residual(kv, c, dq) result(res)
    double precision, intent(in) :: kv(3), c, dq(8)
    ! .. local ..
    double precision :: b0(3), r(8), om, kdv, kb, bdb, kmag, size

    b0   = [bx, by1, 0.0d0]
    kmag = norm2(kv)
    om   = c*kmag
    kdv  = dot_product(kv, dq(2:4))
    kb   = dot_product(kv, b0)
    bdb  = dot_product(b0, dq(6:8))
    r(1)   = om*dq(1) - rho1*kdv
    r(2:4) = rho1*om*dq(2:4) - kv*(dq(5) + bdb) + kb*dq(6:8)
    r(5)   = om*dq(5) - mhd_gamma*p1*kdv
    r(6:8) = om*dq(6:8) + kb*dq(2:4) - b0*kdv
    res = max(abs(r(1))/rho1, maxval(abs(r(2:4)))/(rho1*cf1), &
       abs(r(5))/(rho1*cf1**2), maxval(abs(r(6:8)))/(sqrt(rho1)*cf1), &
       abs(dot_product(kv, dq(6:8)))/sqrt(rho1))/(kmag*cf1)
    size = max(abs(dq(1))/rho1, norm2(dq(2:4))/cf1, abs(dq(5))/(rho1*cf1**2), &
       norm2(dq(6:8))/(sqrt(rho1)*cf1))
    res = res/size

  end function eigen_residual

  !> Summary of the incident wave n, phase speed c
  subroutine print_wave(n, c)
    integer, intent(in)          :: n
    double precision, intent(in) :: c
    ! .. local ..
    double precision :: kmag, bmag, vkms
    character(len=*), parameter :: f1 = '(2x,a36,es14.6)'
    character(len=*), parameter :: f2 = '(2x,a36,es14.6,a,es12.4,a)'

    kmag = norm2(wave_kvec(:,n))
    bmag = sqrt(bx**2 + by1**2)
    vkms = unit_velocity*1.0d-5
    write(unitterm,'(a)') ' ---------------- shock_wall: wave carried by the inflow ---------------'
    if (nwaves > 1) write(unitterm,'(2x,a36,2x,i0,a,i0)') 'wave', n, ' of ', nwaves
    write(unitterm,'(2x,a36,2x,a,a,i0)') 'mode, direction (+-k)', trim(wave_mode(n)), &
       ', ', wave_dir(n)
    write(unitterm,'(2x,a36,3es14.6)') 'wave vector / 2 pi', wave_k(:,n)
    write(unitterm,f2) 'wavelength', 2.0d0*dpi/kmag, ' (', &
       2.0d0*dpi/kmag*l_unit, ' km)'
    write(unitterm,f1) 'angle of k to the shock normal (deg)', &
       acos(abs(wave_kvec(1,n))/kmag)*180.0d0/dpi
    write(unitterm,f1) 'angle of k to B1 (deg)', acos(max(-1.0d0, min(1.0d0, &
       (wave_kvec(1,n)*bx + wave_kvec(2,n)*by1)/(kmag*bmag))))*180.0d0/dpi
    write(unitterm,f2) 'phase speed, plasma frame', c, ' (', c*vkms, ' km/s)'
    write(unitterm,f2) 'frequency, wall frame', wave_omega(n), ' (', &
       wave_omega(n)/unit_time, ' rad/s)'
    write(unitterm,f1) 'group velocity along x, wall frame', wave_vgx(n)
    write(unitterm,f1) 'drho/rho1', abs(wave_dq(1,n))/rho1
    write(unitterm,f1) '|dv|/u1', norm2(wave_dq(2:4,n))/u1
    write(unitterm,f1) 'dp/p1', abs(wave_dq(5,n))/p1
    write(unitterm,f1) '|dB|/|B1|', norm2(wave_dq(6:8,n))/bmag
    if (wave_x0(n) < 1.0d29) then
       write(unitterm,f1) 'front at t = 0', wave_x0(n)
       write(unitterm,f1) 'front width', wave_w(n)
    else
       write(unitterm,'(2x,a36,2x,a)') 'front', 'none: fills the upstream at t = 0'
    end if
    write(unitterm,'(a)') ' ----------------------------------------------------------------------'

  end subroutine print_wave

  !> Primitive upstream state (rho, v1, v2, v3, p, b1, b2, b3) at x and time
  !> qt: the inflow, velocity (vin,-vy2,0), plus the waves it carries
  pure subroutine upstream_prim(x, qt, q)
    ${GPU_ROUTINE_SEQ()}$
    double precision, intent(in)  :: x(1:ndim), qt
    double precision, intent(out) :: q(8)

    call first_wave(x, qt, q)
    if (nwaves > 1) call add_waves(x, qt, q)

  end subroutine upstream_prim

  !> The inflow with its first wave, if any (else wave_dq = 0)
  pure subroutine first_wave(x, qt, q)
    ${GPU_ROUTINE_SEQ()}$
    double precision, intent(in)  :: x(1:ndim), qt
    double precision, intent(out) :: q(8)
    ! .. local ..
    double precision :: amp

    amp = 0.5d0*(1.0d0 - tanh((x(1) - wave_x0(1) - wave_vgx(1)*qt)/wave_w(1))) &
          *cos(wave_kvec(1,1)*x(1) + wave_kvec(2,1)*x(2) + wave_kvec(3,1)*x(3) &
          - wave_omega(1)*qt + wave_phi0(1))
    q(1) = rho1 + amp*wave_dq(1,1)
    q(2) = vin + amp*wave_dq(2,1)
    q(3) = -vy2 + amp*wave_dq(3,1)
    q(4) = amp*wave_dq(4,1)
    q(5) = p1 + amp*wave_dq(5,1)
    q(6) = bx + amp*wave_dq(6,1)
    q(7) = by1 + amp*wave_dq(7,1)
    q(8) = amp*wave_dq(8,1)

  end subroutine first_wave

  !> Add the other waves to q
  pure subroutine add_waves(x, qt, q)
    ${GPU_ROUTINE_SEQ()}$
    double precision, intent(in)    :: x(1:ndim), qt
    double precision, intent(inout) :: q(8)
    ! .. local ..
    double precision :: amp
    integer          :: n, iv

    do n = 2, nwaves
       amp = 0.5d0*(1.0d0 - tanh((x(1) - wave_x0(n) - wave_vgx(n)*qt)/wave_w(n))) &
             *cos(wave_kvec(1,n)*x(1) + wave_kvec(2,n)*x(2) + wave_kvec(3,n)*x(3) &
             - wave_omega(n)*qt + wave_phi0(n))
       do iv = 1, 8
          q(iv) = q(iv) + amp*wave_dq(iv,n)
       end do
    end do

  end subroutine add_waves

  !> Conserved variables from primitive q = (rho, v1, v2, v3, p, b1, b2, b3)
  pure subroutine prim_to_cons(q, w)
    ${GPU_ROUTINE_SEQ()}$
    double precision, intent(in)  :: q(8)
    double precision, intent(out) :: w(1:nw_phys)

    w(:)      = 0.0d0
    w(rho_)   = q(1)
    w(mom(1)) = q(1)*q(2)
    w(mom(2)) = q(1)*q(3)
    w(mom(3)) = q(1)*q(4)
    w(mag(1)) = q(6)
    w(mag(2)) = q(7)
    w(mag(3)) = q(8)
    w(e_)     = q(5)*inv_gamma_1 + 0.5d0*q(1)*(q(2)**2 + q(3)**2 + q(4)**2) &
                + 0.5d0*(q(6)**2 + q(7)**2 + q(8)**2)

  end subroutine prim_to_cons

  !> Conserved upstream state at position x and time qt
  pure subroutine inflow_state(x, qt, w)
    ! Vector parallelization is disabled for OpenMP in specialbound_usr, so
    ! this routine works at the vector level in that case
#ifdef _OPENMP
    ${GPU_ROUTINE_VECTOR()}$
#else
    ${GPU_ROUTINE_SEQ()}$
#endif
    double precision, intent(in)  :: x(1:ndim), qt
    double precision, intent(out) :: w(1:nw_phys)
    ! .. local ..
    double precision :: q(8)

    call upstream_prim(x, qt, q)
    call prim_to_cons(q, w)

  end subroutine inflow_state

  !> The initial state. For init_mode = 'shock' the exact jump at x_start,
  !> with the primitive variables blended over a tanh of shock_width cells;
  !> the upstream side carries the waves, if any.
  !>
  !> Whatever the jump looks like at t = 0, the scheme reshapes it into its
  !> own shock profile in the first steps and leaves the mismatch behind: a
  !> stationary entropy defect at x_start (the downstream is at rest) and
  !> slow waves. With HLLD, van Leer and threestep at theta_Bn = 45 (256
  !> cells, t = 0.35) the defect is 9.9% in density for a step, 1.7% for
  !> shock_width = 0.75 and 2.4% for 1; 2-3 cells make it worse again
  !> (8-11%), as does blending the conserved variables at any width (7-10%).
  !> 0.75 is the best from 0 to 90 degrees and at M_A = 5, beta = 0.18 too,
  !> and it cuts the slow waves about five-fold. Another scheme may want
  !> another width.
  !>
  !> With ripple_amp the jump sits at x_start + ripple_amp cos(2 pi ripple_k y).
  !> Several waves have initonegrid_waves.
  subroutine initonegrid_usr(ixGmin1,ixGmin2,ixGmin3,ixGmax1,ixGmax2,ixGmax3,&
     ixmin1,ixmin2,ixmin3,ixmax1,ixmax2,ixmax3,w,x)
    integer, intent(in)             :: ixGmin1,ixGmin2,ixGmin3,ixGmax1,ixGmax2,&
       ixGmax3, ixmin1,ixmin2,ixmin3,ixmax1,ixmax2,ixmax3
    double precision, intent(in)    :: x(ixGmin1:ixGmax1,ixGmin2:ixGmax2,&
       ixGmin3:ixGmax3,1:ndim)
    double precision, intent(inout) :: w(ixGmin1:ixGmax1,ixGmin2:ixGmax2,&
       ixGmin3:ixGmax3,1:nw)
    ! .. local ..
    double precision :: wloc(1:nw_phys), x_loc(1:ndim), f, q(8), qu(8), qd(8)
    double precision :: xs
    integer          :: ix1, ix2, ix3

    qd = [rho2, 0.0d0, 0.0d0, 0.0d0, p2, bx, by2, 0.0d0]
    do ix3 = ixmin3, ixmax3
       do ix2 = ixmin2, ixmax2
          do ix1 = ixmin1, ixmax1
             x_loc(1:ndim) = x(ix1,ix2,ix3,1:ndim)
             xs = x_start + ripple_amp*cos(2.0d0*dpi*ripple_k*x_loc(2))
             ! the downstream fraction: a step, or a tanh over shock_width
             ! cells (never for 'inflow', whose x_start is the wall)
             if (trim(init_mode) == 'inflow' .or. shock_width <= 0.0d0) then
                f = merge(1.0d0, 0.0d0, x_loc(1) > xs)
             else
                f = 0.5d0*(1.0d0 + tanh((x_loc(1) - xs)/(shock_width*dx_finest)))
             end if
             call first_wave(x_loc, 0.0d0, qu)
             q = (1.0d0 - f)*qu + f*qd
             if (abs(ripple_amp) > 0.0d0) q(6:7) = ripple_field(f, x_loc)
             call prim_to_cons(q, wloc)
             w(ix1,ix2,ix3,1:nw_phys) = wloc(1:nw_phys)
          end do
       end do
    end do

  end subroutine initonegrid_usr

  !> The initial state of initonegrid_usr with the sum of several waves
  !> upstream. In a loop of its own: with the sum inside that of
  !> initonegrid_usr the compiler fuses other operations there, and a run
  !> with one wave would change in the last digits.
  subroutine initonegrid_waves(ixGmin1,ixGmin2,ixGmin3,ixGmax1,ixGmax2,ixGmax3,&
     ixmin1,ixmin2,ixmin3,ixmax1,ixmax2,ixmax3,w,x)
    integer, intent(in)             :: ixGmin1,ixGmin2,ixGmin3,ixGmax1,ixGmax2,&
       ixGmax3, ixmin1,ixmin2,ixmin3,ixmax1,ixmax2,ixmax3
    double precision, intent(in)    :: x(ixGmin1:ixGmax1,ixGmin2:ixGmax2,&
       ixGmin3:ixGmax3,1:ndim)
    double precision, intent(inout) :: w(ixGmin1:ixGmax1,ixGmin2:ixGmax2,&
       ixGmin3:ixGmax3,1:nw)
    ! .. local ..
    double precision :: wloc(1:nw_phys), x_loc(1:ndim), f, q(8), qu(8), qd(8)
    integer          :: ix1, ix2, ix3

    qd = [rho2, 0.0d0, 0.0d0, 0.0d0, p2, bx, by2, 0.0d0]
    do ix3 = ixmin3, ixmax3
       do ix2 = ixmin2, ixmax2
          do ix1 = ixmin1, ixmax1
             x_loc(1:ndim) = x(ix1,ix2,ix3,1:ndim)
             if (trim(init_mode) == 'inflow' .or. shock_width <= 0.0d0) then
                f = merge(1.0d0, 0.0d0, x_loc(1) > x_start)
             else
                f = 0.5d0*(1.0d0 + tanh((x_loc(1) - x_start)/(shock_width*dx_finest)))
             end if
             call upstream_prim(x_loc, global_time, qu)
             q = (1.0d0 - f)*qu + f*qd
             call prim_to_cons(q, wloc)
             w(ix1,ix2,ix3,1:nw_phys) = wloc(1:nw_phys)
          end do
       end do
    end do

  end subroutine initonegrid_waves

  !> (B_x, B_y) of the rippled shock at t = 0, f being the downstream
  !> fraction there. The displaced tanh of B_y alone would leave a magnetic
  !> charge on the tilted front, where n.B would jump by
  !> -zeta_y (by2 - by1). The field
  !>    (by2 - by1) (zeta_y, k zeta) exp(-k (x - x_start))
  !> behind the front takes the charge away. It carries no current, so it
  !> exerts no force and stays with the plasma, which is at rest there. Both
  !> derive from A_z = bx y - by1 x - (by2 - by1) (int f dx - zeta h),
  !> h = f0 (exp(-k (x - x_start)) - 1), f0 the fraction of the flat front.
  pure function ripple_field(f, xc) result(b)
    double precision, intent(in) :: f, xc(1:ndim)
    double precision             :: b(2)
    ! .. local ..
    double precision :: k, u, ex, f0, zeta, dzeta

    k     = 2.0d0*dpi*ripple_k
    zeta  = ripple_amp*cos(k*xc(2))
    dzeta = -k*ripple_amp*sin(k*xc(2))
    u     = xc(1) - x_start
    f0    = 0.5d0*(1.0d0 + tanh(u/(shock_width*dx_finest)))
    b     = [bx, by1] + (by2 - by1)*f*[dzeta, 1.0d0]
    if (u > 0.0d0) then
       ex = exp(-k*u)
       b  = b + (by2 - by1)*f0*[dzeta*(ex - 1.0d0), &
          zeta*(k*ex + 2.0d0*(1.0d0 - f0)/(shock_width*dx_finest)*(1.0d0 - ex))]
    end if

  end function ripple_field

  !> The inflow boundary at xprobmin1 (iB = 1) holds the upstream state
  subroutine specialbound_usr(qt, ixImin1,ixImin2,ixImin3,ixImax1,ixImax2,&
     ixImax3, ixOmin1,ixOmin2,ixOmin3,ixOmax1,ixOmax2,ixOmax3, iB, w, x)
    use mod_global_parameters
    ${GPU_ROUTINE_VECTOR()}$
    integer, intent(in)             :: ixImin1,ixImin2,ixImin3,ixImax1,ixImax2,&
       ixImax3
    integer, intent(in)             :: ixOmin1,ixOmin2,ixOmin3,ixOmax1,ixOmax2,&
       ixOmax3
    integer, intent(in)             :: iB
    double precision, intent(in)    :: qt
    double precision, intent(in)    :: x(ixImin1:ixImax1,ixImin2:ixImax2,&
       ixImin3:ixImax3,1:ndim)
    double precision, intent(inout) :: w(ixImin1:ixImax1,ixImin2:ixImax2,&
       ixImin3:ixImax3,1:nw)
    ! .. local ..
    double precision                :: wloc(1:nw_phys), x_loc(1:ndim)
    integer                         :: ix1, ix2, ix3

    if (iB /= 1) return

#ifndef _OPENMP
    ! Vector-level parallelization within a subroutine does not work with OpenMP.
    ${GPU_LOOP_VECTOR("collapse(3) private(wloc, x_loc)")}$
#endif
    do ix3 = ixOmin3, ixOmax3
       do ix2 = ixOmin2, ixOmax2
          do ix1 = ixOmin1, ixOmax1
             x_loc(1:ndim) = x(ix1,ix2,ix3,1:ndim)
             call inflow_state(x_loc, qt, wloc)
             w(ix1,ix2,ix3,1:nw_phys) = wloc(1:nw_phys)
          end do
       end do
    end do

  end subroutine specialbound_usr

  !> usr_process_global: the check at time_max and the front's record
  subroutine check_and_record(iit, qt)
    integer, intent(in)          :: iit
    double precision, intent(in) :: qt

    if (check_rh .or. write_profile) call check_shock(iit, qt)
    if (front_dt > 0.0d0) call front_sample(iit, qt)

  end subroutine check_and_record

  !> At time_max, write the profile along x (write_profile) and compare the
  !> solution with the exact one (check_rh), stopping the run if they differ
  !> by more than rh_tol.
  !>
  !> The shock position is xprobmin1 + the integral of
  !> (rho2 - rho)/(rho2 - rho1) from xprobmin1 to the start of the plateau,
  !> which is exact for a step and the centre of a symmetric smeared profile.
  !> The plateau is the middle half of the region between the exact shock and
  !> the wall, clear of the smeared shock and of the start-up error at the
  !> wall; the upstream average is over the middle half of the region before
  !> the shock. Velocity errors are relative to u1, field errors to |B1|.
  !>
  !> It also checks conservation. The wall face carries no mass and no
  !> energy (v = 0 there), and the inflow face carries the fluxes of the
  !> uniform upstream state, so the total mass and energy at time_max are
  !> those at t = 0 plus the inflow times qt, to round-off. With AMR this is
  !> what tests refluxing at the coarse-fine faces the shock crosses. The
  !> totals at t = 0 are taken on the first call (it = 0), so a resumed run
  !> skips this part.
  !>
  !> With waves in the inflow the downstream plateau and the inflow fluxes
  !> carry them too, so check_wave replaces all of this.
  subroutine check_shock(iit, qt)
    use mod_comm_lib, only: mpistop
    integer, intent(in)          :: iit
    double precision, intent(in) :: qt
    ! .. local ..
    integer, parameter :: nq = 8      ! rho, v1, v2, v3, p, b1, b2, b3
    double precision   :: xs, dlen, ulen, xa, xb, ua, ub, dxf, area, dv
    double precision   :: xs_num, xs_err
    double precision   :: q(nq), qd(nq), qu(nq), scale(nq), ed(nq), eu(nq)
    double precision   :: loc(2*nq+3), glob(2*nq+3)
    double precision   :: err_d(nq), err_u(nq)
    double precision   :: rho
    character(len=4)   :: qname(nq) = ['rho ', 'v_x ', 'v_y ', 'v_z ', &
                                       'p   ', 'B_x ', 'B_y ', 'B_z ']
    integer            :: iigrid, igrid, ix1, ix2, ix3, k
    double precision   :: tot(2), fin(2), err_c(2)
    double precision, save :: tot0(2)
    logical, save      :: done = .false., have_tot0 = .false.

    if (iit == 0 .and. .not. have_tot0) then
       ${GPU_UPDATE_HOST('bg(1)%w')}$
       call total_mass_energy(tot0)
       have_tot0 = .true.
    end if

    if (done .or. qt < time_max) return
    done = .true.

    ${GPU_UPDATE_HOST('bg(1)%w')}$
    call sync_positions_host()

    if (write_profile) call write_profile_x(qt)
    if (.not. check_rh) return
    if (nwaves > 0) then
       ! the downstream state and the totals now carry the waves
       call check_wave(qt)
       return
    end if

    ! the exact shock and the averaging windows
    xs   = x_start - u2*qt
    dlen = xprobmax1 - xs
    ulen = xs - xprobmin1
    dxf  = (xprobmax1 - xprobmin1)/dble(domain_nx1*2**(refine_max_level-1))
    if (dlen < 16.0d0*dxf) call mpistop('shock_wall: at time_max the shock &
       &is too close to the wall to check it; run longer, or check_rh = F')
    if (ulen < 16.0d0*dxf) call mpistop('shock_wall: at time_max the shock &
       &is too close to the inflow boundary to check it; shorten time_max')
    xa = xs + 0.25d0*dlen
    xb = xprobmax1 - 0.25d0*dlen
    ua = xprobmin1 + 0.25d0*ulen
    ub = xs - 0.25d0*ulen
    area = (xprobmax2 - xprobmin2)*(xprobmax3 - xprobmin3)

    ! loc = [sum q dV over the plateau, sum q dV upstream, plateau volume,
    !        upstream volume, shock integral]
    loc = 0.0d0
    do iigrid = 1, igridstail
       igrid = igrids(iigrid)
       dv = rnode(rpdx1_,igrid)*rnode(rpdx2_,igrid)*rnode(rpdx3_,igrid)
       associate(w => ps(igrid)%w, x => ps(igrid)%x)
       do ix3 = ixMlo3, ixMhi3
          do ix2 = ixMlo2, ixMhi2
             do ix1 = ixMlo1, ixMhi1
                call cell_primitive(w(ix1,ix2,ix3,1:nw_phys), q)
                rho = q(1)

                if (x(ix1,ix2,ix3,1) >= xa .and. x(ix1,ix2,ix3,1) <= xb) then
                   loc(1:nq) = loc(1:nq) + q*dv
                   loc(2*nq+1) = loc(2*nq+1) + dv
                end if
                if (x(ix1,ix2,ix3,1) >= ua .and. x(ix1,ix2,ix3,1) <= ub) then
                   loc(nq+1:2*nq) = loc(nq+1:2*nq) + q*dv
                   loc(2*nq+2) = loc(2*nq+2) + dv
                end if
                if (x(ix1,ix2,ix3,1) < xa) loc(2*nq+3) = loc(2*nq+3) + &
                   (rho2 - rho)/(rho2 - rho1)*dv
             end do
          end do
       end do
       end associate
    end do

    call MPI_ALLREDUCE(loc, glob, 2*nq+3, MPI_DOUBLE_PRECISION, MPI_SUM, &
       icomm, ierrmpi)

    qd = glob(1:nq)/glob(2*nq+1)
    qu = glob(nq+1:2*nq)/glob(2*nq+2)
    xs_num = xprobmin1 + glob(2*nq+3)/area
    xs_err = abs(xs_num - xs)/dxf

    ed = [rho2, 0.0d0, 0.0d0, 0.0d0, p2, bx, by2, 0.0d0]
    eu = [rho1, vin, -vy2, 0.0d0, p1, bx, by1, 0.0d0]
    scale(1)   = rho2
    scale(2:4) = u1
    scale(5)   = p2
    scale(6:8) = sqrt(bx**2 + by1**2)
    err_d = abs(qd - ed)/scale
    scale(1) = rho1
    scale(5) = p1
    err_u = abs(qu - eu)/scale

    if (mype == 0) then
       write(unitterm,'(a,es12.4,a,i0)') ' shock_wall: Rankine-Hugoniot check &
          &at t =', qt, ', it = ', iit
       write(unitterm,'(2x,a,3es14.6,a,f8.3,a)') 'shock position: measured, &
          &exact, error', xs_num, xs, xs_num - xs, ' (', xs_err, ' cells)'
       write(unitterm,'(2x,a4,2(3x,a12,1x,a12,1x,a9))') 'q', &
          'downstream', 'exact', 'rel.err', 'upstream', 'exact', 'rel.err'
       do k = 1, nq
          write(unitterm,'(2x,a4,2(3x,es12.5,1x,es12.5,1x,es9.2))') &
             qname(k), qd(k), ed(k), err_d(k), qu(k), eu(k), err_u(k)
       end do
    end if

    ! conservation: initial totals plus what came in through the inflow face
    err_c = 0.0d0
    if (have_tot0) then
       call total_mass_energy(tot)
       fin(1) = tot0(1) + rho1*vin*qt*area
       fin(2) = tot0(2) + qt*area*(vin*(p1*inv_gamma_1 + 0.5d0*rho1* &
          (vin**2 + vy2**2) + p1 + bx**2 + by1**2) - bx*(vin*bx - vy2*by1))
       err_c = abs(tot - fin)/abs(fin)
       if (mype == 0) write(unitterm,'(2x,a,2es10.2)') 'conservation: &
          &relative error in total mass, energy', err_c
    end if

    if (maxval(err_d) > rh_tol .or. maxval(err_u) > rh_tol .or. &
       xs_err > 2.0d0 .or. maxval(err_c) > 1.0d-10) then
       if (mype == 0) write(unitterm,'(a,es10.3,a)') ' shock_wall: differs &
          &from the Rankine-Hugoniot solution by more than rh_tol =', rh_tol, &
          ', by more than 2 cells in the shock position, or does not &
          &conserve mass or energy to 1e-10'
       call mpistop('shock_wall: Rankine-Hugoniot check failed')
    end if
    if (mype == 0) write(unitterm,'(a)') ' shock_wall: Rankine-Hugoniot check passed'

  end subroutine check_shock

  !> With waves in the inflow: compare the upstream region at qt with the
  !> exact incident waves, cell by cell, from the inflow boundary to 8 cells
  !> before the unperturbed shock (the ripple is far smaller) and 3 front
  !> widths behind the front of each train. Two measures, in units of the
  !> largest wave_amp times rho1, cf1, gamma p1 or sqrt(rho1) cf1 per
  !> variable:
  !>
  !> - shape: each cell's perturbation minus its projection on the
  !>   eigenvectors. The scheme damps and shifts a wave on its way in,
  !>   which a cell-local factor absorbs, but a wrong eigenvector sheds
  !>   other modes of order wave_amp, which it does not. Must stay below
  !>   wave_tol: about 1% at 35 cells per wavelength.
  !> - error: the full difference, damping and phase included, which grows
  !>   with the time the wave spent in the domain (7% after t = 0.45 at 35
  !>   cells per wavelength). Must stay below 0.5, which catches a wave
  !>   injected with the wrong phase, frequency or amplitude.
  !>
  !> The strongest wave sets both. So each wave is also fitted with its own
  !> amplitude and phase, all of them together (least squares over the
  !> region), and must come out within 0.5 of the exact one, relative to it.
  subroutine check_wave(qt)
    use mod_comm_lib, only: mpistop
    double precision, intent(in) :: qt
    ! .. local ..
    integer, parameter :: nq = 8
    double precision, parameter :: err_max = 0.5d0
    double precision   :: xa, xb, dxf, amp, q(nq), qe(nq), q0(nq), scale(nq)
    double precision   :: r(nq,nwaves), e(nq,nwaves), dn(nq), err(nq), res(nq)
    double precision   :: loc(2*nq+1), glob(2*nq+1), env, ph
    ! the fit: the waves' cos and sin parts in a cell, the normal equations
    double precision   :: f(nq,2*nwaves), a(2*nwaves,2*nwaves+1)
    double precision   :: aloc(2*nwaves,2*nwaves+1), c(2*nwaves), err_w(nwaves)
    character(len=4)   :: qname(nq) = ['rho ', 'v_x ', 'v_y ', 'v_z ', &
                                       'p   ', 'B_x ', 'B_y ', 'B_z ']
    integer            :: iigrid, igrid, ix1, ix2, ix3, k, n, nb

    dxf = (xprobmax1 - xprobmin1)/dble(domain_nx1*2**(refine_max_level-1))
    xa  = xprobmin1
    xb  = min(x_start - u2*qt - 8.0d0*dxf, minval(wave_x0(1:nwaves) &
       + wave_vgx(1:nwaves)*qt - 3.0d0*wave_w(1:nwaves)))
    if (xb - xa < 16.0d0*dxf) call mpistop('shock_wall: at time_max no &
       &upstream region is left to check the wave; shorten time_max, or &
       &check_rh = F')

    q0  = [rho1, vin, -vy2, 0.0d0, p1, bx, by1, 0.0d0]
    amp = maxval(abs(wave_amp(1:nwaves)))
    scale(1)   = amp*rho1
    scale(2:4) = amp*cf1
    scale(5)   = amp*mhd_gamma*p1
    scale(6:8) = amp*sqrt(rho1)*cf1
    ! the eigenvectors, and an orthonormal basis of them (parallel waves of
    ! one mode share theirs)
    nb = 0
    do n = 1, nwaves
       r(:,n) = wave_dq(:,n)/scale
       dn = r(:,n)
       do k = 1, nb
          dn = dn - dot_product(dn, e(:,k))*e(:,k)
       end do
       if (norm2(dn) > 1.0d-6*norm2(r(:,n))) then
          nb = nb + 1
          e(:,nb) = dn/norm2(dn)
       end if
    end do

    ! loc = [max error, max shape residual, number of cells]
    loc  = 0.0d0
    aloc = 0.0d0
    do iigrid = 1, igridstail
       igrid = igrids(iigrid)
       associate(w => ps(igrid)%w, x => ps(igrid)%x)
       do ix3 = ixMlo3, ixMhi3
          do ix2 = ixMlo2, ixMhi2
             do ix1 = ixMlo1, ixMhi1
                if (x(ix1,ix2,ix3,1) < xa .or. x(ix1,ix2,ix3,1) > xb) cycle
                call cell_primitive(w(ix1,ix2,ix3,1:nw_phys), q)
                call upstream_prim(x(ix1,ix2,ix3,1:ndim), qt, qe)
                loc(1:nq) = max(loc(1:nq), abs(q - qe)/scale)
                dn = (q - q0)/scale
                do n = 1, nwaves
                   env = 0.5d0*(1.0d0 - tanh((x(ix1,ix2,ix3,1) - wave_x0(n) &
                      - wave_vgx(n)*qt)/wave_w(n)))
                   ph  = dot_product(wave_kvec(:,n), x(ix1,ix2,ix3,1:ndim)) &
                      - wave_omega(n)*qt + wave_phi0(n)
                   f(:,2*n-1) = env*cos(ph)*r(:,n)
                   f(:,2*n)   = -env*sin(ph)*r(:,n)
                end do
                aloc(:,1:2*nwaves) = aloc(:,1:2*nwaves) + matmul(transpose(f), f)
                aloc(:,2*nwaves+1) = aloc(:,2*nwaves+1) + matmul(dn, f)
                do k = 1, nb
                   dn = dn - dot_product(dn, e(:,k))*e(:,k)
                end do
                loc(nq+1:2*nq) = max(loc(nq+1:2*nq), abs(dn))
                loc(2*nq+1) = loc(2*nq+1) + 1.0d0
             end do
          end do
       end do
       end associate
    end do
    call MPI_ALLREDUCE(loc(1:2*nq), glob(1:2*nq), 2*nq, MPI_DOUBLE_PRECISION, &
       MPI_MAX, icomm, ierrmpi)
    call MPI_ALLREDUCE(loc(2*nq+1), glob(2*nq+1), 1, MPI_DOUBLE_PRECISION, &
       MPI_SUM, icomm, ierrmpi)
    call MPI_ALLREDUCE(aloc, a, size(a), MPI_DOUBLE_PRECISION, MPI_SUM, icomm, &
       ierrmpi)
    err = glob(1:nq)
    res = glob(nq+1:2*nq)

    ! each wave's amplitude over the exact one: c(2n-1) + i c(2n)
    call solve_normal(a, c)
    do n = 1, nwaves
       err_w(n) = hypot(c(2*n-1) - 1.0d0, c(2*n))
    end do

    if (mype == 0) then
       write(unitterm,'(a,es12.4,a,f8.4,a,f8.4,a,i0,a)') ' shock_wall: wave check &
          &at t =', qt, ', upstream x in [', xa, ',', xb, '] (', nint(glob(2*nq+1)), &
          ' cells)'
       write(unitterm,'(2x,a4,3(3x,a9))') 'q', 'amplitude', 'error', 'shape'
       do k = 1, nq
          write(unitterm,'(2x,a4,3(3x,es9.2))') qname(k), maxval(abs(r(k,:))), &
             err(k), res(k)
       end do
       do n = 1, nwaves
          write(unitterm,'(2x,a,i0,3a,f8.4,a,f8.2,a)') 'wave ', n, ', ', &
             trim(wave_mode(n)), ':', hypot(c(2*n-1), c(2*n)), ' of the exact &
             &amplitude, phase', atan2(c(2*n), c(2*n-1))*180.0d0/dpi, ' deg'
       end do
    end if
    if (maxval(res) > wave_tol .or. maxval(err) > err_max .or. &
       .not. maxval(err_w) <= err_max) then
       if (mype == 0) write(unitterm,'(a,es10.3,a,f4.2)') ' shock_wall: the &
          &upstream perturbation is not the incident eigenmodes to wave_tol =', &
          wave_tol, ', or it or one of the waves is off by more than ', err_max
       call mpistop('shock_wall: wave check failed')
    end if
    if (mype == 0) write(unitterm,'(a)') ' shock_wall: wave check passed'

  end subroutine check_wave

  !> Solve the normal equations a(:,1:n) c = a(:,n+1): Gauss elimination,
  !> which needs no pivoting here
  subroutine solve_normal(a, c)
    use mod_comm_lib, only: mpistop
    double precision, intent(inout) :: a(:,:)
    double precision, intent(out)   :: c(:)
    ! .. local ..
    double precision :: diag(size(c))
    integer          :: i, k, n

    n = size(c)
    do k = 1, n
       diag(k) = a(k,k)
    end do
    do k = 1, n
       if (.not. a(k,k) > 1.0d-8*diag(k)) call mpistop('check_wave cannot tell &
          &two of the waves apart; check_rh = F skips it')
       do i = k + 1, n
          a(i,k+1:) = a(i,k+1:) - a(i,k)/a(k,k)*a(k,k+1:)
       end do
    end do
    do k = n, 1, -1
       c(k) = (a(k,n+1) - dot_product(a(k,k+1:n), c(k+1:n)))/a(k,k)
    end do

  end subroutine solve_normal

  !> Total mass and total energy over the leaf blocks (host data)
  subroutine total_mass_energy(tot)
    double precision, intent(out) :: tot(2)
    ! .. local ..
    double precision :: loc(2), dv
    integer          :: iigrid, igrid

    loc = 0.0d0
    do iigrid = 1, igridstail
       igrid = igrids(iigrid)
       dv = rnode(rpdx1_,igrid)*rnode(rpdx2_,igrid)*rnode(rpdx3_,igrid)
       loc(1) = loc(1) + dv*sum(ps(igrid)%w(ixMlo1:ixMhi1,ixMlo2:ixMhi2, &
          ixMlo3:ixMhi3,rho_))
       loc(2) = loc(2) + dv*sum(ps(igrid)%w(ixMlo1:ixMhi1,ixMlo2:ixMhi2, &
          ixMlo3:ixMhi3,e_))
    end do
    call MPI_ALLREDUCE(loc, tot, 2, MPI_DOUBLE_PRECISION, MPI_SUM, icomm, &
       ierrmpi)

  end subroutine total_mass_energy

  !> Primitive variables rho, v1, v2, v3, p, b1, b2, b3 of one cell's
  !> conserved state
  pure subroutine cell_primitive(w, q)
    double precision, intent(in)  :: w(1:nw_phys)
    double precision, intent(out) :: q(8)

    q(1)   = w(rho_)
    q(2:4) = w(mom(1:3))/w(rho_)
    q(6:8) = w(mag(1:3))
    q(5)   = (mhd_gamma - 1.0d0)*(w(e_) - 0.5d0*q(1)*sum(q(2:4)**2) &
             - 0.5d0*sum(q(6:8)**2))

  end subroutine cell_primitive

  !> Write the primitive variables along x, on the row of cells at the
  !> smallest y and z, to base_filename_profile_xNNNN.txt: one line per cell,
  !> x then rho, v1, v2, v3, p, b1, b2, b3, unsorted across blocks. The ranks
  !> append to the file in turn.
  subroutine write_profile_x(qt)
    double precision, intent(in) :: qt
    ! .. local ..
    character(len=256) :: fname
    double precision   :: q(8)
    integer            :: irank, iigrid, igrid, ix1, funit
    integer, save      :: nprof = 0

    write(fname,'(a,a,i4.4,a)') trim(base_filename), '_profile_x', nprof, '.txt'
    nprof = nprof + 1

    if (mype == 0) then
       open(newunit=funit, file=fname, status='replace')
       write(funit,'(a,es15.7)') '# x rho v1 v2 v3 p b1 b2 b3 at t =', qt
       close(funit)
    end if
    do irank = 0, npe - 1
       call MPI_BARRIER(icomm, ierrmpi)
       if (mype /= irank) cycle
       open(newunit=funit, file=fname, status='old', position='append')
       do iigrid = 1, igridstail
          igrid = igrids(iigrid)
          if (rnode(rpxmin2_,igrid) > xprobmin2 + 0.5d0*rnode(rpdx2_,igrid) &
             .or. rnode(rpxmin3_,igrid) > xprobmin3 + 0.5d0*rnode(rpdx3_,igrid)) cycle
          do ix1 = ixMlo1, ixMhi1
             call cell_primitive(ps(igrid)%w(ix1,ixMlo2,ixMlo3,1:nw_phys), q)
             write(funit,'(9es24.15)') ps(igrid)%x(ix1,ixMlo2,ixMlo3,1), q
          end do
       end do
       close(funit)
    end do
    call MPI_BARRIER(icomm, ierrmpi)

  end subroutine write_profile_x

  !> The Fourier components in the front's record: the (k_y, k_z) of every
  !> wave, or (ripple_k, 0) if that is set, their doubles, sums and
  !> differences, each once. q is real, so K and -K are one component.
  subroutine set_front_modes()
    double precision :: kb(2,nwave_max)
    integer          :: nb, i, j

    nb = nwaves
    kb = wave_k(2:3,:)
    if (ripple_k > 0.0d0) then
       nb = 1
       kb(:,1) = [ripple_k, 0.0d0]
    end if
    do i = 1, nb
       call add(kb(:,i))
    end do
    do i = 1, nb
       call add(2.0d0*kb(:,i))
    end do
    do i = 1, nb
       do j = i + 1, nb
          call add(kb(:,i) + kb(:,j))
          call add(kb(:,i) - kb(:,j))
       end do
    end do

  contains

    subroutine add(k)
      double precision, intent(in) :: k(2)
      integer                      :: m(2), ml(2), l

      m = wavelengths(k)
      if (all(m == 0)) return          ! the mean, always recorded
      do l = 1, nfront
         ml = wavelengths(front_k(:,l)/(2.0d0*dpi))
         if (all(m == ml) .or. all(m == -ml)) return
      end do
      nfront = nfront + 1
      front_k(:,nfront) = 2.0d0*dpi*k

    end subroutine add

    !> how many wavelengths of k/2pi fit in the domain along y and z
    function wavelengths(k) result(m)
      double precision, intent(in) :: k(2)
      integer                      :: m(2)

      m = nint(k*[xprobmax2 - xprobmin2, xprobmax3 - xprobmin3])

    end function wavelengths

  end subroutine set_front_modes

  !> Every front_dt: the primitive variables around the front, to
  !> <base_filename>_front.dat. The window of nwin cells moves with the
  !> front: it starts nup cells before the one that x_start - u2 t is in and
  !> reaches front_length behind it. Per variable and cell it holds the mean
  !> over y and z and the Fourier components 2 <q exp(-i (k_y y + k_z z))> of
  !> set_front_modes.
  !>
  !> The file is a stream of doubles: a header, then per record t, the
  !> window's first cell (from 0) and (nv, nwin, 1 + 2 nfront): the mean, then
  !> Re and Im of each component. The header is (-nfront, nup, nwin, nv, dx,
  !> x_start, u2, xprobmin1, front_dt) and (k_y, k_z) of each component; for
  !> one wave along y or a ripple, whose components are k_y and 2 k_y, it is
  !> (nup, nwin, nv, dx, k_y, x_start, u2, xprobmin1, front_dt) instead. Cells
  !> outside the domain are zero. A resumed run appends to the file.
  subroutine front_sample(iit, qt)
    integer, intent(in)          :: iit
    double precision, intent(in) :: qt
    ! .. local ..
    integer, parameter            :: nup = 16, nv = 8
    double precision, save        :: t_next = 0.0d0
    double precision, allocatable :: loc(:,:,:), glob(:,:,:)
    double precision              :: q(nv), w(1:nw_phys), y, z, ph
    double precision              :: co(nfront), si(nfront)
    integer                       :: nwin, i0, i, m, iigrid, igrid, ix1, ix2, &
       ix3, unit

    if (qt < t_next - 1.0d-9*front_dt) return
    t_next = (aint(qt/front_dt + 1.0d-6) + 1.0d0)*front_dt

    nwin = nup + nint(front_length/dx_finest)
    allocate(loc(nv,nwin,1+2*nfront), glob(nv,nwin,1+2*nfront))
    i0 = floor((x_start - u2*qt - xprobmin1)/dx_finest) - nup

    loc = 0.0d0
    do iigrid = 1, igridstail
       igrid = igrids(iigrid)
       i = nint((rnode(rpxmin1_,igrid) - xprobmin1)/dx_finest) - i0 + 1
       if (i > nwin .or. i + ixMhi1 - ixMlo1 < 1) cycle
       ! only the blocks of the window: copying them all can take as long as
       ! the steps between two records
       ${GPU_UPDATE_HOST('ps(igrid)%w')}$
       do ix3 = ixMlo3, ixMhi3
          z = rnode(rpxmin3_,igrid) + (dble(ix3 - ixMlo3) + 0.5d0)*rnode(rpdx3_,igrid)
          do ix2 = ixMlo2, ixMhi2
             y = rnode(rpxmin2_,igrid) + (dble(ix2 - ixMlo2) + 0.5d0)*rnode(rpdx2_,igrid)
             do m = 1, nfront
                ph = front_k(1,m)*y + front_k(2,m)*z
                co(m) = cos(ph)
                si(m) = sin(ph)
             end do
             do ix1 = max(ixMlo1, ixMlo1 + 1 - i), min(ixMhi1, ixMlo1 + nwin - i)
                w = ps(igrid)%w(ix1,ix2,ix3,1:nw_phys)
                call cell_primitive(w, q)
                associate(j => i + ix1 - ixMlo1)
                loc(:,j,1) = loc(:,j,1) + q
                do m = 1, nfront
                   loc(:,j,2*m)   = loc(:,j,2*m)   + q*co(m)
                   loc(:,j,2*m+1) = loc(:,j,2*m+1) - q*si(m)
                end do
                end associate
             end do
          end do
       end do
    end do
    call MPI_REDUCE(loc, glob, size(loc), MPI_DOUBLE_PRECISION, MPI_SUM, 0, &
       icomm, ierrmpi)
    if (mype /= 0) return

    glob(:,:,1)  = glob(:,:,1)/dble(domain_nx2*domain_nx3)
    glob(:,:,2:) = 2.0d0*glob(:,:,2:)/dble(domain_nx2*domain_nx3)
    if (iit == 0) then
       open(newunit=unit, file=trim(base_filename)//'_front.dat', &
          access='stream', form='unformatted', status='replace')
       if (nfront == 2 .and. all(front_k(2,:) == 0.0d0)) then
          write(unit) dble(nup), dble(nwin), dble(nv), dx_finest, front_k(1,1), &
             x_start, u2, xprobmin1, front_dt
       else
          write(unit) -dble(nfront), dble(nup), dble(nwin), dble(nv), dx_finest, &
             x_start, u2, xprobmin1, front_dt, front_k(:,1:nfront)
       end if
    else
       open(newunit=unit, file=trim(base_filename)//'_front.dat', &
          access='stream', form='unformatted', status='old', position='append')
    end if
    write(unit) qt, dble(i0), glob
    close(unit)

  end subroutine front_sample

end module mod_usr
