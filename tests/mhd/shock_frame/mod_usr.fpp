#:mute
#:include "mod_gpu_directives.fpp"
#:endmute

!> Planar MHD fast shock at rest on the grid: the shock frame.
!>
!> The same shock as tests/mhd/shock_wall (same parameters, Rankine-Hugoniot
!> solution and incident waves), run in its normal incidence frame:
!> upstream plasma enters at x = xprobmin1 (a 'special' boundary) with
!> velocity (u1,0,0), crosses the shock at x_shock0 and leaves through
!> x = xprobmax1 with (u2,vy2,0). shock_speed (default 0) moves the frame
!> along x so that the shock crosses the grid. The upstream field lies in
!> the x-y plane at theta_bn to the normal x; mach_a = u1/v_A1. The upstream
!> plasma sets the units (rho1 = p1 = 1, beta = 2/B1**2); the defaults are
!> the solar wind at 1 AU. The run starts from the exact jump, blended over
!> a tanh of shock_width = 0.75 cells; the downstream flow carries the
!> start-up error out.
!>
!> The outflow is zero-gradient ('cont') behind a sponge layer, the last
!> sponge_width of the domain: addsource_usr relaxes the plasma there to the
!> exact downstream state at a rate growing as s**2 across the layer, set by
!> sponge_efolds (the e-folds a leaving fast wave is damped by). By default
!> it relaxes density, velocity and pressure but not the field (sponge_b):
!> relaxing B at an x-dependent rate creates div B. The shock position is
!> neutral: the layer keeps the shock speed at zero, not its position, and
!> check_shock measures the drift.
!>
!> A shock at rest sits at one position within its cell. With HLLD and van
!> Leer it keeps oscillating by about 0.003 cells and sends noise of about
!> 1e-3 downstream, the limit cycle of limited schemes at steady shocks. And
!> the entropy and slow waves it emits depend on that sub-cell position
!> (the entropy wave at 0.70-1.79 of the linear theory at normal incidence,
!> at any resolution): the slowly-moving-shock error of shock capturing
!> (Roberts 1990, J. Comput. Phys. 90, 141; Arora & Roe 1997, J. Comput.
!> Phys. 130, 25). A shock that crosses the grid does not have it: at
!> shock_speed = -u2 (the downstream at rest, as in shock_wall) the module
!> gives shock_wall's numbers. The shock then travels, so the domain must
!> hold its path to time_max.
!>
!> Waves: as in shock_wall, the inflow can carry linear eigenmodes of the
!> upstream plasma (wave_mode = 'fast', 'alfven', 'slow' or 'entropy'),
!> dq = wave_dq cos(k.x - omega t + phi0), k = 2 pi wave_k, omega the
!> frequency in the shock frame. Up to nwave_max waves add up: the wave_*
!> parameters take one value per wave, wave_k three.
!> ../shock_wall/shock_waves.py gives the linear response of the shock and
!> plot_waves.py compares a run with it. The waves the shock emits leave
!> through the sponge, so a run can go on until the downstream is periodic.
!>
!> With check_rh (the default), check_shock compares the solution at
!> time_max with the exact steady state: the shock within drift_tol cells of
!> x_shock0 + shock_speed time_max, and every cell downstream (from 8 cells
!> behind the shock to the sponge) and upstream within rh_tol. That needs
!> time_max long enough for the start-up error to have left (the run prints
!> when). With waves it compares the upstream region with the exact
!> incident ones instead (check_wave), and the shock position.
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
  !> where the shock is (code units); the default, any value outside the
  !> domain, puts it 1/4 of the domain length from the inflow
  double precision :: x_shock0 = -1.0d30
  !> the primitive variables go from upstream to downstream over a tanh of
  !> this width, in cells of the finest level (0: a step)
  double precision :: shock_width = 0.75d0
  !> velocity of the shock along x in the simulation frame (code units). 0,
  !> the default, is the shock frame: the shock at rest. Otherwise the frame
  !> moves at -shock_speed relative to the shock, which crosses the grid;
  !> see "A shock at rest" above for why that can be wanted
  double precision :: shock_speed = 0.0d0
  !> length of the sponge layer before the outflow boundary (code units);
  !> negative: 1/4 of the domain length, 0: no layer
  double precision :: sponge_width = -1.0d0
  !> e-folds a fast wave leaving the shock (at u2 + c_f2 along x) is damped
  !> by on its way through the layer
  double precision :: sponge_efolds = 2.0d0
  !> relax the field too, not only density, velocity and pressure
  logical :: sponge_b = .false.
  !> compare the solution at time_max with the exact steady state
  logical :: check_rh = .true.
  !> relative tolerance of that comparison, per cell
  double precision :: rh_tol = 1.0d-2
  !> largest drift of the shock from x_shock0 at time_max (finest cells)
  double precision :: drift_tol = 0.5d0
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

  ! .. derived, code units, shock (normal incidence) frame ..
  !> upstream state: density, normal velocity, pressure, field
  double precision :: rho1, u1, p1, bx, by1
  ${GPU_DECLARE_CREATE('rho1, u1, p1, bx, by1')}$
  !> downstream state: density, velocity (u2,vy2,0), pressure, field
  !> (bx,by2,0); the sponge relaxes to it
  double precision :: rho2, u2, vy2, p2, by2
  ${GPU_DECLARE_CREATE('rho2, u2, vy2, p2, by2')}$
  !> normal velocities in the simulation frame, u1 + shock_speed upstream
  !> and u2 + shock_speed downstream (u1 and u2 without shock_speed)
  double precision :: ux1, ux2
  ${GPU_DECLARE_CREATE('ux1, ux2')}$
  !> the sponge layer: where it starts, its length, the rate at its end, and
  !> whether it relaxes the field
  double precision :: sponge_x0 = 1.0d30, sponge_len = 1.0d0, sponge_rate = 0.0d0
  logical :: sponge_field = .false.
  ${GPU_DECLARE_CREATE('sponge_x0, sponge_len, sponge_rate, sponge_field')}$
  !> where the shock is
  double precision :: x_start
  !> cell size on the finest level along x
  double precision :: dx_finest
  !> fast speeds along the shock normal, upstream and downstream
  double precision :: cf1, cf2
  !> slowest speed along x at which the start-up error leaves downstream
  !> (not positive: it never leaves)
  double precision :: v_out

  ! .. the incident waves, each dq = wave_dq cos(wave_kvec.x - wave_omega t +
  ! wave_phi0) times 0.5 (1 - tanh((x - wave_x0 - wave_vgx t)/wave_w)) ..
  !> how many there are
  integer :: nwaves = 0
  !> primitive amplitude (rho, v1, v2, v3, p, b1, b2, b3)
  double precision :: wave_dq(8,nwave_max) = 0.0d0
  !> wave vector, frequency in the shock frame, phase at the origin
  double precision :: wave_kvec(3,nwave_max) = 0.0d0
  double precision :: wave_omega(nwave_max) = 0.0d0, wave_phi0(nwave_max) = 0.0d0
  !> front at t = 0, its speed (group velocity along x) and width
  double precision :: wave_x0(nwave_max) = 1.0d30, wave_vgx(nwave_max) = 0.0d0
  double precision :: wave_w(nwave_max) = 1.0d0
  ${GPU_DECLARE_CREATE('nwaves, wave_dq, wave_kvec, wave_omega, wave_phi0, wave_x0, wave_vgx, wave_w')}$

contains

  subroutine usr_init()
    use mod_comm_lib, only: mpistop
    integer :: n

    call params_read_user(par_files)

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
    if (check_rh .or. write_profile) usr_process_global => check_shock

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
       x_shock0, shock_width, shock_speed, sponge_width, sponge_efolds, sponge_b, &
       check_rh, rh_tol, drift_tol, write_profile, &
       wave_mode, wave_amp, wave_k, wave_dir, wave_phase, wave_front, &
       wave_width, wave_tol

    wave_k      = 0.0d0
    wave_k(1,:) = 4.0d0
    do n = 1, size(files)
       open(unitpar, file=trim(files(n)), status='old')
       read(unitpar, usr_list, end=111)
111    close(unitpar)
    end do

  end subroutine params_read_user

  !> Upstream and downstream states, the sponge and the wave from the
  !> parameters. Runs after read_par_files, so mhd_gamma and the domain are
  !> known.
  subroutine set_shock_parameters()
    use mod_comm_lib, only: mpistop
    double precision :: bmag, theta, cs1, va1, ca, r, a2, len

    if (ndir /= 3) call mpistop('shock_frame needs ndir = 3')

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
          ' shock_frame: shock speed u1 =', u1, ' is below the fast speed', cf1
       call mpistop('shock_frame: mach_a too low for a fast shock at this theta_bn')
    end if

    call solve_rh(mhd_gamma, rho1, p1, bx, by1, u1, r, u2, by2, vy2, p2)
    rho2 = r*rho1
    ux1  = u1 + shock_speed
    ux2  = u2 + shock_speed
    ! the inflow must stay super-fast, and the outflow an outflow
    if (ux1 <= cf1 .or. ux2 < 0.0d0) then
       if (mype == 0) write(unitterm,'(a,es12.4)') ' shock_frame: shock_speed &
          &must be above', max(cf1 - u1, -u2)
       call mpistop('shock_frame: shock_speed makes the inflow sub-fast or &
          &the outflow an inflow')
    end if

    ! downstream speeds along the normal: the outflow is sub-fast, and the
    ! slowest part of the start-up error (the backward Alfven or slow wave,
    ! whichever is faster) leaves at ux2 minus the faster of v_Ax and c_s
    a2  = mhd_gamma*p2/rho2
    ca  = a2 + (bx**2 + by2**2)/rho2
    cf2 = sqrt(0.5d0*(ca + sqrt(max(ca**2 - 4.0d0*a2*bx**2/rho2, 0.0d0))))
    v_out = ux2 - max(abs(bx)/sqrt(rho2), &
       sqrt(max(0.5d0*(ca - sqrt(max(ca**2 - 4.0d0*a2*bx**2/rho2, 0.0d0))), 0.0d0)))

    if (x_shock0 <= xprobmin1 .or. x_shock0 >= xprobmax1) then
       x_start = xprobmin1 + 0.25d0*(xprobmax1 - xprobmin1)
    else
       x_start = x_shock0
    end if
    dx_finest = (xprobmax1 - xprobmin1)/dble(domain_nx1*2**(refine_max_level-1))

    ! the sponge layer
    len = sponge_width
    if (len < 0.0d0) len = 0.25d0*(xprobmax1 - xprobmin1)
    if (len > 0.0d0) then
       sponge_len  = len
       sponge_x0   = xprobmax1 - len
       ! integral of rate s**2 over the layer, over ux2 + cf2
       sponge_rate = 3.0d0*sponge_efolds*(ux2 + cf2)/len
       if (sponge_x0 < max(x_start, x_start + shock_speed*time_max) &
          + 16.0d0*dx_finest) call mpistop('shock_frame: the sponge layer &
          &reaches the shock; shorten sponge_width')
    else
       sponge_len  = 1.0d0
       sponge_x0   = 1.0d30
       sponge_rate = 0.0d0
    end if
    sponge_field = sponge_b
    if (x_start + shock_speed*time_max < xprobmin1 + 16.0d0*dx_finest .or. &
       x_start + shock_speed*time_max > xprobmax1 - 16.0d0*dx_finest) &
       call mpistop('shock_frame: with this shock_speed the shock leaves the &
       &domain before time_max')

    if (mype == 0) call print_shock(bmag, cs1, va1, r)
    call set_waves()

    ${GPU_UPDATE_DEVICE('rho1, u1, p1, bx, by1, rho2, u2, vy2, p2, by2, ux1, ux2')}$
    ${GPU_UPDATE_DEVICE('sponge_x0, sponge_len, sponge_rate, sponge_field')}$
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
  !> The same as in shock_wall and shock_rh.py.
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
    if (.not. found) call mpistop('shock_frame: no fast-shock solution of the &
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

  !> Summary of the shock and the sponge, in code and physical units
  subroutine print_shock(bmag, cs1, va1, r)
    double precision, intent(in) :: bmag, cs1, va1, r
    double precision :: vkms
    character(len=*), parameter :: f1 = '(2x,a32,es14.6)'
    character(len=*), parameter :: f2 = '(2x,a32,es14.6,a,f10.3,a)'

    vkms = unit_velocity*1.0d-5

    write(unitterm,'(a)') ' ------------- shock_frame: MHD fast shock in its own frame -------------'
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
    write(unitterm,f2) 'shock frame: inflow v_x = u1', u1, ' (', u1*vkms, ' km/s)'
    write(unitterm,f2) 'shock frame: outflow v_x = u2', u2, ' (', u2*vkms, ' km/s)'
    write(unitterm,f2) 'outflow v_y', vy2, ' (', vy2*vkms, ' km/s)'
    write(unitterm,f1) 'downstream fast Mach number', u2/cf2
    if (shock_speed /= 0.0d0) then
       write(unitterm,f2) 'shock speed (simulation frame)', shock_speed, ' (', &
          shock_speed*vkms, ' km/s)'
       write(unitterm,f1) 'cells it crosses per unit time', abs(shock_speed)/dx_finest
       write(unitterm,f1) 'shock starts at x', x_start
    else
       write(unitterm,f1) 'shock at x', x_start
    end if
    if (sponge_rate > 0.0d0) then
       write(unitterm,'(2x,a32,2es14.6)') 'sponge layer from x, to x', sponge_x0, &
          xprobmax1
       write(unitterm,f1) 'sponge rate at the boundary', sponge_rate
       write(unitterm,'(2x,a32,2x,a)') 'sponge relaxes', &
          merge('rho, v, p, B', 'rho, v, p   ', sponge_field)
       if (v_out > 0.0d0) then
          write(unitterm,f1) 'start-up error gone at t ~', (sponge_x0 - x_start)/v_out
       else
          write(unitterm,'(2x,a32,2x,a)') 'start-up error', 'stays: not carried out'
       end if
    else
       write(unitterm,'(2x,a32,2x,a)') 'sponge layer', 'none'
       if (v_out > 0.0d0) then
          write(unitterm,f1) 'start-up error gone at t ~', (xprobmax1 - x_start)/v_out
       else
          write(unitterm,'(2x,a32,2x,a)') 'start-up error', 'stays: not carried out'
       end if
    end if
    write(unitterm,'(a)') ' ------------------------------------------------------------------------'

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
       if (abs(wave_dir(n)) /= 1) call mpistop('shock_frame: wave_dir must be 1 or -1')
       ! the y and z extents must hold whole wavelengths: they are periodic
       do idir = 2, 3
          if (idir == 2) lt = xprobmax2 - xprobmin2
          if (idir == 3) lt = xprobmax3 - xprobmin3
          if (abs(wave_k(idir,n)*lt - anint(wave_k(idir,n)*lt)) > 1.0d-6) then
             if (mype == 0) write(unitterm,'(2(a,i0),a,es12.4)') ' shock_frame: &
                &wave ', n, ': wave_k(', idir, ') times the domain size is ', &
                wave_k(idir,n)*lt
             call mpistop('shock_frame: wave_k(2:3) must fit whole wavelengths &
                &in the periodic y and z extent')
          end if
       end do
       kv   = 2.0d0*dpi*wave_k(:,n)
       kmag = norm2(kv)
       if (kmag == 0.0d0) call mpistop('shock_frame: wave_k is zero')

       call upstream_eigenmode(wave_mode(n), kv, wave_dir(n), c, dq)
       if (all(dq == 0.0d0)) call mpistop('shock_frame: this wave_mode does not &
          &propagate along wave_k (Alfven and slow waves need k.B /= 0)')
       res = eigen_residual(kv, wave_dir(n)*c, dq)
       if (.not. res <= 1.0d-10) then
          if (mype == 0) write(unitterm,'(a,es10.2)') ' shock_frame: eigenvector &
             &residual', res
          call mpistop('shock_frame: the wave is not an eigenmode of the upstream &
             &plasma')
       end if
       wave_kvec(:,n) = kv
       wave_dq(:,n)   = wave_amp(n)*dq
       ub = [ux1, 0.0d0, 0.0d0]
       wave_omega(n) = dot_product(kv, ub) + wave_dir(n)*c*kmag

       ! group velocity along x, d omega/d k_x: the speed of the front
       dk = [1.0d-5*kmag, 0.0d0, 0.0d0]
       call upstream_eigenmode(wave_mode(n), kv + dk, wave_dir(n), cp, dqx)
       call upstream_eigenmode(wave_mode(n), kv - dk, wave_dir(n), cm, dqx)
       wave_vgx(n) = ux1 + wave_dir(n)*(cp*norm2(kv + dk) &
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
  !> k, e.g. Alfven and slow waves with k normal to B. The same as in
  !> shock_wall and shock_waves.py.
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
    write(unitterm,'(a)') ' ---------------- shock_frame: wave carried by the inflow ---------------'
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
    write(unitterm,f2) 'frequency, shock frame', wave_omega(n), ' (', &
       wave_omega(n)/unit_time, ' rad/s)'
    write(unitterm,f1) 'group velocity along x, shock frame', wave_vgx(n)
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
  !> qt: the inflow, velocity (ux1,0,0), plus the waves it carries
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
    q(2) = ux1 + amp*wave_dq(2,1)
    q(3) = amp*wave_dq(3,1)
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

  !> The sponge layer: relax the plasma beyond sponge_x0 to the exact
  !> downstream state at the rate sponge_rate s**2, s = (x - sponge_x0)/
  !> sponge_len. The change over the (sub)step, 1 - exp(-rate qdt) times
  !> the distance to the target, is stable at any rate. Without
  !> sponge_field the target has the cell's own field: density, momentum and
  !> energy go to those of the downstream flow in that field, and the field
  !> itself is not touched.
  subroutine addsource_usr(qdt, qt, wCT, wCTprim, wnew, x, split)
    ${GPU_ROUTINE_SEQ()}$
    double precision, intent(in)    :: qdt, qt, wCT(nw_phys), wCTprim(nw_phys)
    double precision, intent(inout) :: wnew(nw_phys)
    double precision, intent(in)    :: x(1:ndim)
    logical, intent(in)             :: split
    ! .. local ..
    double precision :: s, f, q(8), wref(nw_phys)

    if (x(1) <= sponge_x0) return
    s = min((x(1) - sponge_x0)/sponge_len, 1.0d0)
    f = 1.0d0 - exp(-sponge_rate*s**2*qdt)

    q(1) = rho2
    q(2) = ux2
    q(3) = vy2
    q(4) = 0.0d0
    q(5) = p2
    if (sponge_field) then
       q(6) = bx
       q(7) = by2
       q(8) = 0.0d0
    else
       q(6) = wCT(mag(1))
       q(7) = wCT(mag(2))
       q(8) = wCT(mag(3))
    end if
    call prim_to_cons(q, wref)

    wnew(rho_)    = wnew(rho_)    + f*(wref(rho_)    - wCT(rho_))
    wnew(mom(1))  = wnew(mom(1))  + f*(wref(mom(1))  - wCT(mom(1)))
    wnew(mom(2))  = wnew(mom(2))  + f*(wref(mom(2))  - wCT(mom(2)))
    wnew(mom(3))  = wnew(mom(3))  + f*(wref(mom(3))  - wCT(mom(3)))
    wnew(e_)      = wnew(e_)      + f*(wref(e_)      - wCT(e_))
    if (sponge_field) then
       wnew(mag(1)) = wnew(mag(1)) + f*(wref(mag(1)) - wCT(mag(1)))
       wnew(mag(2)) = wnew(mag(2)) + f*(wref(mag(2)) - wCT(mag(2)))
       wnew(mag(3)) = wnew(mag(3)) + f*(wref(mag(3)) - wCT(mag(3)))
    end if

  end subroutine addsource_usr

  !> The initial state: the exact jump at x_start, with the primitive
  !> variables blended over a tanh of shock_width cells; the upstream side
  !> carries the wave, if any. Several waves have initonegrid_waves.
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
    integer          :: ix1, ix2, ix3

    qd = [rho2, ux2, vy2, 0.0d0, p2, bx, by2, 0.0d0]
    do ix3 = ixmin3, ixmax3
       do ix2 = ixmin2, ixmax2
          do ix1 = ixmin1, ixmax1
             x_loc(1:ndim) = x(ix1,ix2,ix3,1:ndim)
             ! the downstream fraction: a step, or a tanh over shock_width cells
             if (shock_width <= 0.0d0) then
                f = merge(1.0d0, 0.0d0, x_loc(1) > x_start)
             else
                f = 0.5d0*(1.0d0 + tanh((x_loc(1) - x_start)/(shock_width*dx_finest)))
             end if
             call first_wave(x_loc, 0.0d0, qu)
             q = (1.0d0 - f)*qu + f*qd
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

    qd = [rho2, ux2, vy2, 0.0d0, p2, bx, by2, 0.0d0]
    do ix3 = ixmin3, ixmax3
       do ix2 = ixmin2, ixmax2
          do ix1 = ixmin1, ixmax1
             x_loc(1:ndim) = x(ix1,ix2,ix3,1:ndim)
             if (shock_width <= 0.0d0) then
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

  !> At time_max, write the profile along x (write_profile) and compare the
  !> solution with the exact steady state (check_rh), stopping the run if
  !> they differ by more than rh_tol or the shock has drifted by more than
  !> drift_tol cells.
  !>
  !> The shock position is xprobmin1 + the integral of (rho2 - rho)/(rho2 -
  !> rho1) from xprobmin1 to 4 cells behind x_start, which is exact for a
  !> step and the centre of a symmetric smeared profile. The downstream
  !> region runs from 8 cells behind the shock to the sponge, the upstream
  !> one from the inflow to 8 cells before the shock; in both, every cell
  !> must be within rh_tol of the exact state (velocities relative to u1,
  !> fields to |B1|). In a steady state the flux is the same everywhere
  !> outside the sponge, so the downstream state is the exact one to
  !> round-off once the start-up error has left; what is left at time_max
  !> is that error, or waves the sponge reflected.
  !>
  !> With waves in the inflow the downstream carries them, so check_wave
  !> replaces the comparison with the steady state.
  subroutine check_shock(iit, qt)
    use mod_comm_lib, only: mpistop
    integer, intent(in)          :: iit
    double precision, intent(in) :: qt
    ! .. local ..
    integer, parameter :: nq = 8      ! rho, v1, v2, v3, p, b1, b2, b3
    double precision   :: xa, xb, ua, ub, dv, xs_t, xs_num, drift
    double precision   :: q(nq), ed(nq), eu(nq), sd(nq), su(nq)
    double precision   :: loc(4*nq), glob(4*nq), cnt(2), cntg(2)
    double precision   :: err_d(nq), err_u(nq), avg_d(nq), avg_u(nq)
    character(len=4)   :: qname(nq) = ['rho ', 'v_x ', 'v_y ', 'v_z ', &
                                       'p   ', 'B_x ', 'B_y ', 'B_z ']
    integer            :: iigrid, igrid, ix1, ix2, ix3, k
    logical, save      :: done = .false.

    if (done .or. qt < time_max) return
    done = .true.

    ${GPU_UPDATE_HOST('bg(1)%w')}$
    call sync_positions_host()

    if (write_profile) call write_profile_x(qt)
    if (.not. check_rh) return

    xs_t   = x_start + shock_speed*qt
    xs_num = shock_position(xs_t + 4.0d0*dx_finest)
    drift  = (xs_num - xs_t)/dx_finest

    if (nwaves > 0) then
       ! the downstream state carries the waves
       call check_wave(qt, xs_t, drift)
       return
    end if

    xa = xs_t + 8.0d0*dx_finest
    xb = min(sponge_x0, xprobmax1)
    ua = xprobmin1
    ub = xs_t - 8.0d0*dx_finest
    if (xb - xa < 16.0d0*dx_finest .or. ub - ua < 16.0d0*dx_finest) &
       call mpistop('shock_frame: no room to check the downstream or the &
       &upstream state; move x_shock0 or shorten sponge_width')

    ed = [rho2, ux2, vy2, 0.0d0, p2, bx, by2, 0.0d0]
    eu = [rho1, ux1, 0.0d0, 0.0d0, p1, bx, by1, 0.0d0]
    sd = [rho2, u1, u1, u1, p2, sqrt(bx**2 + by1**2), sqrt(bx**2 + by1**2), &
          sqrt(bx**2 + by1**2)]
    su = sd
    su(1) = rho1
    su(5) = p1

    ! loc = [max error downstream, upstream, sum of q downstream, upstream]
    loc = 0.0d0
    cnt = 0.0d0
    do iigrid = 1, igridstail
       igrid = igrids(iigrid)
       dv = rnode(rpdx1_,igrid)*rnode(rpdx2_,igrid)*rnode(rpdx3_,igrid)
       associate(w => ps(igrid)%w, x => ps(igrid)%x)
       do ix3 = ixMlo3, ixMhi3
          do ix2 = ixMlo2, ixMhi2
             do ix1 = ixMlo1, ixMhi1
                call cell_primitive(w(ix1,ix2,ix3,1:nw_phys), q)
                if (x(ix1,ix2,ix3,1) >= xa .and. x(ix1,ix2,ix3,1) <= xb) then
                   loc(1:nq) = max(loc(1:nq), abs(q - ed)/sd)
                   loc(2*nq+1:3*nq) = loc(2*nq+1:3*nq) + q*dv
                   cnt(1) = cnt(1) + dv
                end if
                if (x(ix1,ix2,ix3,1) >= ua .and. x(ix1,ix2,ix3,1) <= ub) then
                   loc(nq+1:2*nq) = max(loc(nq+1:2*nq), abs(q - eu)/su)
                   loc(3*nq+1:4*nq) = loc(3*nq+1:4*nq) + q*dv
                   cnt(2) = cnt(2) + dv
                end if
             end do
          end do
       end do
       end associate
    end do
    call MPI_ALLREDUCE(loc(1:2*nq), glob(1:2*nq), 2*nq, MPI_DOUBLE_PRECISION, &
       MPI_MAX, icomm, ierrmpi)
    call MPI_ALLREDUCE(loc(2*nq+1:4*nq), glob(2*nq+1:4*nq), 2*nq, &
       MPI_DOUBLE_PRECISION, MPI_SUM, icomm, ierrmpi)
    call MPI_ALLREDUCE(cnt, cntg, 2, MPI_DOUBLE_PRECISION, MPI_SUM, icomm, ierrmpi)
    err_d = glob(1:nq)
    err_u = glob(nq+1:2*nq)
    avg_d = glob(2*nq+1:3*nq)/cntg(1)
    avg_u = glob(3*nq+1:4*nq)/cntg(2)

    if (mype == 0) then
       write(unitterm,'(a,es12.4,a,i0)') ' shock_frame: steady-state check &
          &at t =', qt, ', it = ', iit
       write(unitterm,'(2x,a,2es14.6,a,f9.4,a)') 'shock position: measured, &
          &exact', xs_num, xs_t, ' (drift', drift, ' cells)'
       write(unitterm,'(2x,a,f8.4,a,f8.4,a,f8.4,a,f8.4,a)') 'downstream x in [', &
          xa, ',', xb, '], upstream x in [', ua, ',', ub, ']'
       write(unitterm,'(2x,a4,2(3x,a12,1x,a12,1x,a9))') 'q', &
          'downstream', 'exact', 'max.err', 'upstream', 'exact', 'max.err'
       do k = 1, nq
          write(unitterm,'(2x,a4,2(3x,es12.5,1x,es12.5,1x,es9.2))') &
             qname(k), avg_d(k), ed(k), err_d(k), avg_u(k), eu(k), err_u(k)
       end do
    end if

    if (maxval(err_d) > rh_tol .or. maxval(err_u) > rh_tol .or. &
       abs(drift) > drift_tol) then
       if (mype == 0) write(unitterm,'(a,es10.3,a,f6.3,a)') ' shock_frame: a &
          &cell differs from the steady state by more than rh_tol =', rh_tol, &
          ', or the shock drifted by more than drift_tol =', drift_tol, ' cells'
       call mpistop('shock_frame: steady-state check failed')
    end if
    if (mype == 0) write(unitterm,'(a)') ' shock_frame: steady-state check passed'

  end subroutine check_shock

  !> Mean shock position over y and z (host data): xprobmin1 plus the
  !> integral of (rho2 - rho)/(rho2 - rho1) from xprobmin1 to xa
  double precision function shock_position(xa) result(xs)
    double precision, intent(in) :: xa
    ! .. local ..
    double precision :: loc, glob, dv, area
    integer          :: iigrid, igrid, ix1, ix2, ix3

    area = (xprobmax2 - xprobmin2)*(xprobmax3 - xprobmin3)
    loc = 0.0d0
    do iigrid = 1, igridstail
       igrid = igrids(iigrid)
       dv = rnode(rpdx1_,igrid)*rnode(rpdx2_,igrid)*rnode(rpdx3_,igrid)
       associate(w => ps(igrid)%w, x => ps(igrid)%x)
       do ix3 = ixMlo3, ixMhi3
          do ix2 = ixMlo2, ixMhi2
             do ix1 = ixMlo1, ixMhi1
                if (x(ix1,ix2,ix3,1) < xa) loc = loc + &
                   (rho2 - w(ix1,ix2,ix3,rho_))/(rho2 - rho1)*dv
             end do
          end do
       end do
       end associate
    end do
    call MPI_ALLREDUCE(loc, glob, 1, MPI_DOUBLE_PRECISION, MPI_SUM, icomm, &
       ierrmpi)
    xs = xprobmin1 + glob/area

  end function shock_position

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
  !>   wave_tol.
  !> - error: the full difference, damping and phase included. Must stay
  !>   below 0.5, which catches a wave injected with the wrong phase,
  !>   frequency or amplitude.
  !>
  !> The strongest wave sets both. So each wave is also fitted with its own
  !> amplitude and phase, all of them together (least squares over the
  !> region), and must come out within 0.5 of the exact one, relative to it.
  !>
  !> The shock must also be within drift_tol cells of x_shock0 (the waves'
  !> density makes that measure uncertain by about 0.1 cell).
  subroutine check_wave(qt, xs_t, drift)
    use mod_comm_lib, only: mpistop
    double precision, intent(in) :: qt, xs_t, drift
    ! .. local ..
    integer, parameter :: nq = 8
    double precision, parameter :: err_max = 0.5d0
    double precision   :: xa, xb, amp, q(nq), qe(nq), q0(nq), scale(nq)
    double precision   :: r(nq,nwaves), e(nq,nwaves), dn(nq), err(nq), res(nq)
    double precision   :: loc(2*nq+1), glob(2*nq+1), env, ph
    ! the fit: the waves' cos and sin parts in a cell, the normal equations
    double precision   :: f(nq,2*nwaves), a(2*nwaves,2*nwaves+1)
    double precision   :: aloc(2*nwaves,2*nwaves+1), c(2*nwaves), err_w(nwaves)
    character(len=4)   :: qname(nq) = ['rho ', 'v_x ', 'v_y ', 'v_z ', &
                                       'p   ', 'B_x ', 'B_y ', 'B_z ']
    integer            :: iigrid, igrid, ix1, ix2, ix3, k, n, nb

    xa  = xprobmin1
    xb  = min(xs_t - 8.0d0*dx_finest, minval(wave_x0(1:nwaves) &
       + wave_vgx(1:nwaves)*qt - 3.0d0*wave_w(1:nwaves)))
    if (xb - xa < 16.0d0*dx_finest) call mpistop('shock_frame: at time_max no &
       &upstream region is left to check the wave; move x_shock0 or the &
       &wave_front, or check_rh = F')

    q0  = [rho1, ux1, 0.0d0, 0.0d0, p1, bx, by1, 0.0d0]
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
       write(unitterm,'(a,es12.4,a,f8.4,a,f8.4,a,i0,a)') ' shock_frame: wave check &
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
       write(unitterm,'(2x,a,f9.4,a)') 'shock drift from its exact position:', &
          drift, ' cells'
    end if
    if (maxval(res) > wave_tol .or. maxval(err) > err_max .or. &
       .not. maxval(err_w) <= err_max .or. abs(drift) > drift_tol) then
       if (mype == 0) write(unitterm,'(a,es10.3,a,f4.2,a,f6.3,a)') ' shock_frame: &
          &the upstream perturbation is not the incident eigenmodes to wave_tol =', &
          wave_tol, ', it or one of the waves is off by more than ', err_max, &
          ', or the shock drifted by more than drift_tol =', drift_tol, ' cells'
       call mpistop('shock_frame: wave check failed')
    end if
    if (mype == 0) write(unitterm,'(a)') ' shock_frame: wave check passed'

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

end module mod_usr
