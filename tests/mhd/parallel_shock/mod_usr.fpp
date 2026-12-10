#:mute
#:include "mod_gpu_directives.fpp"
#:endmute

!> A fast MHD shock driven by an inflow against a wall, with density noise
!> in the inflow: the test that 'hlld_blend' keeps the rows of cells behind
!> a parallel shock from decoupling into density streaks (doc/par.md).
!>
!> The upstream plasma (rho1 = p1 = 1, field b1 at theta_bn to the normal x)
!> enters at min1 ('special') and stops at a no-slip, perfectly conducting
!> wall at max1, so a fast shock of Alfven Mach number mach_a runs back
!> toward the inflow, from the exact Rankine-Hugoniot jump at x_shock0 (a
!> tanh over shock_width cells). The frame is the downstream rest frame; the
!> inflow is (vin,-vy2,0). Its density carries relative noise noise_amp, one
!> random number per cell of its Lagrangian position.
!>
!> check_stripes takes, at time_max, the rms over y and z of rho in each
!> column of cells, averaged over the columns 8 to 40 cells behind the exact
!> shock and relative to rho2, and stops the run (so the test fails) above
!> stripe_tol.
module mod_usr
  use mod_agile
  use mod_physics

  implicit none

  !> Upstream field strength (rho1 = p1 = 1, so beta = 2/b1**2)
  double precision :: b1 = 1.119372d0
  !> Angle between the upstream field and the shock normal x (degrees)
  double precision :: theta_bn = 0.0d0
  !> Alfven Mach number of the shock in the upstream frame
  double precision :: mach_a = 6.0d0
  !> Where the shock starts; the plasma between it and the wall is at rest
  double precision :: x_shock0 = 0.875d0
  !> Width of the initial tanh, in cells
  double precision :: shock_width = 0.75d0
  !> Relative density noise in the inflow
  double precision :: noise_amp = 1.0d-3
  !> Largest transverse density noise behind the shock, relative to rho2
  double precision :: stripe_tol = 1.0d-3

  ! upstream state and inflow (used on the device by the inflow boundary)
  double precision :: rho1, p1, vin, vy2, bx, by1
  ${GPU_DECLARE_CREATE('rho1, p1, vin, vy2, bx, by1')}$
  ! the noise and its lattice, one cell
  double precision :: noise_dx = 1.0d0
  ${GPU_DECLARE_CREATE('noise_amp, noise_dx')}$
  ! downstream state, shock speed u2 (wall frame) and u1 (upstream frame)
  double precision :: rho2, p2, by2, u1, u2

contains

  subroutine usr_init()

    call params_read_user(par_files)

    usr_set_parameters => set_shock_parameters
    usr_init_one_grid  => initonegrid_usr
    usr_special_bc     => specialbound_usr
    usr_process_global => check_stripes

    call phys_activate()

  end subroutine usr_init

  !> Read the &usr_list namelist from every par file given on the command line
  subroutine params_read_user(files)
    use mod_global_parameters, only: unitpar
    character(len=*), dimension(:), intent(in) :: files
    integer :: n
    namelist /usr_list/ b1, theta_bn, mach_a, x_shock0, shock_width, &
       noise_amp, stripe_tol

    do n = 1, size(files)
       open(unitpar, file=trim(files(n)), status='old')
       read(unitpar, usr_list, end=111)
111    close(unitpar)
    end do

  end subroutine params_read_user

  !> Upstream and downstream states. Runs after read_par_files, so mhd_gamma
  !> and the domain are known.
  subroutine set_shock_parameters()
    use mod_comm_lib, only: mpistop
    double precision :: theta, cs1, va1, ca, cf1, r

    if (ndir /= 3) call mpistop('parallel_shock needs ndir = 3')
    if (refine_max_level /= 1) call mpistop('parallel_shock: uniform grid only')

    rho1  = 1.0d0
    p1    = 1.0d0
    theta = theta_bn*dpi/180.0d0
    bx    = b1*cos(theta)
    by1   = b1*sin(theta)
    ! exactly parallel or perpendicular, without round-off in the other component
    if (abs(cos(theta)) < 1.0d-12) bx  = 0.0d0
    if (abs(sin(theta)) < 1.0d-12) by1 = 0.0d0

    ! fast magnetosonic speed along the normal
    cs1 = sqrt(mhd_gamma*p1/rho1)
    va1 = b1/sqrt(rho1)
    ca  = cs1**2 + va1**2
    cf1 = sqrt(0.5d0*(ca + sqrt(ca**2 - 4.0d0*cs1**2*bx**2/rho1)))
    u1 = mach_a*va1
    if (u1 <= cf1*(1.0d0 + 1.0d-6)) &
       call mpistop('parallel_shock: mach_a too low for a fast shock at this theta_bn')

    call solve_rh(mhd_gamma, rho1, p1, bx, by1, u1, r, u2, by2, vy2, p2)
    rho2 = r*rho1
    vin  = u1 - u2
    noise_dx = (xprobmax1 - xprobmin1)/dble(domain_nx1)

    if (mype == 0) write(unitterm,'(a,4es14.6)') &
       ' parallel_shock: rho2/rho1, p2/p1, shock speed, inflow speed', &
       r, p2/p1, u2, vin

    ${GPU_UPDATE_DEVICE('rho1, p1, vin, vy2, bx, by1')}$
    ${GPU_UPDATE_DEVICE('noise_amp, noise_dx')}$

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
    if (.not. found) call mpistop('parallel_shock: no fast-shock solution of &
       &the Rankine-Hugoniot relations')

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

  !> A random number in [-1, 1] for the cell of the Lagrangian position
  !> (xl, yl): a hash of its indices, the same on every rank and at any time
  pure double precision function cell_noise(xl, yl) result(r)
    ${GPU_ROUTINE_SEQ()}$
    double precision, intent(in) :: xl, yl
    double precision :: h

    h = sin(12.9898d0*dble(floor(xl/noise_dx)) &
            + 78.233d0*dble(floor(yl/noise_dx)))*43758.5453d0
    r = 2.0d0*(h - floor(h)) - 1.0d0

  end function cell_noise

  !> Primitive upstream state (rho, v1, v2, v3, p, b1, b2, b3) at x and time
  !> qt: the inflow, with its density noise frozen into the plasma
  pure subroutine upstream_prim(x, qt, q)
    ${GPU_ROUTINE_SEQ()}$
    double precision, intent(in)  :: x(1:ndim), qt
    double precision, intent(out) :: q(8)

    q(1) = rho1*(1.0d0 + noise_amp*cell_noise(x(1) - vin*qt, x(2) + vy2*qt))
    q(2) = vin
    q(3) = -vy2
    q(4) = 0.0d0
    q(5) = p1
    q(6) = bx
    q(7) = by1
    q(8) = 0.0d0

  end subroutine upstream_prim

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

  !> The exact jump at x_shock0, the primitive variables blended over a tanh
  !> of shock_width cells; the upstream side carries the noise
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

    qd = [rho2, 0.0d0, 0.0d0, 0.0d0, p2, bx, by2, 0.0d0]
    do ix3 = ixmin3, ixmax3
       do ix2 = ixmin2, ixmax2
          do ix1 = ixmin1, ixmax1
             x_loc(1:ndim) = x(ix1,ix2,ix3,1:ndim)
             f = 0.5d0*(1.0d0 + tanh((x_loc(1) - x_shock0)/(shock_width*noise_dx)))
             call upstream_prim(x_loc, 0.0d0, qu)
             q = (1.0d0 - f)*qu + f*qd
             call prim_to_cons(q, wloc)
             w(ix1,ix2,ix3,1:nw_phys) = wloc(1:nw_phys)
          end do
       end do
    end do

  end subroutine initonegrid_usr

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

  !> At time_max: the transverse density noise behind the shock, the rms
  !> over y and z of rho in each column of cells, averaged over the columns
  !> 8 to 40 cells behind the exact shock position x_shock0 - u2 t, relative
  !> to rho2. It is printed, and the run stops if it exceeds stripe_tol.
  subroutine check_stripes(iit, qt)
    use mod_comm_lib, only: mpistop
    integer, intent(in)          :: iit
    double precision, intent(in) :: qt
    ! .. local ..
    double precision, allocatable :: s(:,:), sg(:,:)
    double precision :: dx, xs, rho, var, stripes
    integer          :: iigrid, igrid, ix1, ix2, ix3, i, i0, i1, ncol
    logical, save    :: done = .false.

    if (done .or. qt < time_max) return
    done = .true.
    ${GPU_UPDATE_HOST('bg(1)%w')}$

    ! per column of cells (global index along x): count, sum of rho, of rho**2
    dx = (xprobmax1 - xprobmin1)/dble(domain_nx1)
    allocate(s(3, domain_nx1), sg(3, domain_nx1))
    s = 0.0d0
    do iigrid = 1, igridstail
       igrid = igrids(iigrid)
       do ix1 = ixMlo1, ixMhi1
          i = nint((rnode(rpxmin1_,igrid) - xprobmin1)/dx) + ix1 - ixMlo1 + 1
          do ix3 = ixMlo3, ixMhi3
             do ix2 = ixMlo2, ixMhi2
                rho = ps(igrid)%w(ix1,ix2,ix3,rho_)
                s(1,i) = s(1,i) + 1.0d0
                s(2,i) = s(2,i) + rho
                s(3,i) = s(3,i) + rho**2
             end do
          end do
       end do
    end do
    call MPI_ALLREDUCE(s, sg, size(s), MPI_DOUBLE_PRECISION, MPI_SUM, icomm, ierrmpi)

    xs = x_shock0 - u2*qt
    i0 = max(1, int((xs - xprobmin1)/dx) + 9)
    i1 = min(domain_nx1, int((xs - xprobmin1)/dx) + 40)
    stripes = 0.0d0
    ncol = 0
    do i = i0, i1
       var = sg(3,i)/sg(1,i) - (sg(2,i)/sg(1,i))**2
       stripes = stripes + sqrt(max(var, 0.0d0))
       ncol = ncol + 1
    end do
    if (ncol == 0) call mpistop('parallel_shock: no columns behind the shock')
    stripes = stripes/dble(ncol)/rho2

    if (mype == 0) then
       write(unitterm,'(a,es12.4,a,es10.2,a,i3,a)') &
          ' parallel_shock: transverse density noise behind the shock', stripes, &
          ' (stripe_tol', stripe_tol, ',', ncol, ' columns)'
       flush(unitterm)
    end if
    if (stripes > stripe_tol) &
       call mpistop('parallel_shock: odd-even striations behind the shock')

  end subroutine check_stripes

end module mod_usr
