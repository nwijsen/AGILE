#:mute
#:include "mod_gpu_directives.fpp"
#:endmute

!> One linear wave in a uniform plasma, in a periodic box: the numerical
!> damping and dispersion of the scheme without a shock (see README.md).
!>
!> The primitive state (rho, v1, v2, v3, p, b1, b2, b3) starts as
!>   q(x) = q0 + dq cos(2 pi wave_k.x),
!> q0 and dq from &usr_list; make_pars.py puts an eigenvector of the
!> linearised equations in dq. The box must hold whole wavelengths along
!> every axis.
!>
!> Every fourier_dt the run appends a line to <base_filename>_fourier.txt:
!> the time, then for each primitive variable and psi its mean, its
!> variance, and its Fourier components at wave_k, 2 wave_k and 3 wave_k
!> (2/N sum_cells q exp(-i n 2 pi wave_k.x), real and imaginary parts).
!> That is all damping.py needs, so a run writes no snapshots but the first
!> and the last.
module mod_usr
  use mod_agile
  use mod_physics

  implicit none

  !> the uniform background, primitive (rho, v1, v2, v3, p, b1, b2, b3)
  double precision :: q0(8) = [1.0d0, 0.0d0, 0.0d0, 0.0d0, 1.0d0, 1.0d0, &
     0.0d0, 0.0d0]
  !> the perturbation: q = q0 + dq cos(2 pi wave_k.x)
  double precision :: dq(8) = 0.0d0
  !> wave vector over 2 pi
  double precision :: wave_k(3) = [1.0d0, 0.0d0, 0.0d0]
  !> time between two lines of <base_filename>_fourier.txt
  double precision :: fourier_dt = 0.01d0

  !> variables sampled (the 8 primitives and psi) and harmonics of wave_k
  integer, parameter :: nv = 9, nh = 3

contains

  !> Read the &usr_list namelist from every par file given on the command line
  subroutine params_read_user(files)
    use mod_global_parameters, only: unitpar
    character(len=*), dimension(:), intent(in) :: files
    integer :: n
    namelist /usr_list/ q0, dq, wave_k, fourier_dt

    do n = 1, size(files)
       open(unitpar, file=trim(files(n)), status='old')
       read(unitpar, usr_list, end=111)
111    close(unitpar)
    end do

  end subroutine params_read_user

  subroutine usr_init()

    call params_read_user(par_files)
    usr_init_one_grid  => initonegrid_usr
    usr_process_global => fourier_sample

    call phys_activate()

  end subroutine usr_init

  subroutine initonegrid_usr(ixGmin1,ixGmin2,ixGmin3,ixGmax1,ixGmax2,ixGmax3,&
     ixmin1,ixmin2,ixmin3,ixmax1,ixmax2,ixmax3,w,x)
    integer, intent(in)             :: ixGmin1,ixGmin2,ixGmin3,ixGmax1,ixGmax2,&
       ixGmax3, ixmin1,ixmin2,ixmin3,ixmax1,ixmax2,ixmax3
    double precision, intent(in)    :: x(ixGmin1:ixGmax1,ixGmin2:ixGmax2,&
       ixGmin3:ixGmax3,1:ndim)
    double precision, intent(inout) :: w(ixGmin1:ixGmax1,ixGmin2:ixGmax2,&
       ixGmin3:ixGmax3,1:nw)
    ! .. local ..
    double precision :: q(8)
    integer          :: ix1, ix2, ix3

    do ix3 = ixmin3, ixmax3
       do ix2 = ixmin2, ixmax2
          do ix1 = ixmin1, ixmax1
             q = q0 + dq*cos(2.0d0*dpi*sum(wave_k*x(ix1,ix2,ix3,1:3)))
             w(ix1,ix2,ix3,:)      = 0.0d0
             w(ix1,ix2,ix3,rho_)   = q(1)
             w(ix1,ix2,ix3,mom(1)) = q(1)*q(2)
             w(ix1,ix2,ix3,mom(2)) = q(1)*q(3)
             w(ix1,ix2,ix3,mom(3)) = q(1)*q(4)
             w(ix1,ix2,ix3,mag(1)) = q(6)
             w(ix1,ix2,ix3,mag(2)) = q(7)
             w(ix1,ix2,ix3,mag(3)) = q(8)
             w(ix1,ix2,ix3,e_)     = q(5)/(mhd_gamma - 1.0d0) &
                + 0.5d0*q(1)*sum(q(2:4)**2) + 0.5d0*sum(q(6:8)**2)
          end do
       end do
    end do

  end subroutine initonegrid_usr

  !> Every fourier_dt: the moments and Fourier components described at the
  !> top, summed over the interior cells of every block (cell centres from
  !> rnode, which the host always has) and written by rank 0.
  subroutine fourier_sample(iit, qt)
    integer, intent(in)          :: iit
    double precision, intent(in) :: qt
    ! .. local ..
    integer, parameter :: nsum = 2*nv + 2*nv*nh + 1
    double precision, save :: t_next = 0.0d0
    double precision :: loc(nsum), glob(nsum), q(nv), x(3), ph, ncell
    integer          :: iigrid, igrid, ix1, ix2, ix3, ih, off, unit
    logical, save    :: first = .true.

    if (qt < t_next - 1.0d-9*fourier_dt) return
    t_next = (aint(qt/fourier_dt + 1.0d-6) + 1.0d0)*fourier_dt

    ${GPU_UPDATE_HOST('bg(1)%w')}$

    loc = 0.0d0
    do iigrid = 1, igridstail
       igrid = igrids(iigrid)
       associate(w => ps(igrid)%w)
       do ix3 = ixMlo3, ixMhi3
          x(3) = rnode(rpxmin3_,igrid) + (dble(ix3 - ixMlo3) + 0.5d0) &
             *rnode(rpdx3_,igrid)
          do ix2 = ixMlo2, ixMhi2
             x(2) = rnode(rpxmin2_,igrid) + (dble(ix2 - ixMlo2) + 0.5d0) &
                *rnode(rpdx2_,igrid)
             do ix1 = ixMlo1, ixMhi1
                x(1) = rnode(rpxmin1_,igrid) + (dble(ix1 - ixMlo1) + 0.5d0) &
                   *rnode(rpdx1_,igrid)
                q(1)   = w(ix1,ix2,ix3,rho_)
                q(2:4) = w(ix1,ix2,ix3,mom(1:3))/q(1)
                q(6:8) = w(ix1,ix2,ix3,mag(1:3))
                q(5)   = (mhd_gamma - 1.0d0)*(w(ix1,ix2,ix3,e_) &
                   - 0.5d0*q(1)*sum(q(2:4)**2) - 0.5d0*sum(q(6:8)**2))
                q(9)   = w(ix1,ix2,ix3,psi_)
                ph = 2.0d0*dpi*sum(wave_k*x)
                loc(1:nv)        = loc(1:nv) + q
                loc(nv+1:2*nv)   = loc(nv+1:2*nv) + q**2
                do ih = 1, nh
                   off = 2*nv + 2*nv*(ih - 1)
                   loc(off+1:off+nv)      = loc(off+1:off+nv) + q*cos(ih*ph)
                   loc(off+nv+1:off+2*nv) = loc(off+nv+1:off+2*nv) - q*sin(ih*ph)
                end do
                loc(nsum) = loc(nsum) + 1.0d0
             end do
          end do
       end do
       end associate
    end do
    call MPI_REDUCE(loc, glob, nsum, MPI_DOUBLE_PRECISION, MPI_SUM, 0, icomm, &
       ierrmpi)
    if (mype /= 0) return

    ncell = glob(nsum)
    glob(1:nv)             = glob(1:nv)/ncell
    glob(nv+1:2*nv)        = glob(nv+1:2*nv)/ncell - glob(1:nv)**2
    glob(2*nv+1:nsum-1)    = 2.0d0*glob(2*nv+1:nsum-1)/ncell
    if (first) then
       open(newunit=unit, file=trim(base_filename)//'_fourier.txt', &
          status='replace')
       write(unit,'(a)') '# t, then for rho v1 v2 v3 p b1 b2 b3 psi: means, '// &
          'variances, and for n = 1, 2, 3 the Fourier components at n wave_k '// &
          '(9 real parts, 9 imaginary parts)'
       first = .false.
    else
       open(newunit=unit, file=trim(base_filename)//'_fourier.txt', &
          status='old', position='append')
    end if
    write(unit,'(*(1x,es24.16e3))') qt, glob(1:nsum-1)
    close(unit)

  end subroutine fourier_sample

end module mod_usr
