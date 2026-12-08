!!*************************************************************************
!!
!!  Blit - An open-source library for block iterative sparse linear solvers
!!
!!  Copyright 2011,2020 Qianqian Fang <q.fang at neu.edu>
!!
!!  URL: http://blit.sourceforge.net
!!
!!  License:
!!      BSD or LGPL or GPL, see LICENSE_*.txt for more details
!!
!!*************************************************************************

!==========================================================================
!>\brief Module for Block Quasi-Minimal-Residual (BLQMR) algorithm
!==========================================================================

#define MTYPEID_REAL    1
#define MTYPEID_COMPLEX 2

#ifdef NO_UMFPACK
! Stub type matching ILUPcond memory layout so BLQMRSolver is binary-compatible
module blit_ilupcond_stub
        use iso_c_binding, only: c_int,c_double,c_ptr,c_null_ptr
        implicit none
        type, bind(c) :: ILUPcondStub
                integer(c_int) :: n, nz, status, iscomplex
                type(c_ptr) :: numeric = c_null_ptr
                type(c_ptr) :: symbolic = c_null_ptr
                real(c_double),dimension(20) :: control
        end type ILUPcondStub
end module blit_ilupcond_stub
#endif

module blit_blqmr_real
        use iso_c_binding, only: c_char,c_size_t,c_int,c_double,c_ptr,c_null_ptr,c_loc,c_f_pointer,c_associated
        use blit_precision
#ifdef NO_UMFPACK
        use blit_ilupcond_stub
#else
        use blit_ilupcond
#endif
        use blit_sparseutil_real
        use blit_matrixutil_real

        implicit none

        private
        public :: BLQMRSolver, BLQMRCreate, BLQMRDestroy, BLQMRPrep, &
                  BLQMRSolve, BLQMRSolveOMP, BLQMRPrint
        interface BLQMRCreate; module procedure BLQMROnCreate; end interface
        interface BLQMRDestroy; module procedure BLQMROnDestroy; end interface

        type, bind(c) :: BLQMRSolver
                integer(c_int) :: n, nrhs, maxit, state, flag, iter, isquasires, debug
                integer(c_int) :: pcond_type  ! 0=none, 1=ILU-left, 2=ILU-split, 3=Jacobi-split
                integer(c_int) :: nblock      ! block size for OpenMP parallelism
#ifdef NO_UMFPACK
                type (ILUPcondStub) :: ilu
#else
                type (ILUPcond) :: ilu
#endif
                real(c_double) :: qtol, droptol, res, relres
                type(c_ptr) :: jdiag = c_null_ptr   ! Jacobi: sqrt of the diagonal, n values of this solver (BLQMRPrep)
        end type BLQMRSolver
save


contains

#define MTYPE       real
#define MTYPEID     MTYPEID_REAL
#include "blit_blqmr_sub.f90"
#undef MTYPEID
#undef MTYPE

end module blit_blqmr_real

!--------------------------------------------------------------------------
!>\class blit_blqmr_complex
!>\brief Block QMR Solver - for complex systems
!--------------------------------------------------------------------------

module blit_blqmr_complex
        use iso_c_binding, only: c_char,c_size_t,c_int,c_double,c_ptr,c_null_ptr,c_loc,c_f_pointer,c_associated
        use blit_precision
#ifdef NO_UMFPACK
        use blit_ilupcond_stub
#else
        use blit_ilupcond
#endif
        use blit_sparseutil_complex
        use blit_matrixutil_complex

        implicit none

        private
        public :: BLQMRSolver, BLQMRCreate, BLQMRDestroy, BLQMRPrep, &
                  BLQMRSolve, BLQMRSolveOMP, BLQMRPrint
        interface BLQMRCreate; module procedure BLQMROnCreate; end interface
        interface BLQMRDestroy; module procedure BLQMROnDestroy; end interface

        type, bind(c) :: BLQMRSolver
                integer(c_int) :: n, nrhs, maxit, state, flag, iter, isquasires, debug
                integer(c_int) :: pcond_type
                integer(c_int) :: nblock
#ifdef NO_UMFPACK
                type (ILUPcondStub) :: ilu
#else
                type (ILUPcond) :: ilu
#endif
                real(c_double) :: qtol, droptol, res, relres
                type(c_ptr) :: jdiag = c_null_ptr   ! Jacobi: sqrt of the diagonal, n values of this solver (BLQMRPrep)
        end type BLQMRSolver
save

contains

#define MTYPE       complex
#define MTYPEID     MTYPEID_COMPLEX
#include "blit_blqmr_sub.f90"
#undef MTYPEID
#undef MTYPE

end module blit_blqmr_complex


!==========================================================================
!!Regression test program
!==========================================================================

#ifdef BLIT_SELF_TEST

program test_blit_blqmr
use blit_precision
use blit_blqmr_real
implicit none

       integer, parameter :: n=5, nz=12
       type (BLQMRSolver) :: qmr
       integer :: Ap(n+1), Ai(nz)
       real(kind=Kdouble)   :: Ax(nz), x(n,2), b(n,2)

       call BLQMRCreate(qmr,n)

       Ap=(/0, 2, 5, 9, 10, 12/)+1
       Ai=(/0, 1, 0, 2, 4, 1, 2, 3, 4, 2, 1, 4/)+1
       Ax=(/2., 3., 3., -1., 4., 4., -3., 1., 2., 2., 6., 1./)
       b(:,1)=(/8.0,  45.000,  -3.000,   3.000,  19.000/)
       b(:,2)=(/18.0,  45.000,  -3.000,   3.000,  19.000/)
       x=0._Kdouble

       qmr%maxit=100
       qmr%qtol=1e-5_Kdouble
       qmr%pcond_type=3
       qmr%droptol=0.0001_Kdouble
       qmr%isquasires=0

       call BLQMRPrep(qmr, Ap, Ai, Ax, nz)
       call BLQMRSolve(qmr,Ap,Ai,Ax, nz, x, b,size(b,2))

       print *, qmr%iter, qmr%flag, qmr%res, qmr%relres
       write (*,'(F8.3)') x

       ! Test OpenMP path with nblock=1
       x=0._Kdouble
       qmr%nblock=1
       call BLQMRSolveOMP(qmr,Ap,Ai,Ax, nz, x, b,size(b,2))

       print *, 'OpenMP result:'
       print *, qmr%iter, qmr%flag, qmr%res, qmr%relres
       write (*,'(F8.3)') x

       call BLQMRDestroy(qmr)

end program test_blit_blqmr

#endif