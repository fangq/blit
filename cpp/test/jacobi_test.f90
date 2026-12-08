!> Two Fortran block QMR solvers with the Jacobi preconditioner alive at once (make fortran): each keeps
!> its own diagonal, so preparing or destroying one does not change the other. (The diagonal used to be one
!> array per module: the second solver overwrote the first's, and destroying it freed what the first used.)
program jacobi_test
    use blit_precision
    use blit_blqmr_real
    implicit none
    integer, parameter :: n = 200, m = 3
    type(BLQMRSolver) :: s1, s2, s3
    integer :: Ap(n + 1), nnz, fails
    integer, allocatable :: Ai(:)
    real(kind=Kdouble), allocatable :: A1(:), A2(:)
    real(kind=Kdouble) :: b(n, m), x1(n, m), x3(n, m), r(n, m)

    call tridiag(4._Kdouble, A1)
    call tridiag(1d4, A2)        ! a very different diagonal
    call random_number(b)
    fails = 0

    ! s1 and s2 prepared, s2 destroyed, then s1 solves (one block, then OpenMP blocks of one column)
    call make(s1, A1)
    call make(s2, A2)
    call BLQMRDestroy(s2)
    x1 = 0
    call BLQMRSolve(s1, Ap, Ai, A1, nnz, x1, b, m)
    call check('one block, after another solver was destroyed', s1, A1, x1)
    s1%nblock = 1
    x1 = 0
    call BLQMRSolveOMP(s1, Ap, Ai, A1, nnz, x1, b, m)
    call check('OpenMP blocks, after another solver was destroyed', s1, A1, x1)

    ! the same as a solver alone: s2 must not have changed s1's preconditioner
    call make(s3, A1)
    x3 = 0
    call BLQMRSolve(s3, Ap, Ai, A1, nnz, x3, b, m)
    x1 = 0
    call BLQMRSolve(s1, Ap, Ai, A1, nnz, x1, b, m)
    if (maxval(abs(x1 - x3)) /= 0) then
        print *, 'FAIL  the solution differs from that of a solver alone: ', maxval(abs(x1 - x3))
        fails = fails + 1
    else
        print *, 'ok    the same solution as a solver alone'
    end if
    call BLQMRDestroy(s1)
    call BLQMRDestroy(s3)
    call BLQMRDestroy(s3)      ! twice: nothing left to free
    print '(A,I0,A)', ' == jacobi_test: ', fails, ' failed'
    if (fails > 0) stop 1

contains

    !> A = tridiag(-1, d, -1) in 1-based compressed columns
    subroutine tridiag(d, A)
        real(kind=Kdouble), intent(in) :: d
        real(kind=Kdouble), allocatable, intent(out) :: A(:)
        integer :: j, k
        nnz = 3*n - 2
        if (allocated(Ai)) deallocate (Ai)
        allocate (Ai(nnz), A(nnz))
        k = 0
        Ap(1) = 1
        do j = 1, n
            if (j > 1) then
                k = k + 1; Ai(k) = j - 1; A(k) = -1
            end if
            k = k + 1; Ai(k) = j; A(k) = d*(1 + 0.01_Kdouble*j)
            if (j < n) then
                k = k + 1; Ai(k) = j + 1; A(k) = -1
            end if
            Ap(j + 1) = k + 1
        end do
    end subroutine tridiag

    subroutine make(s, A)
        type(BLQMRSolver), intent(inout) :: s
        real(kind=Kdouble), intent(inout) :: A(:)
        call BLQMRCreate(s, n)
        s%pcond_type = 3
        s%qtol = 1d-12
        s%maxit = 1000
        s%nblock = 0
        call BLQMRPrep(s, Ap, Ai, A, nnz)
        s%state = 1
    end subroutine make

    subroutine check(what, s, A, x)
        character(len=*), intent(in) :: what
        type(BLQMRSolver), intent(in) :: s
        real(kind=Kdouble), intent(in) :: A(:), x(n, m)
        integer :: j, q
        r = b
        do j = 1, n
            do q = Ap(j), Ap(j + 1) - 1
                r(Ai(q), :) = r(Ai(q), :) - A(q)*x(j, :)
            end do
        end do
        if (s%flag /= 0 .or. .not. (maxval(abs(r))/maxval(abs(b)) < 1d-9)) then
            print *, 'FAIL  ', what, ': flag ', s%flag, ' residual ', maxval(abs(r))/maxval(abs(b))
            fails = fails + 1
        else
            print *, 'ok    ', what
        end if
    end subroutine check
end program jacobi_test
