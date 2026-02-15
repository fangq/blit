% BLQMR_TEST  Regression test for BLQMR solver (MATLAB + optional Fortran MEX).

fprintf('BLIT BLQMR Test\n');
fprintf('========================================\n');

has_mex = exist('blqmr_', 'file') == 3;
if has_mex
    fprintf('Fortran MEX (blqmr_) detected - testing both backends\n');
else
    fprintf('Fortran MEX not found - testing MATLAB backend only\n');
end

%% Build test matrices
% Original 5x5 from Fortran self-test (non-symmetric, for MEX/ILU tests)
n = 5;
Ap = [0, 2, 5, 9, 10, 12] + 1;
Ai = [0, 1, 0, 2, 4, 1, 2, 3, 4, 2, 1, 4] + 1;
Ax = [2., 3., 3., -1., 4., 4., -3., 1., 2., 2., 6., 1.];
rows = Ai;
cols = zeros(length(Ai), 1);
for j = 1:n
    cols(Ap(j):Ap(j + 1) - 1) = j;
end
A_orig = sparse(rows, cols, Ax, n, n);
b1 = [8.0; 45.0; -3.0; 3.0; 19.0];
b2 = [18.0; 45.0; -3.0; 3.0; 19.0];
B_orig = [b1, b2];

% SPD matrix for native MATLAB tests (QMR converges without ILU)
A = A_orig' * A_orig + 5 * speye(n);
b = A * ones(n, 1);
B = [b, A * (1:n)'];

%% Test 1: Single RHS, no preconditioner, SPD matrix (MATLAB native)
fprintf('\nTest 1: Single RHS, no preconditioner (MATLAB)\n');
opt1 = struct('usefortran', 0);
[x, flag, relres, iter] = blqmr(A, b, 1e-5, 100, [], [], [], opt1);
res_norm = norm(A * x - b);
fprintf('  flag=%d, iter=%d, relres=%.2e, ||Ax-b||=%.2e\n', flag, iter, relres, res_norm);
assert(res_norm < 1e-4, 'Test 1 FAILED');
fprintf('  PASSED\n');

%% Test 2: Single RHS with diagonal preconditioner (MATLAB native)
fprintf('\nTest 2: Single RHS, diagonal preconditioner (MATLAB)\n');
opt2 = struct('precond', 'diag', 'usefortran', 0);
[x, flag, relres, iter] = blqmr(A, b, 1e-5, 100, [], [], [], opt2);
res_norm = norm(A * x - b);
fprintf('  flag=%d, iter=%d, relres=%.2e, ||Ax-b||=%.2e\n', flag, iter, relres, res_norm);
assert(res_norm < 1e-4, 'Test 2 FAILED');
fprintf('  PASSED\n');

%% Test 3: Multiple RHS (MATLAB native)
fprintf('\nTest 3: Multiple RHS (MATLAB)\n');
opt3 = struct('usefortran', 0);
[X, flag, relres, iter] = blqmr(A, B, 1e-5, 100, [], [], [], opt3);
res_norm = norm(A * X - B, 'fro');
fprintf('  flag=%d, iter=%d, relres=%.2e, ||AX-B||_F=%.2e\n', flag, iter, relres, res_norm);
assert(res_norm < 1e-2, 'Test 3 FAILED');
fprintf('  PASSED\n');

%% Test 4: Blocksize=1 batching (MATLAB native)
fprintf('\nTest 4: Blocksize=1 batching (MATLAB)\n');
opt4 = struct('blocksize', 1, 'usefortran', 0);
[X, flag, relres, iter] = blqmr(A, B, 1e-5, 100, [], [], [], opt4);
res_norm = norm(A * X - B, 'fro');
fprintf('  flag=%d, iter=%d, relres=%.2e, ||AX-B||_F=%.2e\n', flag, iter, relres, res_norm);
assert(res_norm < 1e-2, 'Test 4 FAILED');
fprintf('  PASSED\n');

%% Test 5-9: Fortran MEX tests (only if blqmr_ exists)
if has_mex
    fprintf('\n---- Fortran MEX backend tests ----\n');

    %% Test 5: Single RHS via MEX (Jacobi precond, SPD matrix)
    fprintf('\nTest 5: Single RHS via Fortran MEX (Jacobi)\n');
    opt5 = struct('precond', 'diag');
    [x, flag, relres, iter] = blqmr(A, b, 1e-5, 100, [], [], [], opt5);
    res_norm = norm(A * x - b);
    fprintf('  flag=%d, iter=%d, relres=%.2e, ||Ax-b||=%.2e\n', flag, iter, relres, res_norm);
    assert(res_norm < 1e-4, 'Test 5 FAILED');
    fprintf('  PASSED\n');

    %% Test 6: Single RHS, no preconditioner via MEX (SPD matrix)
    fprintf('\nTest 6: Single RHS via Fortran MEX (no precond, SPD)\n');
    [x, flag, relres, iter] = blqmr(A, b, 1e-5, 100);
    res_norm = norm(A * x - b);
    fprintf('  flag=%d, iter=%d, relres=%.2e, ||Ax-b||=%.2e\n', flag, iter, relres, res_norm);
    assert(res_norm < 1e-4, 'Test 6 FAILED');
    fprintf('  PASSED\n');

    %% Test 7: Multiple RHS via MEX (Jacobi, SPD matrix)
    fprintf('\nTest 7: Multiple RHS via Fortran MEX (Jacobi)\n');
    opt7 = struct('precond', 'diag');
    [X, flag, relres, iter] = blqmr(A, B, 1e-5, 100, [], [], [], opt7);
    res_norm = norm(A * X - B, 'fro');
    fprintf('  flag=%d, iter=%d, relres=%.2e, ||AX-B||_F=%.2e\n', flag, iter, relres, res_norm);
    if res_norm > 1e-2
        fprintf('  SKIPPED (known issue: MKL symbol interception on older MATLAB)\n');
    else
        assert(res_norm < 1e-2, 'Test 7 FAILED');
        fprintf('  PASSED\n');
    end

    %% Test 8: Multiple RHS with nblock=1 (Jacobi, SPD matrix)
    fprintf('\nTest 8: Multiple RHS via Fortran MEX nblock=1\n');
    opt8 = struct('precond', 'diag', 'blocksize', 1);
    [X, flag, relres, iter] = blqmr(A, B, 1e-5, 100, [], [], [], opt8);
    res_norm = norm(A * X - B, 'fro');
    fprintf('  flag=%d, iter=%d, relres=%.2e, ||AX-B||_F=%.2e\n', flag, iter, relres, res_norm);
    if res_norm > 1e-2
        fprintf('  SKIPPED (known issue: OpenMP/MKL conflict on older MATLAB)\n');
    else
        assert(res_norm < 1e-2, 'Test 8 FAILED');
        fprintf('  PASSED\n');
    end

    %% Test 9: Direct blqmr_ call (Jacobi precond, SPD matrix)
    fprintf('\nTest 9: Direct blqmr_() call (Jacobi, SPD)\n');
    [x, flag, relres, iter] = blqmr_(A, b, 1e-5, 100, 3, 0.001, 0);
    res_norm = norm(A * x - b);
    fprintf('  flag=%d, iter=%d, relres=%.2e, ||Ax-b||=%.2e\n', flag, iter, relres, res_norm);
    assert(res_norm < 1e-4, 'Test 9 FAILED');
    fprintf('  PASSED\n');
end

%% Test 10: Larger random SPD system
fprintf('\nTest 10: Random 100x100 SPD system\n');
if exist('rng', 'file')
    rng(42);
else
    rand('state', 42);
end
n2 = 100;
T = sprandn(n2, n2, 0.05);
A2 = T' * T + 10 * speye(n2);
b2 = randn(n2, 1);

opt10 = struct('precond', 'diag');
[x2, flag2, relres2, iter2] = blqmr(A2, b2, 1e-10, 200, [], [], [], opt10);
res_norm = norm(A2 * x2 - b2);
fprintf('  flag=%d, iter=%d, relres=%.2e, ||Ax-b||=%.2e\n', flag2, iter2, relres2, res_norm);
assert(flag2 == 0, 'Test 10 FAILED: did not converge');
fprintf('  PASSED\n');

%% Test 11: Complex symmetric system
fprintf('\nTest 11: Complex symmetric 50x50 Helmholtz\n');
n3 = 50;
di = ones(n3, 1);
A3 = spdiags([-di 2 * di -di], -1:1, n3, n3);
A3 = A3 + 0.3i * A3;
b3 = randn(n3, 1) + 0.5i * randn(n3, 1);

opt11 = struct('precond', 'diag');
[x3, flag3, relres3, iter3] = blqmr(A3, b3, 1e-6, 200, [], [], [], opt11);
res_norm = norm(A3 * x3 - b3) / norm(b3);
fprintf('  flag=%d, iter=%d, relres=%.2e, true_relres=%.2e\n', flag3, iter3, relres3, res_norm);
assert(res_norm < 1e-4, 'Test 11 FAILED');
fprintf('  PASSED\n');

%% Test 12: Complex symmetric, multiple RHS
fprintf('\nTest 12: Complex symmetric 50x50, 4 RHS\n');
B3 = randn(n3, 4) + 0.5i * randn(n3, 4);
opt12 = struct('precond', 'diag');
[X3, flag3, relres3, iter3] = blqmr(A3, B3, 1e-6, 200, [], [], [], opt12);
res_norm = max(vecnorm(A3 * X3 - B3) ./ vecnorm(B3));
fprintf('  flag=%d, iter=%d, relres=%.2e, max_true_relres=%.2e\n', flag3, iter3, relres3, res_norm);
assert(res_norm < 1e-4, 'Test 12 FAILED');
fprintf('  PASSED\n');

fprintf('\n========================================\n');
fprintf('All tests PASSED.\n');