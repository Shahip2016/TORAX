# Copyright 2024 The TORAX Authors.

"""Performance benchmarks for optimized FVM solvers."""

import time
import jax
import jax.numpy as jnp
from torax.fvm.block_1d_coeffs import Block1DCoeffs
from torax.fvm.newton_raphson_solve_block import newton_raphson_solve_block
from torax.fvm.implicit_solve_block import implicit_solve_block
from torax.math_utils import build_uniform_grid

def benchmark_fvm_solvers(nr: int = 100):
    print(f"Benchmarking FVM solvers with nr={nr} cells...")
    
    rho_c, rho_f, dr = build_uniform_grid(nr)
    face_areas = jnp.ones(nr + 1)
    cell_volumes = dr * face_areas[:-1]
    
    x_old = jnp.ones(nr)
    coeffs = Block1DCoeffs.zeros(nr)
    
    def coeffs_fn(x):
        # Slightly nonlinear coefficients for Newton-Raphson
        return coeffs.replace(d_face=jnp.ones(nr+1) * (1.0 + 0.1 * jnp.mean(x)))

    # Benchmark Linear Solver
    start_time = time.time()
    # JIT compile
    solve_jit = jax.jit(implicit_solve_block)
    _ = solve_jit(x_old, 0.01, coeffs, rho_c, face_areas, cell_volumes).block_until_ready()
    compile_time = time.time() - start_time
    
    start_time = time.time()
    for _ in range(10):
        _ = solve_jit(x_old, 0.01, coeffs, rho_c, face_areas, cell_volumes).block_until_ready()
    run_time = (time.time() - start_time) / 10
    
    print(f"Linear Implicit Solver (nr={nr}):")
    print(f"  Compile time: {compile_time:.4f} s")
    print(f"  Execution time: {run_time*1e6:.2f} µs")

    # Benchmark Newton-Raphson Solver
    start_time = time.time()
    nr_solve_jit = jax.jit(newton_raphson_solve_block, static_argnames=['max_iterations'])
    _ = nr_solve_jit(x_old, 0.01, 1.0, coeffs, coeffs_fn, rho_c, face_areas, cell_volumes).x.block_until_ready()
    compile_time = time.time() - start_time
    
    start_time = time.time()
    for _ in range(10):
        _ = nr_solve_jit(x_old, 0.01, 1.0, coeffs, coeffs_fn, rho_c, face_areas, cell_volumes).x.block_until_ready()
    run_time = (time.time() - start_time) / 10
    
    print(f"Newton-Raphson Solver (nr={nr}, O(N) tridiagonal):")
    print(f"  Compile time: {compile_time:.4f} s")
    print(f"  Execution time: {run_time*1e6:.2f} µs")

if __name__ == "__main__":
    benchmark_fvm_solvers(nr=100)
    benchmark_fvm_solvers(nr=1000)
