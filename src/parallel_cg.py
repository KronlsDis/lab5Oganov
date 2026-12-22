import argparse
import json
from pathlib import Path
from statistics import median
import numpy as np
from mpi4py import MPI
from parallel_matvec import distribute_data, matvec, transpose_matvec


def conjugate_gradient_method(A_part, b_part, x_part, N, comm, comm_row, comm_col):
    first_row = comm_col.Get_rank() == 0
    first_col = comm_row.Get_rank() == 0
    p_part = np.zeros_like(x_part)
    Ax_part = matvec(A_part, x_part, comm_row, comm_col)
    if first_col:
        Ax_part -= b_part
    r_part = transpose_matvec(A_part, Ax_part, comm_row, comm_col)
    iterations = 0
    for s in range(1, N+1):
        rr = None
        if first_row:
            rr = comm_row.allreduce(np.dot(r_part, r_part), op=MPI.SUM)
        rr = comm.bcast(rr, root=0)
        if s == 1:
            min_rr = rr * np.finfo(float).eps**2
        if rr <= min_rr or not np.isfinite(rr):
            break
        if first_row:
            p_part += r_part / rr
        Ap_part = matvec(A_part, p_part, comm_row, comm_col)
        q_part = transpose_matvec(A_part, Ap_part, comm_row, comm_col)
        pq = None
        if first_row:
            pq = comm_row.allreduce(np.dot(p_part, q_part), op=MPI.SUM)
        pq = comm.bcast(pq, root=0)
        if pq <= 0 or not np.isfinite(pq):
            break
        if first_row:
            x_part -= p_part / pq
            r_part -= q_part / pq
        iterations += 1
    return iterations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    num = int(np.sqrt(size))
    if num*num != size:
        raise SystemExit("Число процессов должно быть полным квадратом")
    comm_row = comm.Split(rank // num, rank)
    comm_col = comm.Split(rank % num, rank)
    A_part, x_part, b_part, known, b, counts_N, displs_N, counts_M, _ = distribute_data(comm, comm_row, comm_col, args.data)
    N, M = int(sum(counts_N)), int(sum(counts_M))
    times, errors, steps = [], [], []
    for _ in range(args.repeats):
        x_part.fill(0)
        comm.Barrier()
        start = MPI.Wtime()
        iterations = conjugate_gradient_method(A_part, b_part, x_part, N, comm, comm_row, comm_col)
        x = np.empty(N) if rank == 0 else None
        if comm_col.Get_rank() == 0:
            comm_row.Gatherv(x_part, [x, counts_N, displs_N, MPI.DOUBLE] if rank == 0 else None, root=0)
        elapsed = comm.reduce(MPI.Wtime()-start, op=MPI.MAX, root=0)
        if rank == 0:
            error = float(np.linalg.norm(x-known)/np.linalg.norm(known))
            times.append(elapsed)
            errors.append(error)
            steps.append(iterations)
        else:
            error = None
        error = comm.bcast(error, root=0)
        if not np.isfinite(error) or error > 1e-6:
            raise ValueError("Решение не совпадает с заданным x")
    if rank == 0:
        print(json.dumps([dict(method="split", M=M, N=N, processes=size, seconds=median(times),
                               error=max(errors), iterations=median(steps))]))
    comm_row.Free()
    comm_col.Free()


if __name__ == "__main__":
    main()
