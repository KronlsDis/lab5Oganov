import argparse
import json
from pathlib import Path
from statistics import median
import numpy as np
from mpi4py import MPI
from parallel_matvec import read_data, distribute_data, matvec


def conjugate_gradient_method(A_part, b_part, x_part, N, comm_row, comm_col):
    first_row = comm_col.Get_rank() == 0
    first_col = comm_row.Get_rank() == 0
    p_part = np.zeros_like(x_part)
    r_part = np.empty_like(x_part)
    q_part = np.empty_like(x_part)
    ScalP_temp = np.empty(1, dtype=np.float64)
    ScalP = np.empty(1, dtype=np.float64)
    stop = np.zeros(1, dtype=np.int32)

    Ax_part = matvec(A_part, x_part, comm_row, comm_col)
    if first_col:
        Ax_part -= b_part
    comm_row.Bcast([Ax_part, MPI.DOUBLE], root=0)
    r_part_temp = np.dot(A_part.T, Ax_part)
    comm_col.Reduce([r_part_temp, MPI.DOUBLE], [r_part, MPI.DOUBLE], op=MPI.SUM, root=0)

    iterations = 0
    for s in range(1, N+1):
        if first_row:
            ScalP_temp[0] = np.dot(r_part, r_part)
            comm_row.Allreduce([ScalP_temp, MPI.DOUBLE], [ScalP, MPI.DOUBLE], op=MPI.SUM)

            r_norm = np.sqrt(ScalP[0])
            if s == 1:
                min_norm = r_norm * np.finfo(np.float64).eps
            stop[0] = (not np.isfinite(ScalP[0]) or ScalP[0] <= 0
                       or r_norm <= min_norm)
            if not stop[0]:
                p_part += r_part / ScalP[0]
        comm_col.Bcast([stop, MPI.INT], root=0)
        if stop[0]:
            break

        comm_col.Bcast([p_part, MPI.DOUBLE], root=0)
        Ap_part_temp = np.dot(A_part, p_part)
        Ap_part = np.empty_like(Ap_part_temp)
        comm_row.Allreduce([Ap_part_temp, MPI.DOUBLE], [Ap_part, MPI.DOUBLE], op=MPI.SUM)
        q_part_temp = np.dot(A_part.T, Ap_part)
        comm_col.Reduce([q_part_temp, MPI.DOUBLE], [q_part, MPI.DOUBLE], op=MPI.SUM, root=0)

        if first_row:
            ScalP_temp[0] = np.dot(p_part, q_part)
            comm_row.Allreduce([ScalP_temp, MPI.DOUBLE], [ScalP, MPI.DOUBLE], op=MPI.SUM)
            stop[0] = ScalP[0] <= 0 or not np.isfinite(ScalP[0])
        comm_col.Bcast([stop, MPI.INT], root=0)
        if stop[0]:
            break
        if first_row:
            x_part -= p_part / ScalP[0]
            if s < N:
                r_part -= q_part / ScalP[0]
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
    A, b, known, N, M = read_data(comm, args.data, solve=True)
    times, errors, steps = [], [], []
    for _ in range(args.repeats):
        comm.Barrier()
        start = MPI.Wtime()
        A_part, x_part, b_part, counts_N, displs_N, _, _ = distribute_data(
            comm, comm_row, comm_col, A, b, None, N, M, solve=True)
        iterations = conjugate_gradient_method(A_part, b_part, x_part, N, comm_row, comm_col)
        x = np.empty(N) if rank == 0 else None
        if comm_col.Get_rank() == 0:
            recv = [x, counts_N, displs_N, MPI.DOUBLE] if rank == 0 else None
            comm_row.Gatherv([x_part, MPI.DOUBLE], recv, root=0)
        elapsed = np.array([MPI.Wtime()-start], dtype=np.float64)
        elapsed_max = np.empty(1, dtype=np.float64)
        comm.Reduce([elapsed, MPI.DOUBLE], [elapsed_max, MPI.DOUBLE], op=MPI.MAX, root=0)
        error = np.empty(1, dtype=np.float64)
        if rank == 0:
            norm = np.linalg.norm(known)
            error[0] = np.linalg.norm(x-known)
            if norm > 0:
                error[0] /= norm
            times.append(float(elapsed_max[0]))
            errors.append(float(error[0]))
            steps.append(iterations)
        comm.Bcast([error, MPI.DOUBLE], root=0)
        del A_part
        if not np.isfinite(error[0]) or error[0] > 1e-6:
            raise ValueError("Решение не совпадает с заданным x")
    if rank == 0:
        print(json.dumps([dict(method="split", M=M, N=N, processes=size, seconds=median(times), error=max(errors), iterations=median(steps))]))
    comm_row.Free()
    comm_col.Free()


if __name__ == "__main__":
    main()
