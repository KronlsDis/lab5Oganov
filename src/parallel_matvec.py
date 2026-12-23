import argparse
from pathlib import Path
import numpy as np
from mpi4py import MPI


def auxiliary_arrays_determination(length, num):
    ave, res = divmod(length, num)
    rcounts = np.empty(num, dtype=np.int32)
    displs = np.zeros(num, dtype=np.int32)
    for k in range(num):
        if k < res:
            rcounts[k] = ave + 1
        else:
            rcounts[k] = ave
        if k > 0:
            displs[k] = displs[k-1] + rcounts[k-1]
    return rcounts, displs


def read_data(comm, data, solve=False):
    rank = comm.Get_rank()
    A = b = x = None
    dims = np.empty(2, dtype=np.int32)
    if rank == 0:
        try:
            with (data / "in.dat").open() as file:
                dims[:] = [int(file.readline()), int(file.readline())]
            N, M = map(int, dims)
            if (data / "AData.dat").exists():
                A = np.loadtxt(data / "AData.dat").reshape(M, N)
                if solve and (data / "bData.dat").exists():
                    b = np.loadtxt(data / "bData.dat").reshape(M)
                    x = np.linalg.lstsq(A, b, rcond=None)[0]
                else:
                    x = np.loadtxt(data / "xData.dat").reshape(N)
                    b = np.dot(A, x)
            else:
                if M * N > 64000000:
                    A = np.load(data / "A.npy", mmap_mode="r")
                else:
                    A = np.load(data / "A.npy")
                b = np.load(data / "b.npy")
                x = np.load(data / "x.npy")
                if A.shape != (M, N) or b.shape != (M,) or x.shape != (N,):
                    raise ValueError("Размеры не совпадают с in.dat")
                A = np.asarray(A, dtype=np.float64)
                b = np.asarray(b, dtype=np.float64)
                x = np.asarray(x, dtype=np.float64)
        except (OSError, ValueError, np.linalg.LinAlgError) as error:
            print("Ошибка чтения данных:", error, flush=True)
            dims.fill(0)
    comm.Bcast([dims, MPI.INT], root=0)
    N, M = map(int, dims)
    if N <= 0 or M <= 0:
        raise SystemExit("Проверьте входные данные")
    return A, b, x, N, M


def distribute_data(comm, comm_row, comm_col, A, b, x, N, M, solve=False):
    rank = comm.Get_rank()
    row, col = comm_col.Get_rank(), comm_row.Get_rank()
    num = comm_row.Get_size()

    rcounts_M, displs_M = auxiliary_arrays_determination(M, num)
    rcounts_N, displs_N = auxiliary_arrays_determination(N, num)
    N_part = np.empty(1, dtype=np.int32)
    M_part = np.empty(1, dtype=np.int32)
    if row == 0:
        send = [rcounts_N, 1, MPI.INT] if rank == 0 else None
        comm_row.Scatter(send, [N_part, MPI.INT], root=0)
    comm_col.Bcast([N_part, MPI.INT], root=0)
    if col == 0:
        send = [rcounts_M, 1, MPI.INT] if rank == 0 else None
        comm_col.Scatter(send, [M_part, MPI.INT], root=0)
    comm_row.Bcast([M_part, MPI.INT], root=0)
    A_part = np.empty((int(M_part[0]), int(N_part[0])), dtype=np.float64)

    # Для каждой строки блоков создаём группу с процессом 0.
    group = comm.Get_group()
    for m in range(num):
        if m == 0:
            comm_temp = comm_row if row == 0 else MPI.COMM_NULL
        else:
            group_temp = group.Range_incl([(0, 0, 1), (m*num, (m+1)*num-1, 1)])
            comm_temp = comm.Create(group_temp)
            group_temp.Free()
        if comm_temp != MPI.COMM_NULL:
            M_block = int(rcounts_M[m])
            rows_per_block = max(1, 8000000 // N)
            for j in range(0, M_block, rows_per_block):
                length = min(rows_per_block, M_block-j)
                send = None
                if rank == 0:
                    a_temp = np.empty(length * N, dtype=np.float64)
                    begin = int(displs_M[m]) + j
                    for n in range(num):
                        col_start = int(displs_N[n])
                        col_end = col_start + int(rcounts_N[n])
                        block_start = length * col_start
                        block_end = length * col_end
                        a_temp[block_start:block_end] = A[begin:begin+length, col_start:col_end].ravel()
                    counts = length * rcounts_N
                    shifts = length * displs_N
                    if m != 0:
                        counts = np.insert(counts, 0, 0)
                        shifts = np.insert(shifts, 0, 0)
                    send = [a_temp, counts, shifts, MPI.DOUBLE]
                recv = A_part[j:j+length] if row == m else np.empty(0, dtype=np.float64)
                comm_temp.Scatterv(send, [recv, MPI.DOUBLE], root=0)
            if m != 0:
                comm_temp.Free()
    group.Free()

    x_part = np.zeros(N_part[0])
    b_part = np.empty(M_part[0])
    if solve and col == 0:
        send = [b, rcounts_M, displs_M, MPI.DOUBLE] if rank == 0 else None
        comm_col.Scatterv(send, [b_part, MPI.DOUBLE], root=0)
    if not solve and row == 0:
        send = [x, rcounts_N, displs_N, MPI.DOUBLE] if rank == 0 else None
        comm_row.Scatterv(send, [x_part, MPI.DOUBLE], root=0)
    return A_part, x_part, b_part, rcounts_N, displs_N, rcounts_M, displs_M


def matvec(A_part, x_part, comm_row, comm_col):
    comm_col.Bcast([x_part, MPI.DOUBLE], root=0)
    b_part_temp = np.dot(A_part, x_part)
    b_part = np.empty_like(b_part_temp)
    comm_row.Reduce([b_part_temp, MPI.DOUBLE], [b_part, MPI.DOUBLE], op=MPI.SUM, root=0)
    return b_part


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    num = int(np.sqrt(size))
    if num*num != size:
        raise SystemExit("Число процессов должно быть полным квадратом")
    comm_row = comm.Split(rank // num, rank)
    comm_col = comm.Split(rank % num, rank)
    A, b, x, N, M = read_data(comm, args.data)
    A_part, x_part, _, _, _, counts_M, displs_M = distribute_data(
        comm, comm_row, comm_col, A, b, x, N, M)
    comm.Barrier()
    start = MPI.Wtime()
    result_part = matvec(A_part, x_part, comm_row, comm_col)
    result = np.empty(sum(counts_M)) if rank == 0 else None
    if comm_row.Get_rank() == 0:
        recv = [result, counts_M, displs_M, MPI.DOUBLE] if rank == 0 else None
        comm_col.Gatherv([result_part, MPI.DOUBLE], recv, root=0)
    elapsed = np.array([MPI.Wtime()-start], dtype=np.float64)
    elapsed_max = np.empty(1, dtype=np.float64)
    comm.Reduce([elapsed, MPI.DOUBLE], [elapsed_max, MPI.DOUBLE], op=MPI.MAX, root=0)
    if rank == 0:
        np.testing.assert_allclose(result, b, rtol=1e-8, atol=1e-8)
        print(f"Проверка пройдена. Время: {elapsed_max[0]:.9f} с")
    comm_row.Free()
    comm_col.Free()


if __name__ == "__main__":
    main()
