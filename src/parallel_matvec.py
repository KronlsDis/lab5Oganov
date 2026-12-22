import argparse
from pathlib import Path
import numpy as np
from mpi4py import MPI


def auxiliary_arrays_determination(length, num):
    ave, res = divmod(length, num)
    rcounts = np.empty(num, dtype=np.int32)
    displs = np.zeros(num, dtype=np.int32)
    for k in range(num):
        rcounts[k] = ave + (k < res)
        if k > 0:
            displs[k] = displs[k-1] + rcounts[k-1]
    return rcounts, displs


def distribute_data(comm, comm_row, comm_col, data):
    rank = comm.Get_rank()
    row, col = comm_col.Get_rank(), comm_row.Get_rank()
    num = comm_row.Get_size()
    A = b = x = None
    dims = np.empty(2, dtype=np.int32)
    if rank == 0:
        with (data / "in.dat").open() as file:
            dims[:] = [int(file.readline()), int(file.readline())]
        A = np.load(data / "A.npy", mmap_mode="r")
        b = np.load(data / "b.npy", mmap_mode="r")
        x = np.load(data / "x.npy")
    comm.Bcast(dims, root=0)
    N, M = map(int, dims)
    rcounts_M, displs_M = auxiliary_arrays_determination(M, num)
    rcounts_N, displs_N = auxiliary_arrays_determination(N, num)
    N_part = np.empty(1, dtype=np.int32)
    M_part = np.empty(1, dtype=np.int32)
    if row == 0:
        comm_row.Scatter(rcounts_N if rank == 0 else None, N_part, root=0)
    comm_col.Bcast(N_part, root=0)
    if col == 0:
        comm_col.Scatter(rcounts_M if rank == 0 else None, M_part, root=0)
    comm_row.Bcast(M_part, root=0)
    A_part = np.empty((int(M_part[0]), int(N_part[0])))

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
            # Порции ограничивают размер сообщения и смещения MPI.
            rows_per_block = max(1, 8000000 // N)
            for j in range(0, int(rcounts_M[m]), rows_per_block):
                length = min(rows_per_block, int(rcounts_M[m])-j)
                send = None
                if rank == 0:
                    begin = int(displs_M[m])+j
                    parts = [A[begin:begin+length, int(d):int(d+c)].copy().ravel()
                             for c, d in zip(rcounts_N, displs_N)]
                    counts = length * rcounts_N
                    shifts = length * displs_N
                    if m != 0:
                        counts = np.insert(counts, 0, 0).astype(np.int32)
                        shifts = np.insert(shifts, 0, 0).astype(np.int32)
                    send = [np.concatenate(parts), counts, shifts, MPI.DOUBLE]
                recv = A_part[j:j+length] if row == m else np.empty(0)
                comm_temp.Scatterv(send, recv, root=0)
            if m != 0:
                comm_temp.Free()
    group.Free()

    x_part = np.empty(N_part[0])
    b_part = np.empty(M_part[0])
    if row == 0:
        send = [x, rcounts_N, displs_N, MPI.DOUBLE] if rank == 0 else None
        comm_row.Scatterv(send, x_part, root=0)
    comm_col.Bcast(x_part, root=0)
    if col == 0:
        send = [b, rcounts_M, displs_M, MPI.DOUBLE] if rank == 0 else None
        comm_col.Scatterv(send, b_part, root=0)
    return A_part, x_part, b_part, x, b, rcounts_N, displs_N, rcounts_M, displs_M


def matvec(A_part, x_part, comm_row, comm_col):
    comm_col.Bcast(x_part, root=0)
    temp = np.dot(A_part, x_part)
    result = np.empty_like(temp)
    comm_row.Reduce(temp, result, op=MPI.SUM, root=0)
    return result


def transpose_matvec(A_part, b_part, comm_row, comm_col):
    comm_row.Bcast(b_part, root=0)
    temp = np.dot(A_part.T, b_part)
    result = np.empty_like(temp)
    comm_col.Reduce(temp, result, op=MPI.SUM, root=0)
    return result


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
    A_part, x_part, b_part, x, b, _, _, counts_M, displs_M = distribute_data(comm, comm_row, comm_col, args.data)
    comm.Barrier()
    start = MPI.Wtime()
    result_part = matvec(A_part, x_part, comm_row, comm_col)
    result = np.empty(sum(counts_M)) if rank == 0 else None
    if comm_row.Get_rank() == 0:
        comm_col.Gatherv(result_part, [result, counts_M, displs_M, MPI.DOUBLE] if rank == 0 else None, root=0)
    elapsed = comm.reduce(MPI.Wtime()-start, op=MPI.MAX, root=0)
    if rank == 0:
        np.testing.assert_allclose(result, b, rtol=1e-8, atol=1e-8)
        print(f"Проверка пройдена. Время: {elapsed:.9f} с")
    comm_row.Free()
    comm_col.Free()


if __name__ == "__main__":
    main()
