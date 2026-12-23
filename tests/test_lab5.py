import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from mpi4py import MPI


SRC = Path(__file__).resolve().parents[1] / "src"
MPIEXEC = shutil.which("mpiexec") or shutil.which("mpirun")
sys.path.insert(0, str(SRC))
from parallel_matvec import auxiliary_arrays_determination, read_data


@pytest.mark.parametrize("length, num, counts, displs", [
    (7, 1, [7], [0]),
    (6, 3, [2, 2, 2], [0, 2, 4]),
    (8, 3, [3, 3, 2], [0, 3, 6]),
    (2, 3, [1, 1, 0], [0, 1, 2]),
    (0, 3, [0, 0, 0], [0, 0, 0]),
])
def test_partition(length, num, counts, displs):
    actual_counts, actual_displs = auxiliary_arrays_determination(length, num)
    np.testing.assert_array_equal(actual_counts, counts)
    np.testing.assert_array_equal(actual_displs, displs)
    assert actual_counts.dtype == actual_displs.dtype == np.int32


def make_matrix(M, N):
    rng = np.random.default_rng(42 + M + N)
    A = rng.normal(size=(M, N))
    A[:N] += 6 * np.eye(N)
    x = rng.normal(size=N)
    return A, x


def write_input(path, A, x, b=None, binary=False):
    M, N = A.shape
    (path / "in.dat").write_text(f"{N}\n{M}\n", encoding="ascii")
    if binary:
        np.save(path / "A.npy", A)
        np.save(path / "x.npy", x)
        np.save(path / "b.npy", A @ x if b is None else b)
    else:
        np.savetxt(path / "AData.dat", A.ravel())
        np.savetxt(path / "xData.dat", x)
        if b is not None:
            np.savetxt(path / "bData.dat", b)


@pytest.mark.parametrize("binary", [False, True])
def test_input_format(binary, tmp_path):
    A, x = make_matrix(7, 4)
    write_input(tmp_path, A, x, binary=binary)
    actual_A, b, actual_x, N, M = read_data(MPI.COMM_SELF, tmp_path)
    assert (M, N) == A.shape
    np.testing.assert_array_equal(actual_A, A)
    np.testing.assert_array_equal(actual_x, x)
    np.testing.assert_allclose(b, A @ x)


def run_mpi(script, processes, *args):
    if MPIEXEC is None:
        pytest.skip("Не найден mpiexec или mpirun.")
    env = os.environ.copy()
    env.update(
        PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
        OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1",
        OMPI_MCA_rmaps_base_oversubscribe="1",
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
    )
    return subprocess.run(
        [MPIEXEC, "-n", str(processes), sys.executable, "-B",
         str(SRC / script), *map(str, args)],
        env=env, capture_output=True, encoding="utf-8", timeout=90,
    )


@pytest.mark.parametrize("processes,M,N,binary", [
    (1, 7, 4, False),
    (4, 8, 5, True),
    (9, 10, 8, False),
    (9, 2, 2, True),
    (16, 11, 5, True),
])
def test_matvec_matches_numpy(processes, M, N, binary, tmp_path):
    A, x = make_matrix(M, N)
    write_input(tmp_path, A, x, binary=binary)
    result = run_mpi("parallel_matvec.py", processes, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Проверка пройдена" in result.stdout


def check_cg(result, processes, M, N):
    assert result.returncode == 0, result.stdout + result.stderr
    rows = json.loads(result.stdout.splitlines()[-1])
    assert len(rows) == 1
    row = rows[0]
    assert row["method"] == "split"
    assert (row["M"], row["N"], row["processes"]) == (M, N, processes)
    assert np.isfinite(row["seconds"]) and row["seconds"] >= 0
    assert np.isfinite(row["error"]) and row["error"] <= 1e-6
    assert 0 <= row["iterations"] <= N
    return row


@pytest.mark.parametrize("processes,M,N,binary", [
    (1, 7, 4, False),
    (4, 8, 5, True),
    (9, 10, 8, False),
    (9, 2, 2, True),
    (16, 11, 5, True),
])
def test_cg_matches_known_solution(processes, M, N, binary, tmp_path):
    A, x = make_matrix(M, N)
    write_input(tmp_path, A, x, binary=binary)
    row = check_cg(run_mpi("parallel_cg.py", processes, tmp_path,
                           "--repeats", 2), processes, M, N)
    assert row["iterations"] > 0


def test_cg_least_squares(tmp_path):
    A, x = make_matrix(10, 5)
    b = A @ x + np.linspace(-0.2, 0.2, len(A))
    expected = np.linalg.lstsq(A, b, rcond=None)[0]
    write_input(tmp_path, A, expected, b)
    (tmp_path / "xData.dat").unlink()
    row = check_cg(run_mpi("parallel_cg.py", 9, tmp_path,
                           "--repeats", 1), 9, 10, 5)
    assert row["iterations"] > 0


def test_cg_zero_right_hand_side(tmp_path):
    A, _ = make_matrix(5, 3)
    write_input(tmp_path, A, np.zeros(3), binary=True)
    row = check_cg(run_mpi("parallel_cg.py", 4, tmp_path,
                           "--repeats", 1), 4, 5, 3)
    assert row["iterations"] == 0
    assert row["error"] == 0


@pytest.mark.parametrize("script", ["parallel_matvec.py", "parallel_cg.py"])
def test_non_square_process_count(script, tmp_path):
    result = run_mpi(script, 2, tmp_path)
    assert result.returncode != 0
    assert "полным квадратом" in result.stdout + result.stderr


def test_chunked_matrix_distribution(tmp_path):
    # 8 001 000 элементов: у одного процесса Scatterv выполняется порциями.
    A = np.ones((8001, 1000), dtype=np.float64)
    x = np.arange(1000, dtype=np.float64) / 1000
    write_input(tmp_path, A, x, binary=True)
    result = run_mpi("parallel_matvec.py", 1, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Проверка пройдена" in result.stdout


def test_missing_input(tmp_path):
    result = run_mpi("parallel_cg.py", 4, tmp_path)
    assert result.returncode != 0
    assert "Ошибка чтения данных" in result.stdout + result.stderr


def test_identity_matrix(tmp_path):
    write_input(tmp_path, np.eye(4), np.array([1., -1., 1., -1.]))
    result = run_mpi("parallel_cg.py", 4, tmp_path, "--repeats", 1)
    row = check_cg(result, 4, 4, 4)
    assert row["iterations"] == 1
    assert row["error"] == 0
