# Лабораторная работа №5

Команды Git Bash из папки `lab5Oganov`

```bash
python -m pip install -r requirements.txt
export MSMPI_PROGRESS_SPIN_LIMIT=16
export PYTHONUTF8=1
mpiexec -n 4 python src/parallel_matvec.py ../lab4Oganov/data_local/B
mpiexec -n 4 python src/parallel_cg.py ../lab4Oganov/data_local/B
python src/benchmark.py ../lab4Oganov/data_local results/mean
python -m pytest -q tests
```

Входные данные берутся из ЛР4. Если их ещё нет, из корня ЛР4 выполни `python src/generator.py data_local --local`. Для точных размеров из задания сгенерируй `data_full` на кластере и укажи этот путь вместо `data_local`. Число процессов должно быть полным квадратом. Отчёт и результаты находятся в корне проекта и папке results.

Можно также передать папку с обычными текстовыми файлами `in.dat` (сначала N, затем M), `AData.dat` и `xData.dat`. Для МСГ можно вместо `xData.dat` использовать `bData.dat`, тогда эталонное решение считается через NumPy. Локальные файлы .npy загружаются обычным `np.load`. Для наборов больше 64 млн элементов `A.npy` читается через mmap, а блоки строк больше 8 млн элементов передаются порциями.


Таблицы, графики и пояснения приведены в [отчёте](report.md).
