# Лабораторная работа №5

Из корня проекта в Git Bash:

```bash
python -m pip install -r requirements.txt
export PYTHONUTF8=1
mpiexec -n 4 python src/parallel_matvec.py ../lab4Oganov/data_local/B
mpiexec -n 4 python src/parallel_cg.py ../lab4Oganov/data_local/B
python src/benchmark.py ../lab4Oganov/data_local results/local
```

Входные данные берутся из ЛР4. Если их ещё нет, из корня ЛР4 выполни `python src/generator.py data_local --local`. Для точных размеров из задания сгенерируй `data_full` на кластере и укажи этот путь вместо `data_local`. Число процессов должно быть полным квадратом. Отчёт и результаты находятся в корне проекта и папке results.
