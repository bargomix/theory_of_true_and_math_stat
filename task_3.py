# bootstrap_mad_variance.py
# Решение задания: 95% ДИ бутстрапом для MAD и выборочной дисперсии

import numpy as np

# ---------- настраиваемые параметры ----------
SEED = 42              # фиксируем генератор для воспроизводимости
N = 10_000             # размер выборки
M = 5_000              # число бутстрап-репликаций
USE_PLOTS = True       # рисовать гистограммы (True/False)
# --------------------------------------------

rng = np.random.default_rng(SEED)

def mad(x: np.ndarray) -> float:
    """Медианное абсолютное отклонение."""
    med = np.median(x)
    return np.median(np.abs(x - med))

def sample_variance(x: np.ndarray) -> float:
    """Выборочная (несмещённая) дисперсия: ddof=1."""
    return np.var(x, ddof=1)

def ci_percentile(arr: np.ndarray, alpha: float = 0.05):
    """Перцентильный ДИ уровня (1 - alpha)."""
    lo = 100 * (alpha / 2)
    hi = 100 * (1 - alpha / 2)
    return np.percentile(arr, lo), np.percentile(arr, hi)

def bootstrap_stat(x: np.ndarray, stat_fn, M: int, rng: np.random.Generator):
    """Бутстрап распределение статистики stat_fn по выборке x."""
    n = x.shape[0]
    out = np.empty(M, dtype=float)
    for i in range(M):
        idx = rng.integers(0, n, size=n)  # выборка с возвращением
        out[i] = stat_fn(x[idx])
    return out

def main():
    # 1) генерируем выборку (как в файле: экспоненциальное распр. с scale=1.0)
    X = rng.exponential(scale=1.0, size=N)

    # 2) точечные оценки
    mad_point = mad(X)
    var_point = sample_variance(X)

    # 3) бутстрап-распределения
    mad_boot = bootstrap_stat(X, mad, M, rng)
    var_boot = bootstrap_stat(X, sample_variance, M, rng)

    # 4) 95%-ДИ (перцентильный)
    mad_ci = ci_percentile(mad_boot, alpha=0.05)
    var_ci = ci_percentile(var_boot, alpha=0.05)

    # 5) вывод
    print("=== Bootstrap CIs for Exponential(scale=1.0) sample ===")
    print(f"n = {N}, M = {M}, seed = {SEED}")
    print("\nPoint estimates:")
    print(f"  MAD               = {mad_point:.6f}")
    print(f"  Sample variance   = {var_point:.6f}")
    print("\n95% percentile CIs:")
    print(f"  MAD               = [{mad_ci[0]:.6f}, {mad_ci[1]:.6f}]")
    print(f"  Sample variance   = [{var_ci[0]:.6f}, {var_ci[1]:.6f}]")

    # Короткое сравнение ширины интервалов
    width_mad = mad_ci[1] - mad_ci[0]
    width_var = var_ci[1] - var_ci[0]
    print("\nWidths:")
    print(f"  width(MAD)        = {width_mad:.6f}")
    print(f"  width(variance)   = {width_var:.6f}")

    # 6) (опционально) графики
    if USE_PLOTS:
        import matplotlib.pyplot as plt

        plt.figure()
        plt.hist(mad_boot, bins=60)
        plt.axvline(mad_point, linestyle="--")
        plt.title("Bootstrap distribution of MAD (percentile CI)")
        plt.xlabel("MAD")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.show()

        plt.figure()
        plt.hist(var_boot, bins=60)
        plt.axvline(var_point, linestyle="--")
        plt.title("Bootstrap distribution of sample variance (percentile CI)")
        plt.xlabel("Variance")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    main()
