"""
Приближение числа π методом Монте-Карло.

Режимы:
  random  
  lcg     
  compare 
"""

import argparse      
import math          
import random        
import time          
import matplotlib.pyplot as plt  

# --- ЛКМ генератор ---
class LCG:
    def __init__(self, seed=None):
        if seed is None:
            seed = time.time_ns()
        self.state = seed            # текущее состояние генератора
        self.a = 6364136223846793005 
        self.b = 1442695040888963407
        self.m = 2**64               

    def random(self):
        # Основная формула линейного конгруэнтного метода:
        # X_{n+1} = (a * X_n + b) % m
        self.state = (self.a * self.state + self.b) % self.m
        # Преобразуем число из диапазона [0, m-1] в [0, 1)
        return self.state / self.m

# --- Монте-Карло для π ---
def monte_carlo_pi(N, mode, step, seed):
   
    hits = 0      # сколько точек попало в четверть круга
    xs, errs = [], []  # массивы для графика (число точек, ошибка)

    if mode == "random":
        for i in range(1, N+1):
            x = random.uniform(0, 1)   
            y = random.uniform(0, 1) 
            if x*x + y*y <= 1:         # проверяка условие круга
                hits += 1
            if i % step == 0:          # раз в step итераций считаем ошибку
                pi_hat = 4 * hits / i
                xs.append(i)
                errs.append(abs(pi_hat - math.pi))

    elif mode == "lcg":
        gen = LCG(seed=seed)
        for i in range(1, N+1):
            x = gen.random()
            y = gen.random()
            if x*x + y*y <= 1:
                hits += 1
            if i % step == 0:
                pi_hat = 4 * hits / i
                xs.append(i)
                errs.append(abs(pi_hat - math.pi))

    # Итоговая оценка числа π
    pi_final = 4 * hits / N
    return pi_final, xs, errs

def main():
    parser = argparse.ArgumentParser(description = "Приближение числа π методом Монте-Карло")
    parser.add_argument("--mode", choices = ["random", "lcg", "compare"], default="random",
                        help = "Режим работы: random, lcg или compare")
    parser.add_argument("--points", "-N", type = int, default = 200_000,
                        help = "Количество точек (по умолчанию 200000)")
    parser.add_argument("--seed", type = int, default = None,
                        help = "Сид для генераторов (по умолчанию None → текущее время)")
    parser.add_argument("--step", type = int, default = 1000,
                        help = "Частота записи ошибки (по умолчанию 1000)")
    args = parser.parse_args()

    N = args.points
    mode = args.mode

    # Один генератор: random или lcg
    if mode in ("random", "lcg"):
        pi_hat, xs, errs = monte_carlo_pi(N, mode = mode, step = args.step, seed = args.seed)
        print(f"Оценка числа π ({mode}) = {pi_hat}")
        # Рисуем график ошибки
        plt.plot(xs, errs, label = mode)
        plt.xlabel("Число точек")
        plt.ylabel("|π̂ - π|")
        plt.title(f"Приближение числа π методом Монте-Карло ({mode})")
        plt.grid(True)
        plt.legend()
        plt.show()

    # Сравнение двух генераторов
    elif mode == "compare":
        pi_r, xs_r, err_r = monte_carlo_pi(N, mode = "random", step = args.step, seed = args.seed)
        pi_l, xs_l, err_l = monte_carlo_pi(N, mode = "lcg", step = args.step, seed = args.seed)
        print(f"π (random) = {pi_r}")
        print(f"π (lcg)    = {pi_l}")
        # Рисуем два графика на одном рисунке
        plt.plot(xs_r, err_r, label = "random")
        plt.plot(xs_l, err_l, label = "lcg")
        plt.xlabel("Число точек")
        plt.ylabel("|π̂ - π|")
        plt.title("Сравнение random vs LCG")
        plt.grid(True)
        plt.legend()
        plt.show()

# Запуск программы
if __name__ == "__main__":
    main()
