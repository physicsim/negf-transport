"""자기일관 반복의 혼합(mixing).

고정점 문제 x = G(x). (예: x = 전위, G = NEGF 로 전하 → 포아송으로 새 전위)
잔차 f(x) = G(x) - x 를 0 으로 만들어요.

단순 혼합:  x ← x + α f(x)
  수렴 조건: 반복 사상 x ↦ x + α f(x) 의 야코비안 고유값이 모두 |·| < 1.
  G 가 가파르면 (전하가 전위에 지수적으로 민감) α 를 아주 작게 해야 해요.

Anderson 혼합 (Pulay, DIIS 와 같은 계열):
  지난 m 번의 (x_k, f_k) 로 "f 가 0 이 되는 x" 를 선형 외삽해요.
  ΔX = [x_k - x_{k-1}, ...], ΔF = [f_k - f_{k-1}, ...]
  γ = argmin ‖f_k - ΔF γ‖  (최소제곱)
  x_{k+1} = x_k + β f_k - (ΔX + β ΔF) γ
  f 가 x 에 선형이면 m 걸음 안에 정확한 해를 찾아요 (GMRES 와 동등).
"""
import numpy as np


class SimpleMixer:
    def __init__(self, alpha=0.1):
        self.alpha = alpha

    def __call__(self, x, gx):
        return x + self.alpha * (gx - x)


class AndersonMixer:
    """restart: 잔차가 지금까지 최소의 restart 배보다 커지면 기록을 지우고 다시 시작.
    (비선형이 강하면 오래된 기록이 틀린 외삽을 만들어 반복이 정체돼요.)"""

    def __init__(self, beta=0.5, memory=6, restart=None):
        self.beta, self.m, self.restart = beta, memory, restart
        self.X, self.F = [], []
        self.best = np.inf
        self.restarts = 0

    def __call__(self, x, gx):
        f = gx - x
        nf = np.abs(f).max()
        if self.restart and nf > self.restart * self.best and self.X:
            self.X, self.F = [], []
            self.restarts += 1
        self.best = min(self.best, nf)
        self.X.append(x.copy())
        self.F.append(f.copy())
        if len(self.X) > self.m + 1:
            self.X.pop(0)
            self.F.pop(0)
        if len(self.X) == 1:
            return x + self.beta * f
        dX = np.stack([self.X[i + 1] - self.X[i] for i in range(len(self.X) - 1)], 1)
        dF = np.stack([self.F[i + 1] - self.F[i] for i in range(len(self.F) - 1)], 1)
        gamma, *_ = np.linalg.lstsq(dF, f, rcond=None)
        return x + self.beta * f - (dX + self.beta * dF) @ gamma
