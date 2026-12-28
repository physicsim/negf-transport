"""자기일관 NEGF 의 초기 전위를 대리모델로 (5 월 논문 예비 실험).

데이터: 매개변수 p = (V_G, V_D, N_sd) 마다 2D MOSFET 자기일관 해 φ*(x, y).
대리모델 (가볍게): φ* 를 주성분(PCA) 으로 줄이고, 매개변수 → 주성분 계수를 RBF 보간.
  (P2 의 FNO 는 형상·도핑 '분포' 가 바뀌는 경우용. 여기는 매개변수 3 개라 RBF 로 충분.)

쓰는 법:
  1. φ0 = 대리모델(p)
  2. 자기일관을 φ0 에서 시작 → 바깥 반복 수가 줄어듦 (답은 같음: 고정점은 하나)
  3. 첫 바깥 반복의 잔차 r1 = max|G(φ0) - φ0| 를 φ0 의 오차 추정으로 씀 (정답 없이)
     (P2 에서 '뉴턴 한 걸음' 이 오차를 추정한 것의 양자 수송판)
"""
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.interpolate import RBFInterpolator

from .mosfet import DGMOSFET

RANGES = {"VG": (0.0, 0.6), "VD": (0.05, 0.6), "N_sd": (0.06, 0.14)}


def sample(n, rng, ranges=RANGES):
    return np.column_stack([rng.uniform(*ranges[k], n) for k in ("VG", "VD", "N_sd")])


def _solve_one(args):
    p, kw = args
    dev = DGMOSFET(N_sd=p[2], **kw)
    t0 = time.time()
    r = dev.solve(p[0], p[1])
    return r["phi"], r["iterations"], time.time() - t0, r["converged"]


def make_dataset(P, workers=2, **kw):
    """매개변수 배열 P (n, 3) → φ* (n, Nx, Ny), 반복 수, 시간."""
    jobs = [(p, kw) for p in P]
    if workers > 1:
        # 파이썬 3.14 부터 리눅스 기본 방식이 forkserver 라, 스크립트 맨 위에서 부르면 메인 모듈을 다시 읽다 멈춰요.
        # 리눅스·macOS 에서는 fork 를 명시 (윈도우는 fork 가 없어 기본값).
        ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else None
        with ProcessPoolExecutor(workers, mp_context=ctx) as ex:
            out = list(ex.map(_solve_one, jobs))
    else:
        out = [_solve_one(j) for j in jobs]
    phis = np.array([o[0] for o in out])
    return phis, np.array([o[1] for o in out]), np.array([o[2] for o in out]), np.array([o[3] for o in out])


class PCARBF:
    def __init__(self, n_modes=12, kernel="thin_plate_spline", smoothing=0.0):
        self.n_modes, self.kernel, self.smoothing = n_modes, kernel, smoothing

    def _norm(self, P):
        lo = np.array([RANGES[k][0] for k in ("VG", "VD", "N_sd")])
        hi = np.array([RANGES[k][1] for k in ("VG", "VD", "N_sd")])
        return (np.asarray(P) - lo) / (hi - lo)

    def fit(self, P, phis):
        self.shape = phis.shape[1:]
        X = phis.reshape(len(phis), -1)
        self.mean = X.mean(0)
        U, S, Vt = np.linalg.svd(X - self.mean, full_matrices=False)
        self.modes = Vt[: self.n_modes]
        self.explained = (S[: self.n_modes] ** 2).sum() / (S ** 2).sum()
        coef = (X - self.mean) @ self.modes.T
        self.rbf = RBFInterpolator(self._norm(P), coef, kernel=self.kernel, smoothing=self.smoothing)
        return self

    def predict(self, P):
        c = self.rbf(self._norm(np.atleast_2d(P)))
        return (self.mean + c @ self.modes).reshape((-1,) + self.shape)
