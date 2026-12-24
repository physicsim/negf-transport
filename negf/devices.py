"""자주 쓰는 소자 만들기."""
import numpy as np

from .analytic import double_barrier
from .chain import Device1D


def rect_barrier(V0=0.3, L=3.0, m=0.067, a=0.1, spacer=5.0):
    f = lambda x: np.where((x > spacer) & (x < spacer + L), V0, 0.0)
    return Device1D.from_profile(f, 2 * spacer + L, m, a)


def rtd(V=0.0, V0=0.3, Lb=3.0, Lw=5.0, m=0.067, a=0.1, spacer=5.0):
    """이중 장벽 공명 터널링 다이오드. 바이어스 V 는 첫 장벽 시작부터
    둘째 장벽 끝까지 선형으로 떨어진다고 가정 (자기일관 아님: 2 주차에 고쳐요).
    왼쪽 접촉 U = 0, 오른쪽 접촉 U = -V."""
    edges, _, length = double_barrier(V0, Lb, Lw, spacer)
    x0, x1 = edges[0], edges[3]

    def prof(x):
        b = np.select([(x > edges[0]) & (x < edges[1]), (x > edges[2]) & (x < edges[3])], [V0, V0], 0.0)
        return b - V * np.clip((x - x0) / (x1 - x0), 0, 1)

    return Device1D.from_profile(prof, length, m, a, U_L=0.0, U_R=-V)
