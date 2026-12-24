"""스크립트 공용: 결과 폴더, json 저장, 그림 스타일."""
import json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3, "font.size": 10,
                     "axes.unicode_minus": False})

# 그림의 한글: 한글 글꼴이 있으면 쓰고, 없으면 알려줘요 (네모로 깨짐).
from matplotlib import font_manager  # noqa: E402
_ko = [f.name for f in font_manager.fontManager.ttflist
       if any(k in f.name for k in ("Noto Sans CJK", "NanumGothic", "Noto Sans KR", "Malgun"))]
if _ko:
    plt.rcParams["font.family"] = [_ko[0], "DejaVu Sans"]   # ħ 같은 기호는 DejaVu 로
else:
    print("[알림] 한글 글꼴이 없어 그림의 한글이 네모로 보일 수 있어요: "
          "sudo apt-get install -y fonts-noto-cjk && rm -rf ~/.cache/matplotlib")


def outdir(name):
    d = ROOT / "results" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(d, obj):
    (d / "summary.json").write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    print(f"저장: {d.relative_to(ROOT)}/summary.json")


def table(rows, header):
    w = [max(len(str(r[i])) for r in rows + [header]) for i in range(len(header))]
    line = lambda r: "| " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)) + " |"
    print(line(header))
    print("|" + "|".join("-" * (x + 2) for x in w) + "|")
    for r in rows:
        print(line(r))
