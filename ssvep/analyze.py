"""
Offline analysis of a session recorded with record.py.

Usage:
    python ssvep/analyze.py                                  # the latest recording
    python ssvep/analyze.py ssvep/recordings/20261211_140000
    python ssvep/analyze.py --channels O1,O2,Pz --window 3   # try other settings

Writes into the session folder: analysis.csv (ranking) and report.png (charts).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import scoring

RECORDINGS_DIR = Path(__file__).resolve().parent / "recordings"

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e4e4e4"
REST_GRAY = "#8c8c8c"


def load_eeg(path):
    """Returns channel labels, timestamps (n,), samples (channels, n)."""
    text = path.read_text(encoding="utf-8")
    lines = text[:text.rindex("\n")].split("\n")  # drops a half-written last row after a crash
    data = np.loadtxt(lines[1:], delimiter=",", ndmin=2)
    return lines[0].strip().split(",")[1:], data[:, 0], data[:, 1:].T


def load_trials(path):
    """Completed trials as dicts with freq, rest_start, flicker_start, flicker_end."""
    trials = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            trial = trials.setdefault(int(row["trial"]), {"freq": float(row["freq_hz"])})
            trial[row["event"]] = float(row["time"])
    return [tr for tr in trials.values() if "flicker_end" in tr]


def mean_spectrum(windows, fs):
    """Average power spectrum in dB over windows and channels."""
    n = windows[0].shape[1]
    taper = np.hanning(n)
    power = np.mean([np.abs(np.fft.rfft(w * taper, 4 * n)) ** 2 for w in windows], axis=(0, 1))
    return np.fft.rfftfreq(4 * n, 1 / fs), 10 * np.log10(power / (fs * np.sum(taper ** 2)))


def _style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)


def draw_report(path, rows, spectra, rest_spectrum, title):
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    freqs = sorted(r["freq"] for r in rows)
    by_freq = {r["freq"]: r for r in rows}

    n_cols = 4
    n_rows = -(-len(freqs) // n_cols)
    fig = plt.figure(figsize=(12, 4 + 2.6 * n_rows), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.1)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13)
    top, bottom = fig.subfigures(2, 1, height_ratios=[4, 2.6 * n_rows])

    # 1. Gain of every trial, per frequency
    ax = top.subplots()
    _style(ax)
    ax.axhline(0, color=MUTED, linewidth=1)
    for i, freq in enumerate(freqs):
        gains = by_freq[freq]["gains"]
        if not len(gains):
            continue
        spread = np.linspace(-0.12, 0.12, len(gains)) if len(gains) > 1 else [0]
        ax.scatter(i + np.array(spread), gains, s=40, color=BLUE, alpha=0.45, edgecolors="white", linewidths=1)
        ax.plot([i - 0.25, i + 0.25], [gains.mean()] * 2, color=BLUE, linewidth=2)
        ax.annotate(f"{gains.mean():+.1f}", (i + 0.27, gains.mean()), va="center", color=INK, fontsize=10)
    ax.set_xticks(range(len(freqs)), [f"{f:g} Hz" for f in freqs])
    ax.set_xlim(-0.6, len(freqs) - 0.3)
    ax.set_ylabel("增強 (dB)", color=MUTED)
    ax.set_title("閃爍時比休息時增強多少（圓點 = 每次閃爍，橫線 = 平均）", loc="left", color=INK, fontsize=11)

    # 2. Spectrum during flicker vs rest, one panel per frequency
    axes = bottom.subplots(n_rows, n_cols, sharex=True, sharey=True, squeeze=False)
    f_rest, p_rest = rest_spectrum
    show = (f_rest >= 4) & (f_rest <= max(30, 1.1 * max(freqs)))
    for ax, freq in zip(axes.flat, freqs):
        _style(ax)
        ax.axvline(freq, color=GRID, linewidth=6, zorder=0)
        ax.plot(f_rest[show], p_rest[show], color=REST_GRAY, linewidth=1.5, label="休息")
        if freq in spectra:
            ax.plot(f_rest[show], spectra[freq][show], color=BLUE, linewidth=2, label="閃爍")
        ax.set_title(f"閃爍 {freq:g} Hz", loc="left", color=INK, fontsize=10)
    for ax in axes.flat[len(freqs):]:
        ax.set_visible(False)
    handles, labels = max((ax.get_legend_handles_labels() for ax in axes.flat), key=lambda h: len(h[1]))
    bottom.legend(handles, labels, loc="upper right", ncols=2, frameon=False, labelcolor=INK)
    bottom.suptitle("頻譜：灰色直條 = 閃爍頻率，藍線在那裡凸出 = 有反應", x=0.01, ha="left", color=INK, fontsize=11)
    bottom.supxlabel("頻率 (Hz)", color=MUTED, fontsize=10)
    bottom.supylabel("功率 (dB)", color=MUTED, fontsize=10)

    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Analyze an SSVEP recording")
    parser.add_argument("session", nargs="?", type=Path, help="Session folder (default: the latest)")
    parser.add_argument("--channels", help="Channels to score, e.g. O1,O2,Pz (default: same as when recorded)")
    parser.add_argument("--window", type=float, help="Analysis window in seconds (default: same as when recorded)")
    parser.add_argument("--max-uv", type=float, help="Ignore windows with a larger swing than this (default: same as when recorded)")
    args = parser.parse_args()

    folder = args.session
    if folder is None:
        sessions = sorted(RECORDINGS_DIR.glob("*/session.json"))
        if not sessions:
            sys.exit(f"還沒有任何錄製資料（{RECORDINGS_DIR}）。請先執行 python ssvep/record.py")
        folder = sessions[-1].parent
    if not (folder / "session.json").exists():
        sys.exit(f"{folder} 不是錄製資料夾（找不到 session.json）")

    info = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    channels = [c.strip() for c in args.channels.split(",")] if args.channels else info["scored_channels"]
    window_s = args.window or info["window_s"]
    max_uv = args.max_uv or info["max_uv"]
    fs = info["sample_rate"]

    labels, t, x = load_eeg(folder / "eeg.csv")
    missing = [c for c in channels if c not in labels]
    if missing:
        sys.exit(f"沒有這些通道：{', '.join(missing)}（可用：{', '.join(labels)}）")
    x = x[[labels.index(c) for c in channels]]
    trials = load_trials(folder / "events.csv")

    scorer = scoring.Scorer(info["freqs_hz"], fs, max_uv)
    rest_windows, flicker_windows, unusable, total = [], {}, 0, 0
    for tr in trials:
        rest = scoring.cut_windows(t, x, tr["rest_start"] + scoring.REST_SKIP_S, tr["flicker_start"], fs, window_s)
        flick = scoring.cut_windows(t, x, tr["flicker_start"] + scoring.ONSET_SKIP_S, tr["flicker_end"], fs, window_s)
        total += len(rest) + len(flick)
        scorer.add_rest(rest)
        unusable += not scorer.add_flicker(tr["freq"], flick)
        rest_windows += [w for w in rest if np.ptp(w, axis=1).max() <= max_uv]
        flicker_windows.setdefault(tr["freq"], []).extend(
            w for w in flick if np.ptp(w, axis=1).max() <= max_uv)

    rows = scorer.ranking()
    simulated = "【模擬訊號，不是真的腦波】" if info["simulated"] else ""
    print(f"{simulated}{folder}")
    print(f"通道 {', '.join(channels)}｜視窗 {window_s:g} 秒｜完成 {len(trials)}/{len(info['order_hz'])} 次閃爍"
          f"｜排除雜訊視窗 {scorer.rejected}/{total}｜無法使用 {unusable} 次\n")
    print("名次   頻率    次數   增強dB   標準差   辨識率    p值")
    for i, r in enumerate(rows, 1):
        print(f"{i:>3}  {r['freq']:>5g} Hz  {r['trials']:>4}  {r['gain_db']:>+7.1f}  {r['gain_sd']:>7.1f}"
              f"  {r['accuracy']:>7.0%}  {r['p']:>7.4f}")
    print(f"（隨便猜的辨識率約 {1 / len(rows):.0%}）\n\n{scoring.verdict(rows)}\n")

    scoring.write_results(folder / "analysis.csv", rows)
    spectra = {f: mean_spectrum(w, fs)[1] for f, w in flicker_windows.items() if w}
    if rest_windows and spectra:
        draw_report(folder / "report.png", rows, spectra, mean_spectrum(rest_windows, fs),
                    f"{simulated}SSVEP 頻率比較　{folder.name}　通道 {', '.join(channels)}")
        print(f"已存檔：{folder / 'analysis.csv'}\n        {folder / 'report.png'}")
    else:
        print("可用資料太少，沒有產生圖表。")


if __name__ == "__main__":
    main()
