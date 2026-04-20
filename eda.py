import marimo

__generated_with = "0.21.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import marimo as mo
    import json
    import numpy as np
    from pathlib import Path
    from collections import Counter, defaultdict
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    DATA_ROOT = Path("data/soccernetballanticipation")
    return Counter, DATA_ROOT, json, mo, np, plt


@app.cell
def _(mo):
    mo.md("""
    # FAANTRA EDA — SoccerNet Ball Action Anticipation (BAA)
    """)
    return


@app.cell
def _(DATA_ROOT, json):
    # クラス一覧
    CLASSES = (DATA_ROOT / "class.txt").read_text().strip().splitlines()
    CLASS_IDX = {c: i for i, c in enumerate(CLASSES)}

    # split summary (train.json, val.json, test.json は集計のみ)
    splits_summary = {}
    for _split in ("train", "val", "test"):
        _data = json.loads((DATA_ROOT / f"{_split}.json").read_text())
        splits_summary[_split] = _data[0]

    CLASSES, splits_summary
    return CLASSES, splits_summary


@app.cell
def _(mo, splits_summary):
    rows = []
    for _split, _info in splits_summary.items():
        rows.append({
            "split": _split,
            "num_clips": _info["num_clips"],
            "num_frames": _info["num_frames"],
            "avg_frames_per_clip": _info["num_frames"] // _info["num_clips"],
        })

    mo.md(f"""
    ## データセット概要

    | split | clips | total frames | avg frames/clip |
    |-------|------:|-------------:|----------------:|
    | train | {rows[0]['num_clips']:,} | {rows[0]['num_frames']:,} | {rows[0]['avg_frames_per_clip']:,} |
    | val   | {rows[1]['num_clips']:,} | {rows[1]['num_frames']:,} | {rows[1]['avg_frames_per_clip']:,} |
    | test  | {rows[2]['num_clips']:,} | {rows[2]['num_frames']:,} | {rows[2]['avg_frames_per_clip']:,} |
    """)
    return


@app.cell
def _(DATA_ROOT, json):
    # val と test の詳細アノテーション読み込み
    def load_labels(split_dir: str):
        path = DATA_ROOT / "224p" / split_dir / "Labels-ball.json"
        return json.loads(path.read_text())["videos"]

    val_videos = load_labels("valid")
    test_videos = load_labels("test")

    print(f"val clips: {len(val_videos)}, test clips: {len(test_videos)}")
    return test_videos, val_videos


@app.cell
def _(mo):
    mo.md("""
    ## アノテーション構造
    """)
    return


@app.cell
def _(mo, val_videos):
    # 1クリップのサンプル表示
    sample = val_videos[3]
    obs = sample["annotations"]["observation"]
    ant = sample["annotations"]["anticipation"]

    rows_obs = "\n".join(
        f"| {a['position']}ms | {a['label']} | {a['team']} | {a['visibility']} |"
        for a in obs
    )
    rows_ant = "\n".join(
        f"| {a['position']}ms | {a['label']} | {a['team']} | {a['visibility']} |"
        for a in ant
    ) or "| (なし) | | | |"

    mo.md(f"""
    ### サンプルクリップ: `{sample['path']}`

    **Observation** ({len(obs)} actions):

    | position | label | team | visibility |
    |----------|-------|------|------------|
    {rows_obs}

    **Anticipation** ({len(ant)} actions):

    | position | label | team | visibility |
    |----------|-------|------|------------|
    {rows_ant}
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## クラス分布（val + test）
    """)
    return


@app.cell
def _(CLASSES, Counter, plt, test_videos, val_videos):
    def collect_actions(videos):
        obs_labels = []
        ant_labels = []
        for v in videos:
            for a in v["annotations"]["observation"]:
                obs_labels.append(a["label"])
            for a in v["annotations"]["anticipation"]:
                ant_labels.append(a["label"])
        return obs_labels, ant_labels

    val_obs, val_ant = collect_actions(val_videos)
    test_obs, test_ant = collect_actions(test_videos)

    all_obs = Counter(val_obs + test_obs)
    all_ant = Counter(val_ant + test_ant)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for _ax, _counts, _title in zip(
        axes,
        [all_obs, all_ant],
        ["Observation actions", "Anticipation actions"],
    ):
        _labels = CLASSES
        _values = [_counts.get(l, 0) for l in _labels]
        _colors = plt.cm.tab10(range(len(_labels)))
        _bars = _ax.barh(_labels, _values, color=_colors)
        _ax.bar_label(_bars, fmt="%d", padding=3)
        _ax.set_title(_title)
        _ax.set_xlabel("count (val + test)")
        _ax.invert_yaxis()
    plt.tight_layout()
    fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## アクション数/クリップ分布
    """)
    return


@app.cell
def _(np, plt, test_videos, val_videos):
    def actions_per_clip(videos, kind="observation"):
        return [len(v["annotations"][kind]) for v in videos]

    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4))
    for _ax, _videos, _split in zip(axes2, [val_videos, test_videos], ["val", "test"]):
        obs_counts = actions_per_clip(_videos, "observation")
        ant_counts = actions_per_clip(_videos, "anticipation")
        _bins = range(0, max(max(obs_counts), max(ant_counts)) + 2)
        _ax.hist(obs_counts, bins=_bins, alpha=0.6, label="observation", color="steelblue")
        _ax.hist(ant_counts, bins=_bins, alpha=0.6, label="anticipation", color="tomato")
        _ax.set_title(f"{_split}: actions per clip")
        _ax.set_xlabel("# actions")
        _ax.set_ylabel("# clips")
        _ax.legend()
        _ax.axvline(np.mean(obs_counts), color="steelblue", linestyle="--", linewidth=1)
        _ax.axvline(np.mean(ant_counts), color="tomato", linestyle="--", linewidth=1)
    plt.tight_layout()
    fig2
    return (actions_per_clip,)


@app.cell
def _(actions_per_clip, mo, np, test_videos, val_videos):
    def _stats(counts):
        return {
            "mean": np.mean(counts),
            "median": np.median(counts),
            "max": max(counts),
            "0 actions": sum(1 for c in counts if c == 0),
        }

    _table_rows = []
    for _split, _videos in [("val", val_videos), ("test", test_videos)]:
        for _kind in ("observation", "anticipation"):
            _counts = actions_per_clip(_videos, _kind)
            _s = _stats(_counts)
            _table_rows.append(
                f"| {_split} | {_kind} | {_s['mean']:.1f} | {_s['median']:.0f} | {_s['max']} | {_s['0 actions']} |"
            )

    mo.md(f"""
    ### 統計サマリー

    | split | kind | mean | median | max | 0-action clips |
    |-------|------|-----:|-------:|----:|---------------:|
    {chr(10).join(_table_rows)}
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## アクション間隔の分布（position in ms）
    """)
    return


@app.cell
def _(np, plt, test_videos, val_videos):
    def inter_event_gaps(videos, kind="observation"):
        gaps = []
        for v in videos:
            positions = sorted(
                int(a["position"]) for a in v["annotations"][kind]
            )
            for i in range(1, len(positions)):
                gaps.append(positions[i] - positions[i - 1])
        return gaps

    fig3, axes3 = plt.subplots(1, 2, figsize=(12, 4))
    for _ax, _videos, _split in zip(axes3, [val_videos, test_videos], ["val", "test"]):
        _gaps = inter_event_gaps(_videos, "observation")
        _ax.hist(_gaps, bins=50, color="steelblue", edgecolor="white")
        _ax.axvline(np.mean(_gaps), color="red", linestyle="--", label=f"mean={np.mean(_gaps):.0f}ms")
        _ax.set_title(f"{_split}: inter-event gap (observation)")
        _ax.set_xlabel("gap (ms)")
        _ax.set_ylabel("count")
        _ax.legend()
    plt.tight_layout()
    fig3
    return


@app.cell
def _(mo):
    mo.md("""
    ## チーム分布（home vs away）
    """)
    return


@app.cell
def _(Counter, plt, test_videos, val_videos):
    def team_counts(videos):
        obs_teams = Counter()
        ant_teams = Counter()
        for v in videos:
            for a in v["annotations"]["observation"]:
                obs_teams[a["team"]] += 1
            for a in v["annotations"]["anticipation"]:
                ant_teams[a["team"]] += 1
        return obs_teams, ant_teams

    fig4, axes4 = plt.subplots(1, 2, figsize=(10, 4))
    all_obs_t, all_ant_t = Counter(), Counter()
    for _videos in [val_videos, test_videos]:
        _o, _a = team_counts(_videos)
        all_obs_t.update(_o)
        all_ant_t.update(_a)

    for _ax, _counts, _title in zip(
        axes4,
        [all_obs_t, all_ant_t],
        ["Observation: team", "Anticipation: team"],
    ):
        _teams = list(_counts.keys())
        _vals = [_counts[t] for t in _teams]
        _ax.pie(_vals, labels=_teams, autopct="%1.1f%%", colors=["#4c72b0", "#dd8452"])
        _ax.set_title(_title)
    plt.tight_layout()
    fig4
    return


@app.cell
def _(mo):
    mo.md("""
    ## Anticipation actions の position 分布（クリップ内時刻）
    """)
    return


@app.cell
def _(CLASSES, plt, test_videos, val_videos):
    # クリップ内のどの時点に anticipation action が来るか（ms）
    ant_positions_by_class = {c: [] for c in CLASSES}
    for _videos in [val_videos, test_videos]:
        for _v in _videos:
            for a in _v["annotations"]["anticipation"]:
                ant_positions_by_class[a["label"]].append(int(a["position"]))

    fig5, ax5 = plt.subplots(figsize=(12, 5))
    for i, cls in enumerate(CLASSES):
        positions = ant_positions_by_class[cls]
        if positions:
            ax5.scatter(
                positions,
                [i] * len(positions),
                alpha=0.15,
                s=10,
                color=plt.cm.tab10(i),
            )
    ax5.set_yticks(range(len(CLASSES)))
    ax5.set_yticklabels(CLASSES)
    ax5.set_xlabel("position in clip (ms)")
    ax5.set_title("Anticipation action positions by class (val + test)")
    plt.tight_layout()
    fig5
    return


@app.cell
def _(mo):
    mo.md("""
    ## n_query=8 との対比：anticipationアクション数の分布
    """)
    return


@app.cell
def _(mo, plt, test_videos, val_videos):
    N_QUERY = 8
    ant_counts_all = []
    for _videos in [val_videos, test_videos]:
        for v in _videos:
            ant_counts_all.append(len(v["annotations"]["anticipation"]))

    over = sum(1 for c in ant_counts_all if c > N_QUERY)
    total = len(ant_counts_all)

    fig6, ax6 = plt.subplots(figsize=(8, 4))
    bins = range(0, max(ant_counts_all) + 2)
    ax6.hist(ant_counts_all, bins=bins, color="tomato", edgecolor="white")
    ax6.axvline(N_QUERY, color="black", linestyle="--", label=f"n_query={N_QUERY}")
    ax6.set_xlabel("# anticipation actions per clip")
    ax6.set_ylabel("# clips")
    ax6.set_title("Anticipation actions per clip (val + test)")
    ax6.legend()
    plt.tight_layout()

    mo.vstack([
        fig6,
        mo.md(f"n_query={N_QUERY} を超えるクリップ: **{over}/{total}** ({100*over/total:.1f}%)"),
    ])
    return


@app.cell
def _(mo):
    mo.md("## クラス頻度分布 — split 別（val / test）")


@app.cell
def _(CLASSES, np, plt, test_videos, val_videos):
    _x = np.arange(len(CLASSES))
    _w = 0.2

    fig7, axes7 = plt.subplots(1, 2, figsize=(14, 5))
    _kinds = [("observation", "obs"), ("anticipation", "ant")]
    _splits = [("val", val_videos), ("test", test_videos)]
    _colors = ["steelblue", "tomato"]

    for _ax, (_kind, _kind_label) in zip(axes7, _kinds):
        for _i, (_sname, _videos) in enumerate(_splits):
            _counts = [
                sum(1 for v in _videos for a in v["annotations"][_kind] if a["label"] == cls)
                for cls in CLASSES
            ]
            _bars = _ax.bar(_x + _i * _w - _w / 2, _counts, _w, label=_sname, color=_colors[_i], alpha=0.8)
        _ax.set_xticks(_x)
        _ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8)
        _ax.set_title(f"{_kind_label}: val vs test")
        _ax.set_ylabel("count")
        _ax.legend()
    plt.tight_layout()
    fig7


@app.cell
def _(mo):
    mo.md("## ant / obs 比率（クラス別）")


@app.cell
def _(CLASSES, np, plt, test_videos, val_videos):
    _all_videos = val_videos + test_videos
    _obs_cnt = np.array([
        sum(1 for v in _all_videos for a in v["annotations"]["observation"] if a["label"] == cls)
        for cls in CLASSES
    ])
    _ant_cnt = np.array([
        sum(1 for v in _all_videos for a in v["annotations"]["anticipation"] if a["label"] == cls)
        for cls in CLASSES
    ])
    _ratios = _ant_cnt / np.where(_obs_cnt > 0, _obs_cnt, 1)

    fig8, ax8 = plt.subplots(figsize=(10, 4))
    _bars8 = ax8.bar(CLASSES, _ratios, color=plt.cm.tab10(range(len(CLASSES))))
    ax8.bar_label(_bars8, fmt="%.3f", fontsize=8)
    ax8.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8)
    ax8.set_ylabel("anticipation / observation")
    ax8.set_title("ant/obs ratio per class (val + test) — すべて ≈ 1/6")
    ax8.axhline(1/6, color="red", linestyle="--", linewidth=1, label="1/6")
    ax8.legend()
    plt.tight_layout()
    fig8


@app.cell
def _(mo):
    mo.md("## クリップ構造とモデル入力窓")


@app.cell
def _(mo):
    # 定数
    FPS = 25
    STRIDE = 4
    OBS_FRAMES = 32       # obs_len
    PRED_FRAMES = 32      # pred_len = ceil(5*25/4)
    CLIP_FRAMES = 750     # 全クリップ長

    obs_sec   = OBS_FRAMES * STRIDE / FPS      # 5.12s
    pred_sec  = PRED_FRAMES * STRIDE / FPS     # 5.12s
    clip_sec  = CLIP_FRAMES / FPS              # 30s
    obs_start = clip_sec - obs_sec             # 24.88s

    mo.md(f"""
### 時間軸の内訳

| 区間 | 長さ | 備考 |
|------|-----:|------|
| クリップ全体 | **{clip_sec:.0f}秒** | 750 frames @25fps |
| モデル入力（observation） | **{obs_sec:.2f}秒** | 末尾 {OBS_FRAMES}×stride{STRIDE} frames（{obs_start:.1f}s〜{clip_sec:.0f}s） |
| 予測対象（anticipation） | **{pred_sec:.2f}秒** | クリップ終了後 0〜5s |
| **未活用の obs annotation** | **{obs_start:.1f}秒分** | annotation はあるがモデルに渡していない |
""")
    return FPS, STRIDE, OBS_FRAMES, PRED_FRAMES, CLIP_FRAMES, obs_sec, pred_sec, clip_sec, obs_start


@app.cell
def _(CLIP_FRAMES, FPS, OBS_FRAMES, STRIDE, mo, np, plt, test_videos, val_videos):
    # モデルが「見える」obs events の割合
    _obs_window_start_ms = (CLIP_FRAMES - OBS_FRAMES * STRIDE) / FPS * 1000  # 24880ms

    _in_window, _out_window = 0, 0
    for _videos in [val_videos, test_videos]:
        for _v in _videos:
            for _a in _v["annotations"]["observation"]:
                if int(_a["position"]) >= _obs_window_start_ms:
                    _in_window += 1
                else:
                    _out_window += 1

    _total = _in_window + _out_window
    _pct_in = 100 * _in_window / _total
    _pct_out = 100 * _out_window / _total

    # 棒グラフ
    fig9, ax9 = plt.subplots(figsize=(6, 3))
    ax9.bar(["モデルが見える\n(末尾5.12s以降)", "モデルが見えない\n(〜24.88s)"],
            [_in_window, _out_window], color=["steelblue", "lightgray"], edgecolor="white")
    ax9.bar_label(ax9.containers[0], labels=[f"{_in_window:,}\n({_pct_in:.1f}%)", f"{_out_window:,}\n({_pct_out:.1f}%)"])
    ax9.set_ylabel("observation events (val+test)")
    ax9.set_title("obs annotation のうちモデルが実際に見ている割合")
    plt.tight_layout()

    mo.vstack([
        fig9,
        mo.md(f"obs annotation の **{_pct_out:.1f}%（{_out_window:,}件）** はモデルに渡っていない"),
    ])


if __name__ == "__main__":
    app.run()
