import marimo

__generated_with = "0.21.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import json
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from pathlib import Path
    from PIL import Image

    DATA_ROOT = Path("data/soccernetballanticipation/224p")
    PRED_ROOT = Path("save/faantra_224pmodel/transformer/preds")
    CLASSES = Path("data/soccernetballanticipation/class.txt").read_text().strip().splitlines()
    SPLITS = ["valid", "test"]
    return (
        CLASSES,
        DATA_ROOT,
        Image,
        PRED_ROOT,
        SPLITS,
        json,
        mo,
        mpatches,
        plt,
    )


@app.cell
def _(mo):
    mo.md("""
    # FAANTRA ビジュアライザ — アノテーション & 予測
    """)
    return


@app.cell
def _(PRED_ROOT, SPLITS, mo):
    # split選択
    split_has_pred = [s for s in SPLITS if (PRED_ROOT / s / "results_anticipation.json").exists()]
    split_select = mo.ui.dropdown(
        options=split_has_pred if split_has_pred else SPLITS,
        value=split_has_pred[0] if split_has_pred else SPLITS[0],
        label="Split",
    )
    split_select
    return (split_select,)


@app.cell
def _(DATA_ROOT, PRED_ROOT, json, split_select):
    _split = split_select.value

    # GT アノテーション読み込み
    gt_videos = json.loads((DATA_ROOT / _split / "Labels-ball.json").read_text())["videos"]
    gt_by_clip = {v["path"].split("/")[0]: v for v in gt_videos}

    # 予測読み込み（存在する場合のみ）
    _pred_path = PRED_ROOT / _split / "results_anticipation.json"
    if _pred_path.exists():
        pred_videos = json.loads(_pred_path.read_text())["videos"]
        pred_by_clip = {v["path"]: v for v in pred_videos}
    else:
        pred_by_clip = {}

    clip_names = sorted(gt_by_clip.keys(), key=lambda x: int(x.split("_")[1]))
    print(f"{_split}: {len(clip_names)} clips, pred available: {len(pred_by_clip) > 0}")
    return clip_names, gt_by_clip, pred_by_clip


@app.cell
def _(clip_names, mo):
    clip_slider = mo.ui.slider(
        start=1,
        stop=len(clip_names),
        step=1,
        value=1,
        label="Clip index",
        show_value=True,
    )
    clip_slider
    return (clip_slider,)


@app.cell
def _(clip_names, clip_slider, gt_by_clip, mo, pred_by_clip):
    _clip_name = clip_names[clip_slider.value - 1]
    _gt = gt_by_clip[_clip_name]
    _pred = pred_by_clip.get(_clip_name, None)

    _obs = _gt["annotations"]["observation"]
    _ant_gt = _gt["annotations"]["anticipation"]
    _ant_pred = _pred["annotations"]["anticipation"] if _pred else []

    rows = []
    rows.append(f"**Clip:** `{_clip_name}`")
    rows.append(f"- GT observation: {len(_obs)} actions")
    rows.append(f"- GT anticipation: {len(_ant_gt)} actions")
    rows.append(f"- 予測 anticipation: {len(_ant_pred)} actions")
    mo.md("\n".join(rows))
    return


@app.cell
def _(mo):
    mo.md("""
    ## タイムライン
    """)
    return


@app.cell
def _(
    CLASSES,
    clip_names,
    clip_slider,
    gt_by_clip,
    mpatches,
    plt,
    pred_by_clip,
):
    _clip_name = clip_names[clip_slider.value - 1]
    _gt = gt_by_clip[_clip_name]
    _pred = pred_by_clip.get(_clip_name, None)

    _obs = _gt["annotations"]["observation"]
    _ant_gt = _gt["annotations"]["anticipation"]
    _ant_pred = _pred["annotations"]["anticipation"] if _pred else []

    # クラスカラー
    _cmap = plt.cm.tab10
    _class_color = {c: _cmap(i) for i, c in enumerate(CLASSES)}

    fig_tl, ax_tl = plt.subplots(figsize=(14, 4))

    # 観察窓 / 予見窓の背景
    _all_pos = (
        [int(a["position"]) for a in _obs]
        + [int(a["position"]) for a in _ant_gt]
        + [int(a["position"]) for a in _ant_pred]
    )
    _xmax = max(_all_pos) + 2000 if _all_pos else 35000

    # observation を先頭アクションから最後まで
    _obs_end = max((int(a["position"]) for a in _obs), default=15000)
    ax_tl.axvspan(0, _obs_end, alpha=0.08, color="steelblue", label="observation window")
    ax_tl.axvline(_obs_end, color="steelblue", linewidth=1.5, linestyle="--")

    # GT observation
    for _a in _obs:
        _pos = int(_a["position"])
        _col = _class_color.get(_a["label"], "gray")
        ax_tl.scatter(_pos, 2, color=_col, s=80, zorder=5, marker="o")
        ax_tl.text(_pos, 2.15, _a["label"][:4], fontsize=6, ha="center", color=_col, rotation=45)

    # GT anticipation
    for _a in _ant_gt:
        _pos = int(_a["position"])
        _col = _class_color.get(_a["label"], "gray")
        ax_tl.scatter(_pos, 1, color=_col, s=80, zorder=5, marker="^")
        ax_tl.text(_pos, 1.15, _a["label"][:4], fontsize=6, ha="center", color=_col, rotation=45)

    # 予測 anticipation（サイズ=confidence）
    for _a in _ant_pred:
        _pos = int(_a["position"])
        _conf = float(_a["confidence"])
        _col = _class_color.get(_a["label"], "gray")
        ax_tl.scatter(_pos, 0, color=_col, s=max(30, _conf * 300), zorder=5, marker="D", alpha=0.8)
        ax_tl.text(_pos, 0.15, _a["label"][:4], fontsize=6, ha="center", color=_col, rotation=45)

    ax_tl.set_yticks([0, 1, 2])
    ax_tl.set_yticklabels(["予測(ant)", "GT(ant)", "GT(obs)"])
    ax_tl.set_xlabel("position (ms)")
    ax_tl.set_xlim(-500, _xmax)
    ax_tl.set_ylim(-0.5, 3)
    ax_tl.set_title(f"Timeline: {_clip_name}  (◆=予測, ▲=GT ant, ●=GT obs  ◆のサイズ=confidence)")
    ax_tl.grid(axis="x", alpha=0.3)

    # クラス凡例
    _legend = [mpatches.Patch(color=_class_color[c], label=c) for c in CLASSES]
    ax_tl.legend(handles=_legend, loc="upper right", fontsize=7, ncol=2)
    plt.tight_layout()
    fig_tl
    return


@app.cell
def _(mo):
    mo.md("""
    ## 予測の信頼度（confidence）
    """)
    return


@app.cell
def _(CLASSES, clip_names, clip_slider, gt_by_clip, plt, pred_by_clip):
    _clip_name = clip_names[clip_slider.value - 1]
    _pred = pred_by_clip.get(_clip_name, None)
    _ant_gt = gt_by_clip[_clip_name]["annotations"]["anticipation"]
    _ant_pred = _pred["annotations"]["anticipation"] if _pred else []

    if not _ant_pred:
        fig_conf, ax_conf = plt.subplots(figsize=(8, 2))
        ax_conf.text(0.5, 0.5, "予測なし", ha="center", va="center", transform=ax_conf.transAxes)
    else:
        _n = len(_ant_pred)
        fig_conf, axes_conf = plt.subplots(1, _n, figsize=(max(6, _n * 3), 3))
        if _n == 1:
            axes_conf = [axes_conf]
        for _ax, _a in zip(axes_conf, _ant_pred):
            _vect = _a["confidence_vect"]
            _colors = ["tomato" if i == CLASSES.index(_a["label"]) + 1 else "steelblue"
                       for i in range(len(_vect))]
            _ax.bar(range(len(_vect)), _vect, color=_colors)
            _ax.set_xticks(range(len(_vect)))
            _ax.set_xticklabels(["BG"] + [c[:4] for c in CLASSES], rotation=45, fontsize=7)
            _ax.set_title(f"{_a['position']}ms\n→{_a['label']}\n(conf={_a['confidence']:.2f})", fontsize=8)
            _ax.set_ylim(0, 1)
    plt.tight_layout()
    fig_conf
    return


@app.cell
def _(mo):
    mo.md("""
    ## フレームサムネイル（観察窓の中頃・末尾）
    """)
    return


@app.cell
def _(DATA_ROOT, Image, clip_names, clip_slider, mo, plt, split_select):
    _clip_name = clip_names[clip_slider.value - 1]
    _clip_dir = DATA_ROOT / split_select.value / _clip_name

    # 観察窓 = 最初の375フレーム(15秒) → 中頃=187, 末尾=375
    _show_frames = [1, 188, 375, 563, 750]
    _labels_f = ["frame1 (0s)", "frame188 (7.5s)", "frame375 (15s)", "frame563 (22.5s)", "frame750 (30s)"]

    fig_frames, axes_f = plt.subplots(1, len(_show_frames), figsize=(15, 3))
    _any_loaded = False
    for _ax, _fn, _lb in zip(axes_f, _show_frames, _labels_f):
        _fpath = _clip_dir / f"frame{_fn}.jpg"
        if _fpath.exists():
            _img = Image.open(_fpath)
            _ax.imshow(_img)
            _any_loaded = True
        else:
            _ax.text(0.5, 0.5, "not found", ha="center", va="center", transform=_ax.transAxes)
        _ax.set_title(_lb, fontsize=8)
        _ax.axis("off")
    plt.tight_layout()

    if _any_loaded:
        fig_frames
    else:
        mo.md("フレームが見つかりません")
    return


@app.cell
def _(mo):
    mo.md("""
    ---
    ## アニメーションプレーヤー
    """)
    return


@app.cell
def _(mo):
    load_btn = mo.ui.run_button(label="▶ Load & Play")
    load_btn
    return (load_btn,)


@app.cell
def _(
    CLASSES,
    DATA_ROOT,
    clip_names,
    clip_slider,
    gt_by_clip,
    json,
    load_btn,
    mo,
    pred_by_clip,
    split_select,
):
    import base64, uuid

    # ユニークID（複数セルが同時に存在してもIDが衝突しない）
    _uid = f"player_{uuid.uuid4().hex[:8]}"

    # tab10 カラー（RGBA→hex）
    import matplotlib
    _cmap = matplotlib.colormaps["tab10"]
    def _hex(cls):
        r, g, b, _ = _cmap(CLASSES.index(cls))
        return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"

    mo.stop(not load_btn.value, mo.md("↑ Load ボタンを押すと映像を読み込みます"))

    _clip_name = clip_names[clip_slider.value - 1]
    _clip_dir  = DATA_ROOT / split_select.value / _clip_name
    _gt   = gt_by_clip[_clip_name]
    _pred = pred_by_clip.get(_clip_name, None)

    # --- フレームを base64 でロード（毎10フレーム = 75枚） ---
    FRAME_STRIDE = 10
    _frame_nums = list(range(1, 751, FRAME_STRIDE))
    _b64_frames = []
    for _fn in _frame_nums:
        _fp = _clip_dir / f"frame{_fn}.jpg"
        if _fp.exists():
            with open(_fp, "rb") as _f:
                _b64_frames.append(base64.b64encode(_f.read()).decode())
        else:
            _b64_frames.append("")

    # --- アノテーション JSON ---
    _obs_events  = [{"pos": int(a["position"]), "label": a["label"], "color": _hex(a["label"])}
                    for a in _gt["annotations"]["observation"]]
    _ant_gt_events = [{"pos": int(a["position"]), "label": a["label"], "color": _hex(a["label"])}
                      for a in _gt["annotations"]["anticipation"]]
    _ant_pred_events = []
    if _pred:
        for a in _pred["annotations"]["anticipation"]:
            _ant_pred_events.append({
                "pos": int(a["position"]),
                "label": a["label"],
                "color": _hex(a["label"]),
                "conf": float(a["confidence"]),
            })

    _data_js = json.dumps({
        "frames": _b64_frames,
        "frameStride": FRAME_STRIDE,
        "fps": 25,
        "obs": _obs_events,
        "ant_gt": _ant_gt_events,
        "ant_pred": _ant_pred_events,
        "clipName": _clip_name,
        "classes": CLASSES,
        "colors": [_hex(c) for c in CLASSES],
    })

    _html = f"""
<style>
  #{_uid} {{ font-family: monospace; background: #111; color: #eee; padding: 12px; border-radius: 8px; }}
  #{_uid} .vid-frame {{ display: block; margin: 0 auto; border: 1px solid #444; }}
  #{_uid} .controls {{ display: flex; align-items: center; gap: 12px; margin: 8px 0; flex-wrap: wrap; }}
  #{_uid} .tl-svg {{ width: 100%; display: block; cursor: crosshair; }}
  #{_uid} .ctrl-btn {{ background: #333; color: #eee; border: 1px solid #555; border-radius: 4px;
               padding: 4px 12px; cursor: pointer; font-size: 14px; }}
  #{_uid} .ctrl-btn:hover {{ background: #555; }}
  #{_uid} select {{ background: #333; color: #eee; border: 1px solid #555; border-radius: 4px; padding: 2px 6px; }}
</style>
<div id="{_uid}">
  <div style="text-align:center; margin-bottom:6px; font-size:13px;">{_clip_name} — {split_select.value}</div>
  <img class="vid-frame" width="398" height="224" src="" />
  <div class="controls">
    <button class="ctrl-btn playbtn">▶</button>
    <span class="timedisp" style="min-width:80px;">0.0s / 30.0s</span>
    <label>速度:
      <select class="speedsel">
        <option value="0.5">0.5x</option>
        <option value="1" selected>1x</option>
        <option value="2">2x</option>
        <option value="4">4x</option>
      </select>
    </label>
    <span style="font-size:11px; color:#aaa;">● GT obs &nbsp;▲ GT ant &nbsp;◆ 予測(サイズ=conf)</span>
  </div>
  <svg class="tl-svg" height="100"></svg>
</div>

<script>
setTimeout(function(){{
  const root = document.getElementById('{_uid}');
  if (!root) return;
  const D = {_data_js};
  const frames = D.frames;
  const FPS = D.fps;
  const STRIDE = D.frameStride;
  const TOTAL_MS = 30000;
  const ANT_END_MS = 35000;
  const OBS_INPUT_START_MS = (750 - 32*4) / FPS * 1000;

  const img     = root.querySelector('.vid-frame');
  const playbtn = root.querySelector('.playbtn');
  const timedisp= root.querySelector('.timedisp');
  const speedsel= root.querySelector('.speedsel');
  const svg     = root.querySelector('.tl-svg');

  let curFrame = 0;
  let playing = false;
  let timer = null;

  function msOfFrame(i) {{ return i * STRIDE / FPS * 1000; }}

  function showFrame(i) {{
    curFrame = Math.max(0, Math.min(frames.length - 1, i));
    if (frames[curFrame]) img.src = 'data:image/jpeg;base64,' + frames[curFrame];
    const ms = msOfFrame(curFrame);
    timedisp.textContent = (ms/1000).toFixed(1) + 's / 30.0s';
    updateCursor(ms);
  }}

  // --- Timeline SVG ---
  const W = 800, H = 100, PX = 30;
  const TW = W - PX*2;
  svg.setAttribute('viewBox', `0 0 ${{W}} ${{H}}`);

  function msToX(ms) {{ return PX + (ms / ANT_END_MS) * TW; }}

  function mkRect(x1, x2, y, h, fill, opacity) {{
    const r = document.createElementNS('http://www.w3.org/2000/svg','rect');
    r.setAttribute('x', x1); r.setAttribute('y', y);
    r.setAttribute('width', x2-x1); r.setAttribute('height', h);
    r.setAttribute('fill', fill); r.setAttribute('opacity', opacity);
    return r;
  }}
  svg.appendChild(mkRect(msToX(0), msToX(TOTAL_MS), 0, H, '#1a3a5c', 0.5));
  svg.appendChild(mkRect(msToX(OBS_INPUT_START_MS), msToX(TOTAL_MS), 0, H, '#2a6090', 0.7));
  svg.appendChild(mkRect(msToX(TOTAL_MS), msToX(ANT_END_MS), 0, H, '#5c3a1a', 0.5));

  function mkLine(x, color, dash) {{
    const l = document.createElementNS('http://www.w3.org/2000/svg','line');
    l.setAttribute('x1', x); l.setAttribute('x2', x);
    l.setAttribute('y1', 0); l.setAttribute('y2', H);
    l.setAttribute('stroke', color); l.setAttribute('stroke-width', 1.5);
    if (dash) l.setAttribute('stroke-dasharray', dash);
    return l;
  }}
  svg.appendChild(mkLine(msToX(TOTAL_MS), '#888', '4,3'));
  svg.appendChild(mkLine(msToX(OBS_INPUT_START_MS), '#4a90d9', '3,3'));

  function mkText(x, y, text, color, size) {{
    const t = document.createElementNS('http://www.w3.org/2000/svg','text');
    t.setAttribute('x', x); t.setAttribute('y', y);
    t.setAttribute('fill', color || '#ccc'); t.setAttribute('font-size', size || 9);
    t.setAttribute('text-anchor', 'middle');
    t.textContent = text;
    return t;
  }}
  svg.appendChild(mkText(msToX(TOTAL_MS/2), H-3, 'obs annotation (30s)', '#8ab'));
  svg.appendChild(mkText((msToX(OBS_INPUT_START_MS)+msToX(TOTAL_MS))/2, H-3, 'model input', '#6af'));
  svg.appendChild(mkText((msToX(TOTAL_MS)+msToX(ANT_END_MS))/2, H-3, 'ant (5s)', '#fa8'));

  for (let s=0; s<=35; s+=5) {{
    const x = msToX(s*1000);
    svg.appendChild(mkLine(x, '#555'));
    svg.appendChild(mkText(x, 10, s+'s', '#aaa', 8));
  }}

  function mkMarker(x, y, shape, color, size, tipText) {{
    let el;
    if (shape === 'circle') {{
      el = document.createElementNS('http://www.w3.org/2000/svg','circle');
      el.setAttribute('cx', x); el.setAttribute('cy', y); el.setAttribute('r', size);
    }} else if (shape === 'triangle') {{
      el = document.createElementNS('http://www.w3.org/2000/svg','polygon');
      el.setAttribute('points', `${{x}},${{y-size}} ${{x-size}},${{y+size}} ${{x+size}},${{y+size}}`);
    }} else {{
      el = document.createElementNS('http://www.w3.org/2000/svg','polygon');
      el.setAttribute('points', `${{x}},${{y-size}} ${{x+size}},${{y}} ${{x}},${{y+size}} ${{x-size}},${{y}}`);
    }}
    el.setAttribute('fill', color); el.setAttribute('opacity', 0.9);
    const tt = document.createElementNS('http://www.w3.org/2000/svg','title');
    tt.textContent = tipText; el.appendChild(tt);
    return el;
  }}

  D.obs.forEach(e => {{
    svg.appendChild(mkMarker(msToX(e.pos), 40, 'circle', e.color, 5, e.label+' '+(e.pos/1000).toFixed(1)+'s'));
  }});
  D.ant_gt.forEach(e => {{
    svg.appendChild(mkMarker(msToX(e.pos), 55, 'triangle', e.color, 6, 'GT: '+e.label+' '+(e.pos/1000).toFixed(1)+'s'));
  }});
  D.ant_pred.forEach(e => {{
    svg.appendChild(mkMarker(msToX(e.pos), 70, 'diamond', e.color, 4+e.conf*10, 'Pred: '+e.label+' '+(e.pos/1000).toFixed(1)+'s conf='+e.conf.toFixed(2)));
  }});

  svg.appendChild(mkText(PX-4, 42, '●obs', '#8ab', 8));
  svg.appendChild(mkText(PX-4, 57, '▲ant', '#fa8', 8));
  svg.appendChild(mkText(PX-4, 72, '◆pred', '#af8', 8));

  const cursor = document.createElementNS('http://www.w3.org/2000/svg','line');
  cursor.setAttribute('y1', 0); cursor.setAttribute('y2', H);
  cursor.setAttribute('stroke', '#ff4444'); cursor.setAttribute('stroke-width', 2);
  svg.appendChild(cursor);

  function updateCursor(ms) {{
    const x = msToX(ms);
    cursor.setAttribute('x1', x); cursor.setAttribute('x2', x);
  }}

  svg.addEventListener('click', function(ev) {{
    const rect = svg.getBoundingClientRect();
    const px = (ev.clientX - rect.left) / rect.width * W;
    const ms = (px - PX) / TW * ANT_END_MS;
    showFrame(Math.round(ms / 1000 * FPS / STRIDE));
  }});

  function tick() {{
    showFrame(curFrame + 1);
    if (curFrame >= frames.length - 1) {{ stopPlay(); curFrame = 0; }}
  }}
  function startPlay() {{
    playing = true; playbtn.textContent = '⏸';
    timer = setInterval(tick, Math.round(STRIDE/FPS*1000/parseFloat(speedsel.value)));
  }}
  function stopPlay() {{
    playing = false; playbtn.textContent = '▶';
    clearInterval(timer);
  }}

  playbtn.addEventListener('click', () => playing ? stopPlay() : startPlay());
  speedsel.addEventListener('change', () => {{ if (playing) {{ stopPlay(); startPlay(); }} }});

  showFrame(0);
}}, 100);
</script>
"""
    mo.Html(_html)
    return


if __name__ == "__main__":
    app.run()
