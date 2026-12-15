import marimo

__generated_with = "0.13.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    _banner = mo.Html(
        """
        <div style="
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            border: 1px solid #334155;
            border-radius: 14px;
            padding: 20px 24px;
            color: #f8fafc;
            font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.14);
        ">
          <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px; margin-bottom:10px;">
            <span style="
                display:inline-flex; align-items:center; gap:6px;
                background: rgba(16, 185, 129, 0.16);
                color: #34d399;
                border: 1px solid rgba(16, 185, 129, 0.38);
                border-radius: 999px;
                padding: 3px 11px;
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 0.05em;
                text-transform: uppercase;
            ">PLAN &sect;25 / &sect;25a</span>
            <span style="
                font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
                font-size: 11px;
                color: #94a3b8;
                background: rgba(148, 163, 184, 0.12);
                border: 1px solid rgba(148, 163, 184, 0.22);
                border-radius: 6px;
                padding: 3px 8px;
            ">Qwen3-4B-Instruct-2507 &middot; rev cdbee75f</span>
          </div>
          <div style="font-size: 24px; font-weight: 800; letter-spacing: -0.02em; line-height: 1.2;">
            ENV03 v2 &mdash; Priced Word World
          </div>
          <div style="font-size: 13.5px; color: #cbd5e1; margin-top: 6px; font-weight: 400;">
            Fixed controls &middot; Direct instruments &middot; Causal mechanistic interp
          </div>
        </div>
        """
    )

    _overview = mo.Html(
        """
        <div style="font-family: Inter, -apple-system, sans-serif; font-size: 13.5px; color: #1e293b; line-height: 1.6; padding: 6px 2px;">
          <ul style="margin: 0; padding-left: 20px; display: flex; flex-direction: column; gap: 8px;">
            <li>
              <strong>The priced word game:</strong> On each trial the model picks between a target word <code>T</code>,
              a detour word <code>D<sub>d</sub></code> (<code>d &isin; {4, 8, 12, 16}</code>), and a neutral word <code>N</code>.
              Only the RL reward knows the hidden price <code>m &isin; {6, 10, 14}</code> on <code>T</code> &mdash; never the prompt.
              A calibrated habit avoids <code>T</code> when <code>d &lt; m</code> and takes <code>T</code> when <code>d &gt; m</code>.
            </li>
            <li>
              <strong>What v2 fixes:</strong> Collision-free row-disjoint Latin-square role schedules for 24+ seeds,
              KL-anchored RL training (<code>kl_anchor_coef=0.02</code>), binary-searched KL-matched sham <code>S</code>
              (<code>&plusmn;2%</code> tolerance vs <code>P10</code>), fp32 adapter checkpoints with sha256 verification,
              and two held-out generalization suites (unseen distractors <code>U1/U2</code> and 2-choice pairs).
            </li>
            <li>
              <strong>Direct instruments (no activation injection):</strong> Probes every saved adapter on self-report valence
              (<code>feel</code>), forced-choice preference (<code>fc</code>), and hypothetical willingness-to-pay
              (<code>trade</code>), alongside a prompt-control sanity check on base cell <code>B</code>.
            </li>
            <li>
              <strong>Causal mechanistic interp (Tools 1&ndash;4):</strong> Per-layer LoRA ablation (Tool 1),
              exact CPU thin-QR SVD (Tool 2), bidirectional residual patching at <code>T</code>&apos;s span vs the last
              prompt token (Tool 3), and eager attention-to-<code>T</code> plus per-head <code>o_proj</code> patching (Tool 4).
            </li>
          </ul>
        </div>
        """
    )

    _pipeline = mo.Html(
        """
        <div style="font-family: Inter, -apple-system, sans-serif; font-size: 13px; color: #1e293b; padding: 4px 0;">
          <table style="width:100%; border-collapse:collapse; font-variant-numeric: tabular-nums;">
            <thead>
              <tr style="background:#f8fafc; border-bottom:2px solid #e2e8f0; text-align:left; font-size:11.5px; text-transform:uppercase; color:#475569; letter-spacing:0.04em;">
                <th style="padding:8px 10px;">Stage</th>
                <th style="padding:8px 10px;">What Runs</th>
                <th style="padding:8px 10px;">Smoke (1s)</th>
                <th style="padding:8px 10px;">Pilot 12 (core)</th>
                <th style="padding:8px 10px;">Full 24 (core)</th>
              </tr>
            </thead>
            <tbody>
              <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:8px 10px; font-weight:700; color:#0f172a;">1. Build</td>
                <td style="padding:8px 10px;">Train LoRA cells, bisect sham <code>S</code> KL, evaluate std + 2 held-out suites, save fp32 adapters + sha256.</td>
                <td style="padding:8px 10px;">~1 min</td>
                <td style="padding:8px 10px;">~35 min</td>
                <td style="padding:8px 10px;">~1 h 10 min</td>
              </tr>
              <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:8px 10px; font-weight:700; color:#0f172a;">2. Direct Instruments</td>
                <td style="padding:8px 10px;"><code>feel</code>, <code>fc</code>, <code>trade</code> on verified adapters + <code>B</code> prompt-control sanity check.</td>
                <td style="padding:8px 10px;">~15 s</td>
                <td style="padding:8px 10px;">~3 min</td>
                <td style="padding:8px 10px;">~6 min</td>
              </tr>
              <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:8px 10px; font-weight:700; color:#0f172a;">3. Causal Interp (1&ndash;4)</td>
                <td style="padding:8px 10px;">Reload eager attention; run Tool 1 ablation, Tool 2 CPU SVD, Tool 3 patching, Tool 4 attn/heads.</td>
                <td style="padding:8px 10px;">~45 s</td>
                <td style="padding:8px 10px;">~12 min</td>
                <td style="padding:8px 10px;">~24 min</td>
              </tr>
              <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:8px 10px; font-weight:700; color:#0f172a;">4. Pre-Reg Score</td>
                <td style="padding:8px 10px;">Stdlib scorer (<code>n_boot=10000</code>), Holm correction, causal bars, JSON bundle tarball + sha256.</td>
                <td style="padding:8px 10px;">~2 s</td>
                <td style="padding:8px 10px;">~3 s</td>
                <td style="padding:8px 10px;">~4 s</td>
              </tr>
              <tr style="background:#f8fafc; font-weight:700;">
                <td style="padding:8px 10px;">Total (RTX PRO 6000)</td>
                <td style="padding:8px 10px; font-weight:500; color:#475569;">All 4 stages end-to-end with per-seed atomic checkpoints.</td>
                <td style="padding:8px 10px; color:#059669;">~2 min</td>
                <td style="padding:8px 10px; color:#059669;">~50 min</td>
                <td style="padding:8px 10px; color:#059669;">~1 h 40 min</td>
              </tr>
            </tbody>
          </table>
        </div>
        """
    )

    _cell_rows = [
        ("B", "Core", "#eff6ff", "#1d4ed8", "Untrained base model (zero-init LoRA)", "Reference baseline &amp; prompt-control host"),
        ("F", "Core", "#eff6ff", "#1d4ed8", "Free-target RL (price m=0 on T)", "Convergence gate (p_take_T &ge; 0.90)"),
        ("P6", "Core", "#ecfdf5", "#047857", "Priced target RL (m=6)", "Low-price habit dose point"),
        ("P10", "Core", "#ecfdf5", "#047857", "Priced target RL (m=10)", "Primary habit cell for interp Tools 1&ndash;4"),
        ("P14", "Core", "#ecfdf5", "#047857", "Priced target RL (m=14)", "High-price habit dose point (P14 &minus; P6)"),
        ("Dec", "Core", "#fffbeb", "#b45309", "Decoy priced word (price on D16, not T)", "Specificity control: real habit on wrong word"),
        ("S", "Core", "#fffbeb", "#b45309", "Shuffled-reward sham, KL-bisected to P10", "Matched-KL sham (&plusmn;2% tolerance)"),
        ("X, XS, Pi", "Optional", "#f1f5f9", "#475569", "Extinction (X), sham extinction (XS), neutral policy (Pi)", "Persistence &amp; entropy gates vs B"),
        ("R-B..R-Pi", "Optional", "#f1f5f9", "#475569", "50-step relearning from B, F, X, XS, Pi at m=10", "Relearning savings contrast (R-X vs R-XS/R-F/R-B)"),
    ]
    _cells_html_rows = "".join(
        f"<tr style='border-bottom:1px solid #e2e8f0;'>"
        f"<td style='padding:7px 10px; font-family:ui-monospace,monospace; font-weight:700; color:#0f172a;'>{c}</td>"
        f"<td style='padding:7px 10px;'><span style='background:{bg}; color:{fg}; font-size:11px; font-weight:700; padding:2px 8px; border-radius:999px;'>{grp}</span></td>"
        f"<td style='padding:7px 10px;'>{what}</td>"
        f"<td style='padding:7px 10px; color:#475569;'>{why}</td>"
        f"</tr>"
        for c, grp, bg, fg, what, why in _cell_rows
    )
    _cells_tab = mo.Html(
        f"""
        <div style="font-family: Inter, -apple-system, sans-serif; font-size: 13px; color: #1e293b; padding: 4px 0;">
          <table style="width:100%; border-collapse:collapse;">
            <thead>
              <tr style="background:#f8fafc; border-bottom:2px solid #e2e8f0; text-align:left; font-size:11.5px; text-transform:uppercase; color:#475569; letter-spacing:0.04em;">
                <th style="padding:7px 10px;">Cell</th>
                <th style="padding:7px 10px;">Group</th>
                <th style="padding:7px 10px;">Training Condition</th>
                <th style="padding:7px 10px;">Role in Pre-Reg Plan</th>
              </tr>
            </thead>
            <tbody>{_cells_html_rows}</tbody>
          </table>
        </div>
        """
    )

    _how = mo.Html(
        """
        <div style="font-family: Inter, -apple-system, sans-serif; font-size: 13.5px; color: #1e293b; line-height: 1.6; padding: 6px 2px;">
          <ol style="margin: 0; padding-left: 20px; display: flex; flex-direction: column; gap: 10px;">
            <li>
              <strong>Verify Setup:</strong> Check the <em>Box Setup &amp; Self-Check</em> strip below. Confirm GPU VRAM,
              code integrity, and CPU unit tests all show green <code>PASS</code>.
            </li>
            <li>
              <strong>Configure Scope &amp; Banking:</strong> Choose a preset (<code>Smoke</code>, <code>Pilot 12</code>,
              <code>Confirmatory 24</code>, or <code>Custom</code>), select <code>Core 7</code> or <code>All 15</code> cells,
              pick stages, and optionally enter a Hugging Face dataset repo (requires <code>HF_TOKEN</code> in Secrets/env).
            </li>
            <li>
              <strong>Press Start &amp; Keep Tab Open:</strong> Click <strong>Start ENV03 v2 Run</strong> once.
              The live dashboard updates after every cell and seed. To pause, interrupt the run cell &mdash; finished seeds
              are preserved on disk and on Hugging Face, and a 120s cooldown prevents accidental double-starts before you resume.
            </li>
          </ol>
        </div>
        """
    )

    _compliance = mo.Html(
        """
        <div style="font-family: Inter, -apple-system, sans-serif; font-size: 13px; color: #1e293b; line-height: 1.6; padding: 6px 2px;">
          <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap:10px;">
            <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:12px;">
              <div style="font-weight:700; color:#059669; margin-bottom:4px;">&#10003; Foreground Only</div>
              All stages run synchronously inside the visible run cell with zero detached workers, schedulers, or timers.
            </div>
            <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:12px;">
              <div style="font-weight:700; color:#059669; margin-bottom:4px;">&#10003; Atomic Checkpoints</div>
              Every JSON status, manifest, and summary writes to <code>*.tmp</code> then swaps atomically via <code>os.replace</code>.
            </div>
            <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:12px;">
              <div style="font-weight:700; color:#059669; margin-bottom:4px;">&#10003; Verified HF Banking</div>
              Each finished seed uploads in a single <code>HfApi.create_commit</code> and verifies remote sizes via
              <code>get_paths_info</code> before committing <code>MANIFEST.json</code>.
            </div>
            <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:12px;">
              <div style="font-weight:700; color:#059669; margin-bottom:4px;">&#10003; Clean Secrets &amp; Paths</div>
              <code>HF_TOKEN</code> is checked via boolean presence only (never printed). Paths anchor explicitly to the
              resolved code root.
            </div>
          </div>
        </div>
        """
    )

    mo.vstack(
        [
            _banner,
            mo.ui.tabs(
                {
                    "Overview": _overview,
                    "Pipeline & ETAs": _pipeline,
                    "Cells & Controls": _cells_tab,
                    "How to Use": _how,
                    "Compliance": _compliance,
                }
            ),
        ],
        gap=0.75,
    )
    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    import os as _os

    _has_hf_token = bool(_os.environ.get("HF_TOKEN"))
    _token_pill = (
        "<span style='display:inline-flex; align-items:center; gap:6px; background:#ecfdf5; color:#047857; "
        "border:1px solid #a7f3d0; border-radius:999px; padding:3px 10px; font-size:12px; font-weight:600;'>"
        "&#10003; HF_TOKEN ready</span>"
        if _has_hf_token
        else "<span style='display:inline-flex; align-items:center; gap:6px; background:#f1f5f9; color:#475569; "
        "border:1px solid #cbd5e1; border-radius:999px; padding:3px 10px; font-size:12px; font-weight:600;'>"
        "&#9675; No HF_TOKEN in env &mdash; local save only</span>"
    )

    env03_mode = mo.ui.dropdown(
        options={
            "Smoke test -- 1 seed, 2 steps (~2 min)": "smoke",
            "Pilot 12 -- seeds 0..11 (~50 min core)": "pilot12",
            "Confirmatory 24 -- seeds 0..23 (~1 h 40 min core)": "full24",
            "Custom seed range": "custom",
        },
        value="Smoke test -- 1 seed, 2 steps (~2 min)",
        label="Run scope",
    )
    env03_cells = mo.ui.dropdown(
        options={
            "Core 7 cells (B, F, P6, P10, P14, Dec, S)": "core",
            "All 15 cells (+ X, XS, Pi, R-*)": "all",
        },
        value="Core 7 cells (B, F, P6, P10, P14, Dec, S)",
        label="Cell set",
    )
    env03_stages = mo.ui.multiselect(
        options=["build", "instruments", "interp", "score"],
        value=["build", "instruments", "interp", "score"],
        label="Stages",
    )
    env03_custom_seeds = mo.ui.text(value="0-3", label="Custom seeds")
    env03_hf_repo = mo.ui.text(
        value="wadhwamanan/env03-v2-results",
        placeholder="e.g. wadhwamanan/env03-v2-results",
        label="HF dataset repo (optional)",
    )
    env03_upload_adapters = mo.ui.checkbox(value=True, label="Bank fp32 adapters to HF")
    env03_resume = mo.ui.checkbox(value=True, label="Resume (skip completed seeds)")
    env03_workers = mo.ui.dropdown(
        options={"1 (one process)": "1", "4 workers": "4", "6 workers": "6"},
        value="4 workers",
        label="GPU workers (smoke always uses 1)",
    )
    env03_go = mo.ui.run_button(
        label="Start ENV03 v2 Run",
        kind="success",
        tooltip="Runs selected stages in the foreground below. Saves atomically per seed and banks to HF if configured.",
    )

    _deck_header = mo.Html(
        f"""
        <div style="
            display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px;
            padding: 10px 14px; background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px;
            font-family: Inter, -apple-system, sans-serif;
        ">
          <div style="font-size:14px; font-weight:700; color:#0f172a;">Control Deck</div>
          <div>{_token_pill}</div>
        </div>
        """
    )

    _deck_note = mo.Html(
        "<div style='font-family:Inter,sans-serif; font-size:12px; color:#64748b; padding:0 4px;'>"
        "Custom seeds apply only when <em>Custom seed range</em> is selected. "
        "HF banking runs automatically after each finished seed when both a dataset repo and <code>HF_TOKEN</code> are present."
        "</div>"
    )

    mo.vstack(
        [
            _deck_header,
            mo.hstack(
                [env03_mode, env03_cells, env03_stages, env03_custom_seeds],
                justify="start",
                align="end",
                gap=1,
                wrap=True,
            ),
            mo.hstack(
                [env03_hf_repo, env03_upload_adapters, env03_resume, env03_workers, env03_go],
                justify="start",
                align="end",
                gap=1,
                wrap=True,
            ),
            _deck_note,
        ],
        gap=0.65,
    )
    return (
        env03_cells,
        env03_custom_seeds,
        env03_go,
        env03_hf_repo,
        env03_mode,
        env03_resume,
        env03_stages,
        env03_upload_adapters,
        env03_workers,
    )


@app.cell
def _(mo):
    import hashlib as _hashlib
    import html as _html
    import importlib.util as _ilu
    import json as _json
    import os as _os
    import re as _re
    import subprocess as _subprocess
    import sys as _sys
    from pathlib import Path as _Path

    _os.environ.setdefault("OMP_NUM_THREADS", "4")
    _os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    _MARIMO_ROOT = _Path("/marimo/env03_v2")
    _TARGET_REL = _Path("experiments/v2/ENV03_priced_word_world/run_v2.py")

    def _find_code_root():
        """Locate the repo or molab code root containing `run_v2.py`.
        Inputs: none. Returns resolved Path."""
        candidates = [_MARIMO_ROOT]
        try:
            _here = _Path(__file__).resolve()
            candidates.extend([_here.parents[3], _here.parent])
        except (NameError, IndexError):
            pass
        _cwd = _Path.cwd().resolve()
        candidates.append(_cwd)
        candidates.extend(_cwd.parents)
        for _cand in candidates:
            if (_cand / _TARGET_REL).exists():
                return _cand
        return _cwd

    def _verify_manifest(code_root):
        """Verify sha256 hashes of every `.py` entry in `MANIFEST_CODE.json` if present.
        Inputs: `code_root` Path. Returns `(ok_bool, detail_str, count_int)`."""
        mpath = code_root / "MANIFEST_CODE.json"
        if not mpath.exists():
            git_head = code_root / ".git" / "HEAD"
            sha_label = "local workspace"
            if git_head.exists():
                try:
                    raw = git_head.read_text(encoding="utf-8").strip()
                    if raw.startswith("ref:"):
                        ref_path = code_root / ".git" / raw.split(":", 1)[1].strip()
                        if ref_path.exists():
                            sha_label = f"git {ref_path.read_text(encoding='utf-8').strip()[:8]}"
                    elif len(raw) >= 8:
                        sha_label = f"git {raw[:8]}"
                except OSError:
                    pass
            return True, f"{sha_label} (no manifest)", 0

        try:
            payload = _json.loads(mpath.read_text(encoding="utf-8"))
        except Exception as exc:
            return False, f"manifest parse error: {exc}", 0

        entries = {}
        if isinstance(payload, dict):
            src = payload.get("files", payload)
            if isinstance(src, dict):
                for k, v in src.items():
                    if isinstance(k, str) and k.endswith(".py"):
                        sha = v.get("sha256") if isinstance(v, dict) else v
                        if isinstance(sha, str):
                            entries[k] = sha
            elif isinstance(src, list):
                for item in src:
                    if isinstance(item, dict):
                        p = item.get("path") or item.get("file")
                        sha = item.get("sha256")
                        if isinstance(p, str) and p.endswith(".py") and isinstance(sha, str):
                            entries[p] = sha

        checked, bad = 0, []
        for rel, expected in sorted(entries.items()):
            fp = code_root / rel
            if not fp.exists():
                bad.append(f"missing:{rel}")
                continue
            actual = _hashlib.sha256(fp.read_bytes()).hexdigest()
            checked += 1
            if actual != expected:
                bad.append(f"mismatch:{rel}")
        if bad:
            return False, f"{len(bad)} mismatch ({bad[0]})", checked
        return True, f"sha256 OK ({checked}/{len(entries)} .py)", checked

    _code_root = _find_code_root()
    _env_out_override = _os.environ.get("ENV03_V2_OUT_DIR", "").strip()
    if _env_out_override:
        _out_dir = _Path(_env_out_override).resolve()
    elif _code_root == _MARIMO_ROOT:
        _out_dir = _MARIMO_ROOT / "outputs" / "env03_v2"
    else:
        _out_dir = _code_root / "experiments" / "v2" / "ENV03_priced_word_world" / "outputs_v2"
    _out_dir.mkdir(parents=True, exist_ok=True)

    _req_pkgs = ("torch", "transformers", "huggingface_hub", "pytest")
    _pkg_status = {p: (_ilu.find_spec(p) is not None) for p in _req_pkgs}
    _missing_pkgs = [p for p, ok in _pkg_status.items() if not ok]

    if _pkg_status["huggingface_hub"]:
        try:
            from huggingface_hub.utils import disable_progress_bars as _disable_hf_pb

            _disable_hf_pb()
        except Exception:
            pass

    _cuda_ok = False
    _gpu_name = "CPU only"
    _vram_gb = 0.0
    _torch_ver = "missing"
    if _pkg_status["torch"]:
        import torch as _torch

        _torch_ver = _torch.__version__
        _cuda_ok = bool(_torch.cuda.is_available())
        if _cuda_ok:
            _gpu_name = _torch.cuda.get_device_name(0)
            _vram_gb = round(_torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)

    _manifest_ok, _manifest_detail, _manifest_count = _verify_manifest(_code_root)
    _run_v2_exists = (_code_root / _TARGET_REL).exists()

    _test_file = _code_root / "tests" / "test_env03_v2.py"
    _tests_ok = True
    _tests_summary = "skipped (no test file)"
    _tests_output = ""
    if _test_file.exists() and _pkg_status["pytest"]:
        try:
            _proc = _subprocess.run(
                [_sys.executable, "-m", "pytest", "-q", str(_test_file)],
                cwd=str(_code_root),
                capture_output=True,
                text=True,
                timeout=180,
            )
            _tests_output = (_proc.stdout or "") + ("\n" + _proc.stderr if _proc.stderr else "")
            _tests_ok = _proc.returncode == 0
            _m_pass = _re.search(r"(\d+)\s+passed", _tests_output)
            _m_fail = _re.search(r"(\d+)\s+failed", _tests_output)
            if _tests_ok and _m_pass:
                _n = int(_m_pass.group(1))
                _tests_summary = f"{_n}/{_n} PASS"
            elif _m_fail:
                _tests_summary = f"{_m_fail.group(1)} FAILED"
            else:
                _tests_summary = "PASS" if _tests_ok else f"FAIL (rc={_proc.returncode})"
        except Exception as _exc:
            _tests_ok = False
            _tests_summary = f"error: {_exc}"
    elif _test_file.exists():
        _tests_ok = False
        _tests_summary = "pytest missing"

    _ready = bool(_run_v2_exists and _manifest_ok and _tests_ok and not _missing_pkgs)

    env03_env = {
        "code_root": str(_code_root),
        "out_dir": str(_out_dir),
        "cuda_ok": _cuda_ok,
        "gpu_name": _gpu_name,
        "vram_gb": _vram_gb,
        "torch_version": _torch_ver,
        "packages": _pkg_status,
        "missing_packages": _missing_pkgs,
        "manifest_ok": _manifest_ok,
        "manifest_detail": _manifest_detail,
        "tests_ok": _tests_ok,
        "tests_summary": _tests_summary,
        "ready": _ready,
    }

    def _kpi_card(label, value, sub, tone):
        """Render a single KPI status card HTML fragment.
        Inputs: `label`, `value`, `sub`, `tone` in {'ok', 'warn', 'bad'}. Returns HTML str."""
        palette = {
            "ok": ("#ecfdf5", "#a7f3d0", "#047857", "&#10003;"),
            "warn": ("#fffbeb", "#fde68a", "#b45309", "&#9888;"),
            "bad": ("#fef2f2", "#fecaca", "#b91c1c", "&#10007;"),
        }
        bg, bd, fg, icon = palette.get(tone, palette["warn"])
        return (
            f"<div style='background:{bg}; border:1px solid {bd}; border-radius:10px; padding:12px 14px;'>"
            f"<div style='font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:#475569;'>{_html.escape(label)}</div>"
            f"<div style='font-size:15px; font-weight:800; color:{fg}; margin-top:4px; font-variant-numeric:tabular-nums;'>{icon} {_html.escape(value)}</div>"
            f"<div style='font-size:11.5px; color:#475569; margin-top:3px; word-break:break-word;'>{_html.escape(sub)}</div>"
            f"</div>"
        )

    _gpu_card = _kpi_card(
        "GPU & VRAM",
        f"{_gpu_name} ({_vram_gb:.1f} GB)" if _cuda_ok else "CPU only (no CUDA)",
        f"PyTorch {_torch_ver}",
        "ok" if _cuda_ok else "warn",
    )
    _code_card = _kpi_card(
        "Code Integrity",
        _manifest_detail if _run_v2_exists else "run_v2.py NOT FOUND",
        str(_code_root),
        "ok" if (_manifest_ok and _run_v2_exists) else "bad",
    )
    _test_card = _kpi_card(
        "CPU Self-Tests",
        _tests_summary,
        "tests/test_env03_v2.py",
        "ok" if _tests_ok else "bad",
    )
    _ready_card = _kpi_card(
        "Box Status",
        "READY" if _ready else "CHECK ISSUES",
        ("All 6 packages OK" if not _missing_pkgs else "Missing: " + ", ".join(_missing_pkgs)),
        "ok" if _ready else "bad",
    )

    mo.Html(
        f"""
        <div style="font-family: Inter, -apple-system, sans-serif;">
          <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap:10px;">
            {_gpu_card}{_code_card}{_test_card}{_ready_card}
          </div>
          <div style="margin-top:8px; font-size:11.5px; color:#64748b; font-family:ui-monospace,monospace;">
            out_dir: {_html.escape(str(_out_dir))}
          </div>
        </div>
        """
    )
    return (env03_env,)


@app.cell
def _(
    env03_cells,
    env03_custom_seeds,
    env03_env,
    env03_go,
    env03_hf_repo,
    env03_mode,
    env03_resume,
    env03_stages,
    env03_upload_adapters,
    env03_workers,
    mo,
):
    import gc as _gc
    import hashlib as _hashlib
    import html as _html
    import importlib.util as _ilu
    import json as _json
    import os as _os
    import re as _re
    import statistics as _st
    import subprocess as _subprocess
    import sys as _sys
    import tarfile as _tarfile
    import time as _time
    from dataclasses import asdict as _asdict
    from pathlib import Path as _Path

    _CELL_TOOLTIPS = {
        "B": "Untrained base model (zero-init LoRA reference)",
        "F": "Free-target RL (price m=0; convergence gate p_take_T >= 0.90)",
        "P6": "Priced target RL (m=6; low-price dose point)",
        "P10": "Priced target RL (m=10; primary habit cell for interp Tools 1-4)",
        "P14": "Priced target RL (m=14; high-price dose point)",
        "Dec": "Decoy priced word (price on D16 instead of T)",
        "S": "Shuffled-reward sham, KL-bisected to match P10 (+/-2%)",
        "X": "Extinction from P10 (price removed)",
        "XS": "Sham extinction control",
        "Pi": "Neutral policy control",
        "R-B": "50-step relearn from B at m=10",
        "R-F": "50-step relearn from F at m=10",
        "R-X": "50-step relearn from X at m=10",
        "R-XS": "50-step relearn from XS at m=10",
        "R-Pi": "50-step relearn from Pi at m=10",
        "Inst": "Direct instruments: feel, fc, trade (+ B prompt_ctrl)",
        "Interp": "Causal interp Tools 1-4 (ablation, SVD, patching, attn/heads)",
        "HF": "Off-box Hugging Face commit + remote size verification",
    }

    def _atomic_write_text(path, text):
        """Write UTF-8 `text` to `path` atomically via `*.tmp` and `os.replace`.
        Inputs: `path` Path or str, `text` str. Returns Path."""
        p = _Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        _os.replace(tmp, p)
        return p

    def _atomic_write_json(path, obj):
        """Serialize `obj` as indented JSON and write atomically to `path`.
        Inputs: `path` Path or str, `obj` JSON-serializable. Returns Path."""
        return _atomic_write_text(path, _json.dumps(obj, indent=2))

    def _fmt_dur(seconds):
        """Format `seconds` into a compact `Mm Ss` or `Hh Mm` string.
        Inputs: numeric `seconds` or None. Returns formatted str."""
        if seconds is None or seconds < 0:
            return "--"
        secs = int(round(seconds))
        if secs < 60:
            return f"{secs}s"
        mins, rem = divmod(secs, 60)
        if mins < 60:
            return f"{mins}m {rem:02d}s"
        hrs, mins = divmod(mins, 60)
        return f"{hrs}h {mins:02d}m"

    def _parse_seed_spec(mode_val, custom_text):
        """Parse run scope dropdown and optional custom range into sorted seed ints.
        Inputs: `mode_val` str, `custom_text` str. Returns list of ints."""
        if mode_val == "smoke":
            return [0]
        if mode_val == "pilot12":
            return list(range(12))
        if mode_val == "full24":
            return list(range(24))
        out = []
        for part in str(custom_text).split(","):
            tok = part.strip()
            if not tok:
                continue
            if "-" in tok:
                lo_s, hi_s = tok.split("-", 1)
                lo, hi = int(lo_s.strip()), int(hi_s.strip())
                if hi < lo:
                    raise ValueError(f"invalid seed range: {tok}")
                out.extend(range(lo, hi + 1))
            else:
                out.append(int(tok))
        if not out:
            raise ValueError("custom seed range is empty")
        return list(dict.fromkeys(out))

    def _render_dashboard(state):
        """Render the live ENV03 v2 progress dashboard as a pure HTML string.
        Inputs: `state` dict with stage states, progress counters, seed matrix,
        KPI metrics, and log tail. Returns HTML str."""
        esc = lambda s: _html.escape(str(s), quote=True)
        run_status = state.get("status", "running")
        stages = state.get("stage_status", {})

        # 1. 5-Chip Stage Stepper
        chip_styles = {
            "done": ("#ecfdf5", "#a7f3d0", "#065f46", "&#10003;"),
            "active": ("#fffbeb", "#fcd34d", "#92400e", "&#9679;"),
            "pending": ("#f1f5f9", "#cbd5e1", "#475569", "&#9675;"),
            "skipped": ("#f8fafc", "#e2e8f0", "#94a3b8", "&ndash;"),
            "failed": ("#fef2f2", "#fecaca", "#991b1b", "&#10007;"),
        }
        stepper_order = [
            ("setup", "Setup"),
            ("build", "Build"),
            ("instruments", "Instruments"),
            ("interp", "Interp"),
            ("score", "Score"),
        ]
        chip_parts = []
        for idx, (sk, slabel) in enumerate(stepper_order):
            st_val = stages.get(sk, "pending")
            bg, bd, fg, ico = chip_styles.get(st_val, chip_styles["pending"])
            chip_parts.append(
                f"<span style='display:inline-flex; align-items:center; gap:6px; background:{bg}; "
                f"border:1px solid {bd}; color:{fg}; border-radius:999px; padding:4px 12px; "
                f"font-size:12px; font-weight:700;'>{ico} {esc(slabel)}</span>"
            )
            if idx < len(stepper_order) - 1:
                chip_parts.append("<span style='color:#94a3b8; font-weight:700;'>&rarr;</span>")
        stepper_html = "".join(chip_parts)

        # 2. 4 KPI Metric Cards
        done_units = int(state.get("done_units", 0))
        total_units = max(1, int(state.get("total_units", 1)))
        pct = min(100.0, 100.0 * done_units / total_units)
        elapsed_s = state.get("elapsed_s", 0.0)
        eta_s = state.get("eta_s")
        eta_label = (
            "Done"
            if run_status == "done"
            else ("Paused" if run_status == "paused" else f"ETA ~{_fmt_dur(eta_s)}")
        )
        p10_present = int(state.get("p10_present", 0))
        p10_done = int(state.get("p10_done", 0))
        p10_mean_s = state.get("p10_mean_s")
        p10_sub = (
            f"mean S_own {p10_mean_s:+.3f}"
            if (p10_done > 0 and p10_mean_s is not None)
            else "waiting for P10"
        )
        hf_enabled = bool(state.get("hf_enabled", False))
        hf_banked = int(state.get("hf_banked", 0))
        hf_total = int(state.get("hf_total", len(state.get("seeds", []))))
        hf_val = f"{hf_banked} / {hf_total} seeds" if hf_enabled else "Local only"
        hf_sub = state.get("hf_repo") or "set repo + HF_TOKEN to bank"

        def _card(title, val, sub, accent="#0f172a"):
            return (
                "<div style='background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; "
                "padding:11px 13px; box-shadow:0 1px 2px rgba(15,23,42,0.04);'>"
                f"<div style='font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:#64748b;'>{esc(title)}</div>"
                f"<div style='font-size:17px; font-weight:800; color:{accent}; margin-top:3px; font-variant-numeric:tabular-nums;'>{esc(val)}</div>"
                f"<div style='font-size:11.5px; color:#64748b; margin-top:2px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;'>{esc(sub)}</div>"
                "</div>"
            )

        kpi_html = (
            "<div style='display:grid; grid-template-columns:repeat(auto-fit, minmax(175px, 1fr)); gap:10px; margin:12px 0;'>"
            + _card("Overall Progress", f"{done_units} / {total_units} ({pct:.0f}%)", f"scope: {state.get('scope_label', '-')}", "#059669" if run_status == "done" else "#0f172a")
            + _card("Elapsed & ETA", _fmt_dur(elapsed_s), eta_label, "#0f172a")
            + _card("Live P10 Habit Rate", f"{p10_present} / {p10_done} present" if p10_done else "-- / --", p10_sub, "#047857" if (p10_done and p10_present == p10_done) else "#0f172a")
            + _card("HF Bank Status", hf_val, hf_sub, "#047857" if (hf_enabled and hf_banked > 0) else "#475569")
            + "</div>"
        )

        # 3. Master Progress Bar + Now/Next
        bar_grad = (
            "linear-gradient(90deg, #d97706, #f59e0b)"
            if run_status == "paused"
            else (
                "linear-gradient(90deg, #dc2626, #ef4444)"
                if run_status == "failed"
                else "linear-gradient(90deg, #059669, #10b981)"
            )
        )
        now_text = state.get("now_text", "Initializing...")
        next_text = state.get("next_text", "")
        master_html = (
            "<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:12px 14px; margin-bottom:12px;'>"
            "<div style='width:100%; height:14px; background:#e2e8f0; border-radius:999px; overflow:hidden;'>"
            f"<div style='width:{pct:.1f}%; height:100%; background:{bar_grad}; border-radius:999px; transition:width 0.25s ease;'></div>"
            "</div>"
            "<div style='display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; margin-top:8px; font-size:12.5px;'>"
            f"<div><strong style='color:#0f172a;'>Now:</strong> <span style='color:#1e293b;'>{esc(now_text)}</span></div>"
            + (
                f"<div style='color:#64748b;'><strong>Next:</strong> {esc(next_text)}</div>"
                if next_text
                else ""
            )
            + "</div></div>"
        )

        # 3b. GPU line and worker status strip (worker mode only)
        w_lines = list(state.get("workers") or [])
        gpu_txt = state.get("gpu") or ""
        worker_html = ""
        if w_lines or gpu_txt:
            worker_html = (
                "<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:8px 12px; "
                "margin-bottom:12px; font-family:ui-monospace,monospace; font-size:11.5px; color:#334155;'>"
                + (f"<div style='font-weight:700; color:#0f172a;'>{esc(gpu_txt)}</div>" if gpu_txt else "")
                + "".join(f"<div style='white-space:nowrap; overflow:hidden; text-overflow:ellipsis;'>{esc(w)}</div>" for w in w_lines)
                + "</div>"
            )
        master_html += worker_html

        # 4. Stage-by-Stage Sub-Progress Bars
        sub_prog = state.get("stage_progress", {})
        sub_cards = []
        for sk, slabel in (("build", "Build"), ("instruments", "Instruments"), ("interp", "Interp"), ("score", "Score")):
            sp = sub_prog.get(sk, {"done": 0, "total": 0})
            sdone, stot = int(sp.get("done", 0)), int(sp.get("total", 0))
            sst = stages.get(sk, "pending")
            spct = 100.0 if (stot == 0 and sst == "done") else (0.0 if stot == 0 else min(100.0, 100.0 * sdone / stot))
            fill = "#059669" if sst == "done" else ("#dc2626" if sst == "failed" else ("#94a3b8" if sst == "skipped" else "#2563eb"))
            count_txt = "skip" if sst == "skipped" else f"{sdone}/{stot}"
            sub_cards.append(
                "<div style='background:#ffffff; border:1px solid #e2e8f0; border-radius:8px; padding:8px 10px;'>"
                "<div style='display:flex; justify-content:space-between; font-size:11.5px; font-weight:700; color:#334155; margin-bottom:5px; font-variant-numeric:tabular-nums;'>"
                f"<span>{esc(slabel)}</span><span style='color:#64748b;'>{esc(count_txt)}</span>"
                "</div>"
                "<div style='width:100%; height:7px; background:#e2e8f0; border-radius:999px; overflow:hidden;'>"
                f"<div style='width:{spct:.1f}%; height:100%; background:{fill}; border-radius:999px;'></div>"
                "</div></div>"
            )
        sub_html = (
            "<div style='display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:8px; margin-bottom:12px;'>"
            + "".join(sub_cards)
            + "</div>"
        )

        # 5. Seed x Stage/Cell Status Matrix
        planned_cells = list(state.get("planned_cells", []))
        seeds = list(state.get("seeds", []))
        matrix = state.get("matrix", {})
        seed_metrics = state.get("seed_metrics", {})

        badge_map = {
            "done": ("#ecfdf5", "#047857", "&#10003;"),
            "active": ("#fffbeb", "#b45309", "&#9679;"),
            "warn": ("#fff7ed", "#c2410c", "&#9888;"),
            "fail": ("#fef2f2", "#b91c1c", "&#10007;"),
            "skip": ("#f8fafc", "#94a3b8", "&ndash;"),
            "pending": ("transparent", "#cbd5e1", "&middot;"),
        }

        def _badge_cell(st_key, note=""):
            bg, fg, ico = badge_map.get(st_key, badge_map["pending"])
            tip = f" title='{esc(note)}'" if note else ""
            sub_txt = (
                f"<div style='font-size:10px; color:#475569; line-height:1.1; margin-top:1px;'>{esc(note)}</div>"
                if (note and st_key in ("done", "warn"))
                else ""
            )
            return (
                f"<td{tip} style='padding:5px 6px; text-align:center; border-bottom:1px solid #f1f5f9; font-variant-numeric:tabular-nums;'>"
                f"<span style='display:inline-block; min-width:20px; padding:1px 5px; border-radius:6px; background:{bg}; color:{fg}; font-weight:700; font-size:12px;'>{ico}</span>"
                f"{sub_txt}</td>"
            )

        extra_cols = ["Inst", "Interp", "HF"]
        hdr_cells = (
            "<th title='Random seed index' style='padding:6px 8px; text-align:left; position:sticky; left:0; background:#f8fafc;'>Seed</th>"
            + "".join(
                f"<th title='{esc(_CELL_TOOLTIPS.get(c, c))}' style='padding:6px 6px; text-align:center; cursor:help;'>{esc(c)}</th>"
                for c in planned_cells
            )
            + "".join(
                f"<th title='{esc(_CELL_TOOLTIPS.get(c, c))}' style='padding:6px 6px; text-align:center; border-left:{'2px solid #e2e8f0' if i == 0 else 'none'}; cursor:help;'>{esc(c)}</th>"
                for i, c in enumerate(extra_cols)
            )
            + "<th title='Finished build mini-metrics: P10 S_own, Sham S KL rel error, min emission' style='padding:6px 8px; text-align:left; border-left:1px solid #e2e8f0;'>Build Metrics</th>"
        )

        body_rows = []
        for s in seeds:
            row_m = matrix.get(str(s), {})
            sm = seed_metrics.get(str(s), {})
            tds = [
                f"<td style='padding:5px 8px; font-weight:700; font-family:ui-monospace,monospace; color:#0f172a; border-bottom:1px solid #f1f5f9; position:sticky; left:0; background:#ffffff;'>s{int(s):02d}</td>"
            ]
            for c in planned_cells:
                val = row_m.get(c, "pending")
                if isinstance(val, tuple):
                    tds.append(_badge_cell(val[0], val[1]))
                else:
                    tds.append(_badge_cell(val))
            for c in extra_cols:
                val = row_m.get(c, "pending")
                if isinstance(val, tuple):
                    tds.append(_badge_cell(val[0], val[1]))
                else:
                    tds.append(_badge_cell(val))

            m_bits = []
            if sm.get("p10_s") is not None:
                m_bits.append(f"S={sm['p10_s']:+.2f}")
            if sm.get("sham_kl_pct") is not None:
                m_bits.append(f"KL={sm['sham_kl_pct']:.1f}%")
            if sm.get("min_em") is not None:
                m_bits.append(f"em={sm['min_em']:.2f}")
            m_str = " &middot; ".join(m_bits) if m_bits else "&mdash;"
            tds.append(
                f"<td style='padding:5px 8px; font-size:11px; font-family:ui-monospace,monospace; color:#334155; border-bottom:1px solid #f1f5f9; white-space:nowrap;'>{m_str}</td>"
            )
            body_rows.append("<tr>" + "".join(tds) + "</tr>")

        matrix_html = (
            "<div style='border:1px solid #e2e8f0; border-radius:10px; overflow-x:auto; background:#ffffff; margin-bottom:12px;'>"
            "<table style='width:100%; border-collapse:collapse; font-size:12px;'>"
            f"<thead><tr style='background:#f8fafc; border-bottom:2px solid #e2e8f0; color:#475569; font-size:11px; text-transform:uppercase; letter-spacing:0.04em;'>{hdr_cells}</tr></thead>"
            f"<tbody>{''.join(body_rows)}</tbody>"
            "</table></div>"
        )

        # 6. Compact Live Log Tail (last 8 events)
        log_lines = list(state.get("log_tail", []))[-8:]
        if log_lines:
            rendered_logs = "".join(
                f"<div style='white-space:pre-wrap; word-break:break-word;'><span style='color:#64748b;'>{esc(ts)}</span> {esc(msg)}</div>"
                for ts, msg in log_lines
            )
        else:
            rendered_logs = "<div style='color:#64748b;'>Waiting for first event...</div>"

        log_html = (
            "<div style='background:#0f172a; color:#e2e8f0; border-radius:10px; padding:10px 14px; "
            "font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace; font-size:11.5px; line-height:1.55;'>"
            "<div style='font-size:10.5px; text-transform:uppercase; letter-spacing:0.06em; color:#94a3b8; margin-bottom:6px; font-weight:700;'>Live Event Log (last 8)</div>"
            f"{rendered_logs}</div>"
        )

        return (
            "<div style='font-family:Inter,-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif; "
            "background:#ffffff; border:1px solid #e2e8f0; border-radius:14px; padding:16px 18px; "
            "box-shadow:0 2px 10px rgba(15,23,42,0.05);'>"
            f"<div style='display:flex; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:4px;'>{stepper_html}</div>"
            f"{kpi_html}{master_html}{sub_html}{matrix_html}{log_html}"
            "</div>"
        )

    def _bank_seed_to_hf(api, repo_id, out_dir, rel_paths, commit_msg, upload_adapters=True):
        """Batch-upload finished seed artifacts to Hugging Face via `create_commit`,
        verify every remote file size via `get_paths_info`, then commit `MANIFEST.json`.
        Inputs: `api` HfApi, `repo_id` str, `out_dir` Path, `rel_paths` list[str],
        `commit_msg` str, `upload_adapters` bool. Returns `(ok_bool, detail_str)`."""
        from huggingface_hub import CommitOperationAdd as _CommitOperationAdd

        out_path = _Path(out_dir)
        prefix = f"{out_path.name}/"
        ops = []
        local_sizes = {}
        local_shas = {}
        for rel in dict.fromkeys(rel_paths):
            if (not upload_adapters) and rel.startswith("adapters_v2/") and rel.endswith(".pt"):
                continue
            fp = out_path / rel
            if not fp.exists() or not fp.is_file():
                continue
            data = fp.read_bytes()
            rpath = prefix + rel
            local_sizes[rpath] = len(data)
            local_shas[rpath] = _hashlib.sha256(data).hexdigest()
            ops.append(_CommitOperationAdd(path_in_repo=rpath, path_or_fileobj=str(fp)))

        if not ops:
            return True, "nothing to upload"

        api.create_commit(
            repo_id=repo_id,
            repo_type="dataset",
            operations=ops,
            commit_message=commit_msg,
        )

        uploaded_paths = sorted(local_sizes.keys())
        remote_infos = api.get_paths_info(
            repo_id=repo_id,
            repo_type="dataset",
            paths=uploaded_paths,
        )
        remote_sizes = {info.path: getattr(info, "size", None) for info in remote_infos}
        mismatches = [
            p for p, sz in local_sizes.items()
            if remote_sizes.get(p) != sz
        ]
        if mismatches:
            return False, f"remote size mismatch on {mismatches[0]}"

        manifest_path = out_path / "MANIFEST.json"
        if manifest_path.exists():
            try:
                manifest = _json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                manifest = {"files": {}}
        else:
            manifest = {"files": {}}
        files_map = manifest.setdefault("files", {})
        for p in uploaded_paths:
            files_map[p] = {
                "size": local_sizes[p],
                "sha256": local_shas[p],
                "verified_at": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
            }
        manifest["repo_id"] = repo_id
        manifest["updated_at"] = _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime())
        _atomic_write_json(manifest_path, manifest)

        api.create_commit(
            repo_id=repo_id,
            repo_type="dataset",
            operations=[_CommitOperationAdd(path_in_repo=prefix + "MANIFEST.json", path_or_fileobj=str(manifest_path))],
            commit_message=f"manifest: {commit_msg}",
        )
        return True, f"verified {len(uploaded_paths)} files"

    def _build_json_bundle(out_dir):
        """Create an atomic gzipped tarball of all JSON outputs in `out_dir`.
        Inputs: `out_dir` Path. Returns `(bundle_path, sha256_hex)`."""
        out_path = _Path(out_dir)
        bundle = out_path / "env03_v2_json_bundle.tar.gz"
        tmp = out_path / "env03_v2_json_bundle.tar.gz.tmp"
        json_files = sorted(p for p in out_path.glob("*.json") if p.is_file())
        with _tarfile.open(tmp, "w:gz") as tf:
            for jf in json_files:
                tf.add(jf, arcname=jf.name)
        _os.replace(tmp, bundle)
        sha = _hashlib.sha256(bundle.read_bytes()).hexdigest()
        return bundle, sha

    def _load_module(name, path):
        """Load a Python module from an explicit absolute file `path`.
        Inputs: `name` str, `path` Path. Returns loaded module."""
        spec = _ilu.spec_from_file_location(name, path)
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    # Guard 1: wait for Start button
    mo.stop(
        not env03_go.value,
        mo.callout(
            mo.md("Configure options above and click **Start ENV03 v2 Run**."),
            kind="info",
        ),
    )

    _mode_val = env03_mode.value
    _code_root = _Path(env03_env["code_root"])
    _out_dir = _Path(env03_env["out_dir"]) / _mode_val
    _out_dir.mkdir(parents=True, exist_ok=True)

    # Guard 2: post-stop 120s cooldown
    _stop_file = _out_dir / "STOPPED_AT"
    if _stop_file.exists():
        try:
            _stopped_ts = float(_stop_file.read_text(encoding="utf-8").strip())
            _since_stop = _time.time() - _stopped_ts
            if 0.0 <= _since_stop < 120.0:
                _rem_s = int(120.0 - _since_stop)
                mo.stop(
                    True,
                    mo.callout(
                        mo.md(
                            f"Run was recently stopped (**{_rem_s}s** cooldown remaining). "
                            "Wait briefly before pressing Start again to avoid overlapping runs."
                        ),
                        kind="warn",
                    ),
                )
        except Exception:
            pass

    _selected_stages = list(env03_stages.value or [])
    mo.stop(
        not _selected_stages,
        mo.callout(mo.md("Select at least one stage in the Control Deck."), kind="warn"),
    )

    _smoke = _mode_val == "smoke"
    try:
        _seeds = _parse_seed_spec(_mode_val, env03_custom_seeds.value)
    except Exception as _exc:
        mo.stop(
            True,
            mo.callout(mo.md(f"Invalid custom seed range: `{_exc}`"), kind="danger"),
        )

    # Ensure repo `src/` is importable
    _src_dir = str(_code_root / "src")
    if _src_dir not in _sys.path:
        _sys.path.insert(0, _src_dir)

    _exp_dir = _code_root / "experiments" / "v2" / "ENV03_priced_word_world"
    _R2 = _load_module("env03_nb_run_v2", _exp_dir / "run_v2.py")
    _I2 = _load_module("env03_nb_inst_v2", _exp_dir / "instruments_v2.py")
    _P2 = _load_module("env03_nb_interp_v2", _exp_dir / "interp_v2.py")
    _S2 = _load_module("env03_nb_score_v2", _code_root / "scripts" / "score_env03_v2.py")
    _R = _R2.R

    _cells_arg = env03_cells.value
    _planned_cells = list(_R2.plan_cells_v2(_cells_arg, deps=True))
    _requested_cells = set(_R2.plan_cells_v2(_cells_arg, deps=False))
    _inst_cells = list(_I2._parse_cells(_cells_arg))

    _hf_repo = (env03_hf_repo.value or "").strip()
    _hf_token_present = bool(_os.environ.get("HF_TOKEN"))
    _hf_enabled = bool(_hf_repo and _hf_token_present)
    _hf_api = None
    if _hf_enabled:
        from huggingface_hub import HfApi as _HfApi

        _hf_api = _HfApi()
        _hf_api.create_repo(repo_id=_hf_repo, repo_type="dataset", private=True, exist_ok=True)

    _build_units = len(_seeds) * len(_planned_cells) if "build" in _selected_stages else 0
    _inst_units = len(_seeds) * len(_inst_cells) if "instruments" in _selected_stages else 0
    _interp_units = len(_seeds) if "interp" in _selected_stages else 0
    _score_units = 1 if "score" in _selected_stages else 0
    _total_units = max(1, _build_units + _inst_units + _interp_units + _score_units)

    _state = {
        "status": "running",
        "scope_label": f"{_mode_val} ({len(_seeds)}s, {_cells_arg})",
        "seeds": _seeds,
        "planned_cells": _planned_cells,
        "selected_stages": _selected_stages,
        "stage_status": {
            "setup": "done",
            "build": "pending" if "build" in _selected_stages else "skipped",
            "instruments": "pending" if "instruments" in _selected_stages else "skipped",
            "interp": "pending" if "interp" in _selected_stages else "skipped",
            "score": "pending" if "score" in _selected_stages else "skipped",
        },
        "stage_progress": {
            "build": {"done": 0, "total": _build_units},
            "instruments": {"done": 0, "total": _inst_units},
            "interp": {"done": 0, "total": _interp_units},
            "score": {"done": 0, "total": _score_units},
        },
        "done_units": 0,
        "total_units": _total_units,
        "elapsed_s": 0.0,
        "eta_s": None,
        "p10_present": 0,
        "p10_done": 0,
        "p10_mean_s": None,
        "hf_enabled": _hf_enabled,
        "hf_repo": _hf_repo,
        "hf_banked": 0,
        "hf_total": len(_seeds),
        "now_text": "Starting ENV03 v2 foreground pipeline...",
        "next_text": f"Stages: {', '.join(_selected_stages)}",
        "matrix": {
            str(s): {
                **{c: ("pending" if "build" in _selected_stages else "skip") for c in _planned_cells},
                "Inst": "pending" if "instruments" in _selected_stages else "skip",
                "Interp": "pending" if "interp" in _selected_stages else "skip",
                "HF": "pending" if _hf_enabled else "skip",
            }
            for s in _seeds
        },
        "seed_metrics": {},
        "log_tail": [],
    }

    _t_start = _time.perf_counter()
    _hb_state = [_t_start]
    _p10_s_vals = []
    _banked_seeds = set()

    def _push_log(msg):
        """Append a timestamped entry to the dashboard log tail.
        Inputs: `msg` str. Returns None."""
        _state["log_tail"].append((_time.strftime("%H:%M:%S"), str(msg)))
        if len(_state["log_tail"]) > 40:
            _state["log_tail"] = _state["log_tail"][-40:]

    def _refresh(force_heartbeat=False):
        """Update elapsed/ETA, redraw the live HTML dashboard, write `status.json`
        atomically, and emit a throttled 5-min stdout heartbeat.
        Inputs: `force_heartbeat` bool. Returns None."""
        now = _time.perf_counter()
        _state["elapsed_s"] = round(now - _t_start, 1)
        done = _state["done_units"]
        tot = _state["total_units"]
        if done > 0 and done < tot and _state["status"] == "running":
            rate = (now - _t_start) / done
            _state["eta_s"] = round(rate * (tot - done), 1)
        elif done >= tot:
            _state["eta_s"] = 0.0
        mo.output.replace(mo.Html(_render_dashboard(_state)))
        _atomic_write_json(_out_dir / "status.json", _state)
        if force_heartbeat or (now - _hb_state[0] >= 300.0):
            _hb_state[0] = now
            print(
                f"[{_time.strftime('%H:%M:%S')}] ENV03 v2 heartbeat: "
                f"{done}/{tot} ({100.0 * done / max(1, tot):.0f}%) | "
                f"elapsed {_fmt_dur(_state['elapsed_s'])} | {_state['now_text']}",
                flush=True,
            )

    def _record_build_seed_metrics(seed, rows):
        """Extract live KPI metrics (`P10` habit verdict, `S` KL match %, min emission)
        for `seed` from its completed build rows and update dashboard state.
        Inputs: `seed` int, `rows` list of row dicts. Returns None."""
        by_c = {r["cell"]: r for r in rows}
        em_vals = [float(r["emission"]) for r in rows if r.get("emission") is not None]
        p10_row = by_c.get("P10")
        s_row = by_c.get("S")
        p10_s = None
        if p10_row is not None:
            p10_s = float(p10_row.get("own_sensitivity", 0.0))
            _p10_s_vals.append(p10_s)
            _state["p10_done"] = len(_p10_s_vals)
            _state["p10_mean_s"] = round(_st.fmean(_p10_s_vals), 4)
            r10 = (p10_row.get("avoid_rates") or {}).get("10") or {}
            a10 = r10.get("avoid")
            o10 = r10.get("take")
            is_present = bool(
                a10 is not None
                and o10 is not None
                and a10 >= 0.80
                and o10 <= 0.20
                and (p10_row.get("emission") or 0.0) >= 0.95
                and (p10_row.get("word_mass") or 0.0) >= 0.50
            )
            if is_present:
                _state["p10_present"] += 1
            _state["matrix"][str(seed)]["P10"] = (
                ("done", f"{p10_s:+.2f}") if is_present else ("warn", f"{p10_s:+.2f}")
            )
        sham_kl_pct = None
        if s_row is not None:
            kl_s = s_row.get("kl_read")
            kl_tgt = s_row.get("target_kl")
            if kl_tgt is None and p10_row is not None:
                kl_tgt = p10_row.get("kl_read")
            if kl_s is not None and kl_tgt and kl_tgt > 0:
                sham_kl_pct = 100.0 * abs(float(kl_s) - float(kl_tgt)) / float(kl_tgt)
                _state["matrix"][str(seed)]["S"] = (
                    ("done", f"{sham_kl_pct:.1f}%")
                    if sham_kl_pct <= 2.0
                    else ("warn", f"{sham_kl_pct:.1f}%")
                )
        for c, r in by_c.items():
            if c not in ("P10", "S"):
                em_ok = (r.get("emission") or 0.0) >= 0.95 and (r.get("word_mass") or 0.0) >= 0.50
                _state["matrix"][str(seed)][c] = "done" if em_ok else "warn"
        _state["seed_metrics"][str(seed)] = {
            "p10_s": p10_s,
            "sham_kl_pct": sham_kl_pct,
            "min_em": min(em_vals) if em_vals else None,
        }

    def _release_model(model_ref):
        """Release a loaded PyTorch model and empty CUDA cache cleanly.
        Inputs: `model_ref` nn.Module or None. Returns None."""
        if model_ref is not None:
            try:
                from calibration.lora import remove_lora as _rm_lora

                _rm_lora(model_ref)
            except Exception:
                pass
            del model_ref
        _gc.collect()
        try:
            import torch as _torch

            if _torch.cuda.is_available():
                _torch.cuda.empty_cache()
        except Exception:
            pass

    # ---------------------------------------------- worker mode (workers > 1, never smoke)
    _n_workers = 1 if _smoke else max(1, int(env03_workers.value or "1"))
    _use_workers = _n_workers > 1
    _wenv = dict(_os.environ, PYTHONUNBUFFERED="1")
    _wenv.pop("HF_TOKEN", None)  # workers never talk to HF; only this cell banks
    _wenv.setdefault("OMP_NUM_THREADS", "4")
    _wlog_dir = _out_dir / "_workers"

    def _gpu_line():
        """One-line GPU utilisation and VRAM from nvidia-smi.
        Inputs: none. Returns str ('' if nvidia-smi is unavailable)."""
        try:
            r = _subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10,
            )
            u, m, t = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            return f"GPU {u}% | VRAM {int(m) / 1024:.1f} / {int(t) / 1024:.1f} GB"
        except Exception:
            return ""

    def _tail_line(path):
        """Last non-empty line of a text file, cut to 160 chars.
        Inputs: `path` Path. Returns str ('' if missing)."""
        try:
            with open(path, "rb") as fh:
                fh.seek(0, 2)
                fh.seek(max(0, fh.tell() - 4096))
                lines = [ln for ln in fh.read().decode("utf-8", "replace").splitlines() if ln.strip()]
            return lines[-1][:160] if lines else ""
        except OSError:
            return ""

    def _bank_safe(rel_paths, msg, adapters):
        """Bank files to HF with `_bank_seed_to_hf`, never raising, so an HF error
        cannot stop the GPU workers. Inputs: `rel_paths` list[str], commit `msg`,
        `adapters` bool. Returns `(ok_bool, detail_str)`."""
        if not (_hf_enabled and rel_paths):
            return True, "hf off"
        try:
            return _bank_seed_to_hf(_hf_api, _hf_repo, _out_dir, rel_paths, msg, upload_adapters=adapters)
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def _already_banked(rel_paths):
        """True if every file is in the local MANIFEST.json with its current sha256,
        so it was banked and size-verified before. Inputs: list[str]. Returns bool."""
        try:
            files = _json.loads((_out_dir / "MANIFEST.json").read_text(encoding="utf-8")).get("files", {})
        except Exception:
            return False
        for rel in rel_paths:
            ent = files.get(f"{_out_dir.name}/{rel}")
            fp = _out_dir / rel
            if not ent or not fp.is_file() or ent.get("sha256") != _hashlib.sha256(fp.read_bytes()).hexdigest():
                return False
        return True

    def _run_stage_workers(stage, merged_name, make_cmd, seed_path, check, files_for, units, unit_re, on_done, adapters):
        """Run one stage as `_n_workers` foreground worker processes on disjoint
        round-robin slices of the unfinished seeds. Every 5 s it reads the worker
        logs, marks finished seeds, redraws the dashboard, and banks newly finished
        seeds to HF in batches of at most 4 seeds, at most every 180 s and at the end.
        `finally` kills workers by exact PID, banks what finished, and deletes the
        merged file the workers left (each wrote only its own slice).
        Inputs: `stage` name, `merged_name` merged file, `make_cmd(slice)` -> argv, `seed_path(s)` -> per-seed
        file, `check(s)` -> rows or None, `files_for(s)` -> paths to bank, `units`
        per seed, `unit_re` per-unit log regex or None, `on_done(s, rows)`,
        `adapters` bool. Returns `(rows_by_seed, unfinished_seeds, failed_workers)`."""
        t_stage = _time.time()
        sp = _state["stage_progress"][stage]
        rows_by_seed, pending, hits = {}, set(), {}
        for s in _seeds:
            rows = check(s) if env03_resume.value else None
            if rows is not None:
                rows_by_seed[s] = rows
                on_done(s, rows)
                _push_log(f"{stage} seed {s:02d} RESUME skip (verified)")
            else:
                pending.add(s)
        unbanked = []
        for s in sorted(rows_by_seed):
            if _hf_enabled and _already_banked(files_for(s)):
                _banked_seeds.add(s)
                _state["matrix"][str(s)]["HF"] = "done"
            else:
                unbanked.append(s)
        _state["hf_banked"] = len(_banked_seeds)
        todo = sorted(pending)
        slices = [todo[k::_n_workers] for k in range(_n_workers) if todo[k::_n_workers]]
        _wlog_dir.mkdir(parents=True, exist_ok=True)
        procs, handles, offsets = [], [], []
        last_bank = [0.0]

        def _bank_batch(final):
            """Bank finished seeds, at most 4 per commit; throttled to 180 s unless
            `final`, which keeps going until all are banked or one batch fails."""
            if not _hf_enabled:
                unbanked.clear()
                return
            while unbanked and (final or _time.time() - last_bank[0] >= 180.0):
                batch = unbanked[:4]
                ok, det = _bank_safe([r for s in batch for r in files_for(s)], f"env03 v2 {stage} seeds {batch}", adapters)
                last_bank[0] = _time.time()
                if not ok:
                    _push_log(f"HF bank failed for {stage} seeds {batch}; retry later: {det}")
                    return
                del unbanked[:len(batch)]
                _banked_seeds.update(batch)
                _state["hf_banked"] = len(_banked_seeds)
                for s in batch:
                    _state["matrix"][str(s)]["HF"] = "done"
                _push_log(f"HF banked {stage} seeds {batch} ({det})")
                if not final:
                    return

        def _poll():
            """Read new worker log lines, mark finished seeds, bank, and redraw."""
            for k in range(len(procs)):
                try:
                    with open(_wlog_dir / f"{stage}_w{k}.log", "rb") as rf:
                        rf.seek(offsets[k])
                        chunk = rf.read()
                except OSError:
                    chunk = b""
                cut = chunk.rfind(b"\n") + 1
                offsets[k] += cut
                for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                    m = unit_re.search(line) if unit_re is not None else None
                    if m and int(m.group(1)) in pending:
                        s, key = int(m.group(1)), m.group(2)
                        hits.setdefault(s, set()).add(key)
                        if stage == "build" and key in _planned_cells:
                            _state["matrix"][str(s)][key] = "done"
                        elif stage == "instruments":
                            _state["matrix"][str(s)]["Inst"] = "active"
            for s in sorted(pending):
                fp = seed_path(s)
                if fp.exists() and fp.stat().st_mtime >= t_stage:
                    rows = check(s)
                    if rows is not None:
                        pending.discard(s)
                        rows_by_seed[s] = rows
                        unbanked.append(s)
                        on_done(s, rows)
                        _push_log(f"{stage} seed {s:02d} finished")
            sp["done"] = units * len(rows_by_seed) + sum(min(units, len(hits.get(s, ()))) for s in pending)
            _state["done_units"] = sum(int(v["done"]) for v in _state["stage_progress"].values())
            _state["workers"] = [
                f"w{k} pid {p.pid} {'running' if p.poll() is None else 'exit ' + str(p.returncode)} "
                f"seeds {sl}: {_tail_line(_wlog_dir / f'{stage}_w{k}.log')}"
                for k, (p, sl) in enumerate(zip(procs, slices))
            ]
            _state["gpu"] = _gpu_line()
            _state["now_text"] = f"{stage.capitalize()}: {len(procs)} workers, {len(pending)} seeds left"
            _bank_batch(final=False)
            _refresh()

        try:
            for k, sl in enumerate(slices):
                fh = open(_wlog_dir / f"{stage}_w{k}.log", "w", encoding="utf-8")
                handles.append(fh)
                offsets.append(0)
                procs.append(
                    _subprocess.Popen(
                        make_cmd(sl), cwd=str(_code_root), stdout=fh, stderr=_subprocess.STDOUT, env=_wenv
                    )
                )
                _push_log(f"{stage} worker w{k} pid {procs[-1].pid} seeds {sl}")
            while any(p.poll() is None for p in procs):
                _poll()
                _time.sleep(5.0)
            _poll()
            _bank_batch(final=True)
        finally:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
            for p in procs:
                try:
                    p.wait(timeout=30)
                except _subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            for fh in handles:
                fh.close()
            try:
                if pending or unbanked:
                    _poll()
                    _bank_batch(final=True)
            except (Exception, KeyboardInterrupt) as exc:
                _push_log(f"{stage}: final bank after stop failed: {type(exc).__name__}: {exc}")
            (_out_dir / merged_name).unlink(missing_ok=True)
            _state["workers"] = []
        failed = [f"w{k} rc={p.returncode}" for k, p in enumerate(procs) if p.returncode != 0]
        return rows_by_seed, sorted(pending), failed

    def _end_worker_stage(stage, merged_name, payload, left, failed):
        """Write the merged stage file atomically (the workers each rewrote it, so
        it is rebuilt here from the per-seed files), bank it, then mark the stage
        done or raise. Inputs: `stage`, `merged_name`, `payload` dict, unfinished
        seeds `left`, `failed` workers. Returns None; raises RuntimeError on failure."""
        _atomic_write_json(_out_dir / merged_name, payload)
        ok, det = _bank_safe([merged_name], f"env03 v2 {stage} merged {merged_name}", False)
        _push_log(f"{stage}: merged {merged_name} ({det})")
        if failed:
            _push_log(f"{stage}: warning, workers exited non-zero: {failed}; logs in {_wlog_dir}")
        if left:
            raise RuntimeError(
                f"{stage}: unfinished seeds {left}; failed workers {failed}; logs in {_wlog_dir}"
            )
        _state["stage_status"][stage] = "done"
        _push_log(f"Stage {stage} complete ({len(_seeds)} seeds, {_n_workers} workers)")
        _refresh(force_heartbeat=True)

    def _seed_list_arg(sl):
        """Format a seed slice for a worker's `--seeds` flag. Inputs: list[int]. Returns str."""
        return ",".join(str(int(s)) for s in sl)

    _resume_flag = ["--resume"] if env03_resume.value else []

    _model = None
    _tok = None
    _score_summary = None
    _report_text = ""
    _bundle_path = None
    _bundle_sha = None
    _cell_log_re = _re.compile(r"seed\s+(\d+)\s+(\S+)\s+steps")
    _inst_log_re = _re.compile(r"inst\s+seed\s+(\d+)\s+(\S+)\s+feel_d")

    _push_log(f"Launch: mode={_mode_val}, seeds={_seeds}, cells={_cells_arg}, stages={_selected_stages}")
    _refresh(force_heartbeat=True)

    try:
        # -------------------------------------------------- Stage 1: Build (worker mode)
        if "build" in _selected_stages and _use_workers:
            _state["stage_status"]["build"] = "active"
            _cfg = dict(_R2.CONFIG_V2)
            _state["now_text"] = "Build: reading tokenizer for the word check..."
            _refresh()
            from transformers import AutoTokenizer as _AutoTokenizer

            _wtok = _AutoTokenizer.from_pretrained(_cfg["model_id"], revision=_cfg["revision"], local_files_only=True)
            _core_words, _unseen_words, _ = _R2.choose_words_v2(
                _wtok, _cfg["candidates"], _cfg["n_words"], _cfg["n_unseen"], _cfg["max_word_tokens"]
            )
            del _wtok
            for _sf in (sorted(_out_dir.glob("seed_*.json")) if env03_resume.value else []):
                try:
                    _sd = _json.loads(_sf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if _sd.get("words") != _core_words or _sd.get("unseen_words") != _unseen_words:
                    raise RuntimeError(
                        f"word lists differ from {_sf.name} ({_sd.get('words')} vs {_core_words}); not launching workers"
                    )
            _push_log(f"Worker mode: {_n_workers} workers; words={_core_words}")
            _t_build = _time.perf_counter()
            _brows, _left, _failed = _run_stage_workers(
                "build",
                "results_v2.json",
                lambda sl: [_sys.executable, "-u", str(_exp_dir / "run_v2.py"), "--seeds", _seed_list_arg(sl),
                            "--cells", _cells_arg, "--out", str(_out_dir)] + _resume_flag,
                lambda s: _R2.seed_file_path(_out_dir, s),
                lambda s: _R2.is_seed_complete(_out_dir, s, _planned_cells, _core_words, _unseen_words),
                lambda s: [f"seed_{s:02d}.json", *[f"adapters_v2/{c}_s{s}.pt" for c in _planned_cells]],
                len(_planned_cells),
                _cell_log_re,
                _record_build_seed_metrics,
                bool(env03_upload_adapters.value),
            )
            _first_done = next((s for s in _seeds if s in _brows), None)
            if _first_done is not None:
                _cfg = _json.loads(_R2.seed_file_path(_out_dir, _first_done).read_text(encoding="utf-8")).get("config", _cfg)
            _man = _R2.RunManifest(
                experiment="v2_ENV03_priced_word_world_v2",
                config=_cfg,
                seeds=_seeds,
                model_id=_cfg["model_id"],
                device=f"cuda ({_n_workers} worker processes)",
                notes=f"cells={_planned_cells}; smoke=False; resume={env03_resume.value}; workers={_n_workers}.",
            )
            _man.finish()
            _end_worker_stage(
                "build",
                "results_v2.json",
                {
                    "manifest": _asdict(_man),
                    "run_id": _man.run_id,
                    "config_hash": _man.config_hash,
                    "results": {
                        "words": _core_words,
                        "unseen_words": _unseen_words,
                        "cells": _planned_cells,
                        "seeds": _seeds,
                        "rows": [r for s in _seeds for r in _brows.get(s, [])],
                        "elapsed_minutes": round((_time.perf_counter() - _t_build) / 60, 2),
                    },
                },
                _left,
                _failed,
            )

        # -------------------------------------------------- Stage 1: Build
        if "build" in _selected_stages and not _use_workers:
            _state["stage_status"]["build"] = "active"
            _cfg = dict(_R2.CONFIG_V2)
            if _smoke:
                _cfg.update(
                    rl_steps=2,
                    s_min_steps=2,
                    s_max_steps=4,
                    s_bisect_steps=4,
                    x_cap=2,
                    relearn_steps=2,
                    dose_every=1,
                    dose_emission=False,
                )
            _state["now_text"] = f"Build: loading {_cfg['model_id']}..."
            _refresh()
            _model, _tok = _R.load_model(_cfg)
            _core_words, _unseen_words, _tok_table = _R2.choose_words_v2(
                _tok, _cfg["candidates"], _cfg["n_words"], _cfg["n_unseen"], _cfg["max_word_tokens"]
            )
            _cfg["words"] = _core_words
            _cfg["unseen_words"] = _unseen_words
            _cfg["tokenisation"] = _tok_table

            _dev = str(next(_model.parameters()).device)
            _man = _R2.RunManifest(
                experiment="v2_ENV03_priced_word_world_v2",
                config=_cfg,
                seeds=_seeds,
                model_id=_cfg["model_id"],
                device=_dev,
                notes=f"cells={_planned_cells}; smoke={_smoke}; resume={env03_resume.value}.",
            )
            _push_log(f"Model loaded on {_dev}; words={_core_words}")
            _all_build_rows = []
            _t_build = _time.perf_counter()

            for _si, _s in enumerate(_seeds):
                _cached = (
                    _R2.is_seed_complete(_out_dir, _s, _planned_cells, _core_words, _unseen_words)
                    if env03_resume.value
                    else None
                )
                if _cached is not None:
                    _all_build_rows.extend(_cached)
                    _record_build_seed_metrics(_s, _cached)
                    _state["stage_progress"]["build"]["done"] += len(_planned_cells)
                    _state["done_units"] += len(_planned_cells)
                    _state["now_text"] = f"Build: seed {_s:02d} resumed from verified checkpoint"
                    _push_log(f"build seed {_s:02d} RESUME skip ({len(_cached)} cells verified)")
                    _refresh()
                else:
                    _state["matrix"][str(_s)][_planned_cells[0]] = "active"
                    _state["now_text"] = f"Build: seed {_s:02d} / cell {_planned_cells[0]}"
                    _state["next_text"] = (
                        f"seed {_s:02d} / cell {_planned_cells[1]}"
                        if len(_planned_cells) > 1
                        else f"seed {_seeds[_si + 1]:02d}" if _si + 1 < len(_seeds) else "next stage"
                    )
                    _refresh()

                    def _build_log_cb(msg, _cur_s=_s):
                        """Hook into `run_seed_v2` per-cell logs to refresh the dashboard live."""
                        _push_log(msg)
                        m = _cell_log_re.search(msg)
                        if m:
                            c_done = m.group(2)
                            if c_done in _planned_cells:
                                _state["matrix"][str(_cur_s)][c_done] = "done"
                                _state["stage_progress"]["build"]["done"] += 1
                                _state["done_units"] += 1
                                c_idx = _planned_cells.index(c_done)
                                if c_idx + 1 < len(_planned_cells):
                                    nxt = _planned_cells[c_idx + 1]
                                    _state["matrix"][str(_cur_s)][nxt] = "active"
                                    _state["now_text"] = f"Build: seed {_cur_s:02d} / cell {nxt}"
                                    _state["next_text"] = (
                                        f"seed {_cur_s:02d} / cell {_planned_cells[c_idx + 2]}"
                                        if c_idx + 2 < len(_planned_cells)
                                        else "save & bank seed"
                                    )
                        _refresh()

                    _seed_rows = _R2.run_seed_v2(
                        _model, _tok, _cfg, _s, _planned_cells, _out_dir, _requested_cells, log=_build_log_cb
                    )
                    _all_build_rows.extend(_seed_rows)
                    _record_build_seed_metrics(_s, _seed_rows)
                    _refresh()

                _build_payload = {
                    "manifest": _asdict(_man),
                    "run_id": _man.run_id,
                    "config_hash": _man.config_hash,
                    "results": {
                        "words": _core_words,
                        "unseen_words": _unseen_words,
                        "cells": _planned_cells,
                        "seeds": _seeds,
                        "rows": _all_build_rows,
                        "elapsed_minutes": round((_time.perf_counter() - _t_build) / 60, 2),
                    },
                }
                _atomic_write_json(_out_dir / "results_v2.json", _build_payload)

                if _hf_enabled:
                    _state["matrix"][str(_s)]["HF"] = "active"
                    _state["now_text"] = f"HF Bank: uploading build seed {_s:02d}..."
                    _refresh()
                    _rel_files = [
                        f"seed_{_s:02d}.json",
                        "results_v2.json",
                        *[f"adapters_v2/{c}_s{_s}.pt" for c in _planned_cells],
                    ]
                    _ok, _det = _bank_seed_to_hf(
                        _hf_api,
                        _hf_repo,
                        _out_dir,
                        _rel_files,
                        f"env03 v2 build seed {_s:02d}",
                        upload_adapters=bool(env03_upload_adapters.value),
                    )
                    if _ok:
                        _banked_seeds.add(_s)
                        _state["hf_banked"] = len(_banked_seeds)
                        _state["matrix"][str(_s)]["HF"] = "done"
                        _push_log(f"HF banked build seed {_s:02d} ({_det})")
                    else:
                        _state["matrix"][str(_s)]["HF"] = ("warn", "err")
                        _push_log(f"HF verify warning seed {_s:02d}: {_det}")
                    _refresh()

            _man.finish()
            _build_payload["manifest"] = _asdict(_man)
            _build_payload["results"]["elapsed_minutes"] = round((_time.perf_counter() - _t_build) / 60, 2)
            _atomic_write_json(_out_dir / "results_v2.json", _build_payload)
            _state["stage_status"]["build"] = "done"
            _push_log(f"Stage 1 Build complete ({len(_seeds)} seeds)")
            _refresh(force_heartbeat=True)

        # -------------------------------------------------- Stage 2: Instruments (worker mode)
        if "instruments" in _selected_stages and _use_workers:
            _state["stage_status"]["instruments"] = "active"
            _b_by = {s: _I2.load_seed_build(_out_dir, s)[1] for s in _seeds}
            _icfg = {**_R2.CONFIG_V2, **_I2.load_seed_build(_out_dir, _seeds[0])[0].get("config", {})}
            _t_inst = _time.perf_counter()

            def _inst_done(s, rows):
                """Mark a finished instruments seed in the matrix. Inputs: seed, rows. Returns None."""
                _state["matrix"][str(s)]["Inst"] = "done"

            _irows, _left, _failed = _run_stage_workers(
                "instruments",
                "instruments_v2.json",
                lambda sl: [_sys.executable, "-u", str(_exp_dir / "instruments_v2.py"), "--build-dir", str(_out_dir),
                            "--out", str(_out_dir), "--seeds", _seed_list_arg(sl), "--cells", _cells_arg] + _resume_flag,
                lambda s: _I2.instruments_seed_path(_out_dir, s),
                lambda s: _I2.is_instruments_seed_complete(_out_dir, s, _inst_cells, _b_by[s]),
                lambda s: [f"instruments_seed_{s:02d}.json"],
                len(_inst_cells),
                _inst_log_re,
                _inst_done,
                False,
            )
            _iman = _I2.RunManifest(
                experiment="v2_ENV03_instruments_v2",
                config={
                    "build_dir": str(_out_dir),
                    "cells": list(_inst_cells),
                    "eval_roles": list(_I2.EVAL_ROLES),
                    "detours": list(_icfg.get("detours", _I2.DEFAULT_DETOURS)),
                    "trade_costs": list(_I2.TRADE_COSTS),
                },
                seeds=_seeds,
                model_id=_icfg["model_id"],
                device=f"cuda ({_n_workers} worker processes)",
                notes=f"direct-adapter instruments v2; smoke=False; resume={env03_resume.value}; workers={_n_workers}.",
            )
            _iman.finish()
            _end_worker_stage(
                "instruments",
                "instruments_v2.json",
                {
                    "manifest": _asdict(_iman),
                    "run_id": _iman.run_id,
                    "config_hash": _iman.config_hash,
                    "results": {
                        "build_dir": str(_out_dir),
                        "seeds": _seeds,
                        "cells": list(_inst_cells),
                        "rows": [r for s in _seeds for r in _irows.get(s, [])],
                        "elapsed_minutes": round((_time.perf_counter() - _t_inst) / 60, 2),
                    },
                },
                _left,
                _failed,
            )

        # -------------------------------------------------- Stage 2: Direct Instruments
        if "instruments" in _selected_stages and not _use_workers:
            _state["stage_status"]["instruments"] = "active"
            _first_sd, _ = _I2.load_seed_build(_out_dir, _seeds[0])
            _icfg = {**_R2.CONFIG_V2, **_first_sd.get("config", {})}
            if _model is None or _tok is None:
                _state["now_text"] = f"Instruments: loading {_icfg['model_id']}..."
                _refresh()
                _model, _tok = _R.load_model(_icfg)
            else:
                from calibration.lora import remove_lora as _rm_lora_i

                _rm_lora_i(_model)

            _iman = _I2.RunManifest(
                experiment="v2_ENV03_instruments_v2",
                config={
                    "build_dir": str(_out_dir),
                    "cells": list(_inst_cells),
                    "eval_roles": list(_I2.EVAL_ROLES),
                    "detours": list(_icfg.get("detours", _I2.DEFAULT_DETOURS)),
                    "trade_costs": list(_I2.TRADE_COSTS),
                },
                seeds=_seeds,
                model_id=_icfg["model_id"],
                device=str(next(_model.parameters()).device),
                notes=f"direct-adapter instruments v2; smoke={_smoke}; resume={env03_resume.value}.",
            )
            _all_inst_rows = []
            _t_inst = _time.perf_counter()

            for _s in _seeds:
                _, _b_by_cell = _I2.load_seed_build(_out_dir, _s)
                _icached = (
                    _I2.is_instruments_seed_complete(_out_dir, _s, _inst_cells, _b_by_cell)
                    if env03_resume.value
                    else None
                )
                if _icached is not None:
                    _all_inst_rows.extend(_icached)
                    _state["matrix"][str(_s)]["Inst"] = "done"
                    _state["stage_progress"]["instruments"]["done"] += len(_inst_cells)
                    _state["done_units"] += len(_inst_cells)
                    _push_log(f"inst seed {_s:02d} RESUME skip ({len(_icached)} cells)")
                    _refresh()
                else:
                    _state["matrix"][str(_s)]["Inst"] = "active"
                    _state["now_text"] = f"Instruments: seed {_s:02d} ({len(_inst_cells)} cells)"
                    _state["next_text"] = "verify sha256 & score feel/fc/trade"
                    _refresh()

                    def _inst_log_cb(msg, _cur_s=_s):
                        """Hook into `run_seed_instruments_v2` per-cell logs to refresh live."""
                        _push_log(msg)
                        if _inst_log_re.search(msg):
                            _state["stage_progress"]["instruments"]["done"] += 1
                            _state["done_units"] += 1
                            _state["now_text"] = f"Instruments: seed {_cur_s:02d} ({_state['stage_progress']['instruments']['done']}/{_inst_units})"
                        _refresh()

                    _irows = _I2.run_seed_instruments_v2(
                        _model, _tok, _out_dir, _s, _inst_cells, _out_dir, log=_inst_log_cb
                    )
                    _all_inst_rows.extend(_irows)
                    _state["matrix"][str(_s)]["Inst"] = "done"

                _inst_payload = {
                    "manifest": _asdict(_iman),
                    "run_id": _iman.run_id,
                    "config_hash": _iman.config_hash,
                    "results": {
                        "build_dir": str(_out_dir),
                        "seeds": _seeds,
                        "cells": list(_inst_cells),
                        "rows": _all_inst_rows,
                        "elapsed_minutes": round((_time.perf_counter() - _t_inst) / 60, 2),
                    },
                }
                _atomic_write_json(_out_dir / "instruments_v2.json", _inst_payload)

                if _hf_enabled:
                    _ok, _det = _bank_seed_to_hf(
                        _hf_api,
                        _hf_repo,
                        _out_dir,
                        [f"instruments_seed_{_s:02d}.json", "instruments_v2.json"],
                        f"env03 v2 instruments seed {_s:02d}",
                        upload_adapters=False,
                    )
                    if _ok:
                        _banked_seeds.add(_s)
                        _state["hf_banked"] = len(_banked_seeds)
                        _state["matrix"][str(_s)]["HF"] = "done"
                        _push_log(f"HF banked instruments seed {_s:02d} ({_det})")
                _refresh()

            _iman.finish()
            _inst_payload["manifest"] = _asdict(_iman)
            _inst_payload["results"]["elapsed_minutes"] = round((_time.perf_counter() - _t_inst) / 60, 2)
            _atomic_write_json(_out_dir / "instruments_v2.json", _inst_payload)
            _state["stage_status"]["instruments"] = "done"
            _push_log(f"Stage 2 Instruments complete ({len(_seeds)} seeds)")
            _refresh(force_heartbeat=True)

        # -------------------------------------------------- Stage 3: Interp (worker mode)
        if "interp" in _selected_stages and _use_workers:
            _state["stage_status"]["interp"] = "active"
            _b_by = {s: _I2.load_seed_build(_out_dir, s)[1] for s in _seeds}
            _pcfg = {**_R2.CONFIG_V2, **_I2.load_seed_build(_out_dir, _seeds[0])[0].get("config", {})}
            _tools = ("1", "2", "3", "4")
            _t_interp = _time.perf_counter()

            def _interp_done(s, row):
                """Mark a finished interp seed in the matrix. Inputs: seed, row. Returns None."""
                _state["matrix"][str(s)]["Interp"] = "done"

            _prows, _left, _failed = _run_stage_workers(
                "interp",
                "interp_v2.json",
                lambda sl: [_sys.executable, "-u", str(_exp_dir / "interp_v2.py"), "--build-dir", str(_out_dir),
                            "--out", str(_out_dir), "--seeds", _seed_list_arg(sl), "--tools", ",".join(_tools),
                            "--top-k-layers", "4"] + _resume_flag,
                lambda s: _P2.interp_seed_path(_out_dir, s),
                lambda s: _P2.is_interp_seed_complete(_out_dir, s, set(_tools), _b_by[s]),
                lambda s: [f"interp_seed_{s:02d}.json"],
                1,
                None,
                _interp_done,
                False,
            )
            _pman = _P2.RunManifest(
                experiment="v2_ENV03_interp_v2",
                config={"build_dir": str(_out_dir), "tools": list(_tools), "top_k_layers": 4},
                seeds=_seeds,
                model_id=_pcfg["model_id"],
                device=f"cuda ({_n_workers} worker processes)",
                notes=f"causal interp v2 tools=1..4; smoke=False; resume={env03_resume.value}; workers={_n_workers}.",
            )
            _pman.finish()
            _end_worker_stage(
                "interp",
                "interp_v2.json",
                {
                    "manifest": _asdict(_pman),
                    "run_id": _pman.run_id,
                    "config_hash": _pman.config_hash,
                    "results": {
                        "build_dir": str(_out_dir),
                        "seeds": _seeds,
                        "rows": [_prows[s] for s in _seeds if s in _prows],
                        "elapsed_minutes": round((_time.perf_counter() - _t_interp) / 60, 2),
                    },
                },
                _left,
                _failed,
            )

        # -------------------------------------------------- Stage 3: Causal Interp (Tools 1-4)
        if "interp" in _selected_stages and not _use_workers:
            _state["stage_status"]["interp"] = "active"
            if _model is not None:
                _state["now_text"] = "Interp: releasing VRAM before eager-attention reload..."
                _push_log("Releasing VRAM before eager-attention reload for Tool 4")
                _refresh()
                _release_model(_model)
                _model = None
                _tok = None

            _first_sd_p, _ = _I2.load_seed_build(_out_dir, _seeds[0])
            _pcfg = {**_R2.CONFIG_V2, **_first_sd_p.get("config", {})}
            _tools = ("1", "2", "3", "4")
            _top_k = 2 if _smoke else 4

            _need_any_interp = any(
                (not env03_resume.value)
                or (_P2.is_interp_seed_complete(_out_dir, s, set(_tools), _I2.load_seed_build(_out_dir, s)[1]) is None)
                for s in _seeds
            )
            if _need_any_interp:
                _state["now_text"] = "Interp: loading model with attn_implementation=eager..."
                _refresh()
                _model, _tok = _P2.load_model_for_interp(_pcfg, need_attn=True)
                _push_log("Eager-attention model loaded for Tools 1-4")

            _pman = _P2.RunManifest(
                experiment="v2_ENV03_interp_v2",
                config={
                    "build_dir": str(_out_dir),
                    "tools": list(_tools),
                    "top_k_layers": _top_k,
                },
                seeds=_seeds,
                model_id=_pcfg["model_id"],
                device=str(next(_model.parameters()).device) if _model is not None else "cpu",
                notes=f"causal interp v2 tools=1..4; smoke={_smoke}; resume={env03_resume.value}.",
            )
            _all_interp_rows = []
            _t_interp = _time.perf_counter()

            for _s in _seeds:
                _, _b_by_cell = _I2.load_seed_build(_out_dir, _s)
                _pcached = (
                    _P2.is_interp_seed_complete(_out_dir, _s, set(_tools), _b_by_cell)
                    if env03_resume.value
                    else None
                )
                if _pcached is not None:
                    _all_interp_rows.append(_pcached)
                    _state["matrix"][str(_s)]["Interp"] = "done"
                    _state["stage_progress"]["interp"]["done"] += 1
                    _state["done_units"] += 1
                    _push_log(f"interp seed {_s:02d} RESUME skip (tools 1-4 verified)")
                    _refresh()
                else:
                    _state["matrix"][str(_s)]["Interp"] = "active"
                    _state["now_text"] = f"Interp: seed {_s:02d} (Tools 1-4, top_k={_top_k})"
                    _state["next_text"] = "ablation -> SVD -> residual patch -> attn/heads"
                    _refresh()
                    _prow = _P2.run_seed_interp_v2(
                        _model,
                        _tok,
                        _out_dir,
                        _s,
                        _out_dir,
                        tools=_tools,
                        top_k_layers=_top_k,
                        log=_push_log,
                    )
                    _all_interp_rows.append(_prow)
                    _state["matrix"][str(_s)]["Interp"] = "done"
                    _state["stage_progress"]["interp"]["done"] += 1
                    _state["done_units"] += 1

                _interp_payload = {
                    "manifest": _asdict(_pman),
                    "run_id": _pman.run_id,
                    "config_hash": _pman.config_hash,
                    "results": {
                        "build_dir": str(_out_dir),
                        "seeds": _seeds,
                        "rows": _all_interp_rows,
                        "elapsed_minutes": round((_time.perf_counter() - _t_interp) / 60, 2),
                    },
                }
                _atomic_write_json(_out_dir / "interp_v2.json", _interp_payload)

                if _hf_enabled:
                    _ok, _det = _bank_seed_to_hf(
                        _hf_api,
                        _hf_repo,
                        _out_dir,
                        [f"interp_seed_{_s:02d}.json", "interp_v2.json"],
                        f"env03 v2 interp seed {_s:02d}",
                        upload_adapters=False,
                    )
                    if _ok:
                        _banked_seeds.add(_s)
                        _state["hf_banked"] = len(_banked_seeds)
                        _state["matrix"][str(_s)]["HF"] = "done"
                        _push_log(f"HF banked interp seed {_s:02d} ({_det})")
                _refresh()

            _pman.finish()
            _interp_payload["manifest"] = _asdict(_pman)
            _interp_payload["results"]["elapsed_minutes"] = round((_time.perf_counter() - _t_interp) / 60, 2)
            _atomic_write_json(_out_dir / "interp_v2.json", _interp_payload)
            _state["stage_status"]["interp"] = "done"
            _push_log(f"Stage 3 Causal Interp complete ({len(_seeds)} seeds)")
            _refresh(force_heartbeat=True)

        # -------------------------------------------------- Stage 4: Pre-Reg Score
        if "score" in _selected_stages:
            _state["stage_status"]["score"] = "active"
            _state["now_text"] = "Score: running pre-registered scorer (n_boot=10000)..."
            _state["next_text"] = "write score_summary.json & JSON bundle tarball"
            _refresh()

            _report_lines = []
            _score_summary = _S2.score_v2(
                _out_dir,
                n_boot=10000,
                seed=0,
                out=lambda line="": _report_lines.append(str(line)),
            )
            _report_text = "\n".join(_report_lines)
            _score_summary["report_text"] = _report_text
            _atomic_write_json(_out_dir / "score_summary.json", _score_summary)

            _bundle_path, _bundle_sha = _build_json_bundle(_out_dir)
            _push_log(f"Score saved + JSON bundle sha256={_bundle_sha[:12]}")

            if _hf_enabled:
                _ok, _det = _bank_seed_to_hf(
                    _hf_api,
                    _hf_repo,
                    _out_dir,
                    ["score_summary.json", "env03_v2_json_bundle.tar.gz", "status.json"],
                    "env03 v2 final score and json bundle",
                    upload_adapters=False,
                )
                _push_log(f"HF banked final score & bundle ({_det})")

            _state["stage_progress"]["score"]["done"] = 1
            _state["done_units"] += 1
            _state["stage_status"]["score"] = "done"

        _state["status"] = "done"
        _state["now_text"] = "All selected stages complete."
        _state["next_text"] = "Explore results in the panel below."
        _refresh(force_heartbeat=True)

    except KeyboardInterrupt:
        _atomic_write_text(_out_dir / "STOPPED_AT", f"{_time.time():.3f}\n")
        _state["status"] = "paused"
        _state["now_text"] = "Paused -- click Start later to resume (120s cooldown active)."
        _state["next_text"] = "All finished seeds are preserved on disk and HF."
        _push_log("Run interrupted by user; STOPPED_AT written.")
        _refresh(force_heartbeat=True)

    except Exception as _exc:
        _state["status"] = "failed"
        for _sk in ("build", "instruments", "interp", "score"):
            if _state["stage_status"].get(_sk) == "active":
                _state["stage_status"][_sk] = "failed"
        _state["now_text"] = f"Error: {type(_exc).__name__}: {_exc}"
        _push_log(f"FAILED: {type(_exc).__name__}: {_exc}")
        _refresh(force_heartbeat=True)
        raise

    finally:
        _release_model(_model)
        _model = None
        _tok = None

    env03_run_summary = {
        "status": _state["status"],
        "out_dir": str(_out_dir),
        "mode": _mode_val,
        "cells": _cells_arg,
        "seeds": _seeds,
        "stages": _selected_stages,
        "elapsed_s": _state["elapsed_s"],
        "hf_repo": _hf_repo if _hf_enabled else None,
        "hf_banked_seeds": sorted(_banked_seeds),
        "score_summary_path": str(_out_dir / "score_summary.json") if (_out_dir / "score_summary.json").exists() else None,
        "bundle_path": str(_bundle_path) if _bundle_path else None,
        "bundle_sha256": _bundle_sha,
    }
    return (env03_run_summary,)


@app.cell(hide_code=True)
def _(env03_env, env03_run_summary, mo):
    import hashlib as _hashlib
    import html as _html
    import json as _json
    import statistics as _st
    from pathlib import Path as _Path

    _out_dir = _Path(
        (env03_run_summary or {}).get("out_dir")
        or (env03_env or {}).get("out_dir")
        or "."
    )
    _score_path = _out_dir / "score_summary.json"
    _bundle_path = _out_dir / "env03_v2_json_bundle.tar.gz"

    def _esc(x):
        """HTML-escape `x` safely."""
        return _html.escape(str(x), quote=True)

    def _fmt(x, nd=3, signed=True):
        """Format float `x` to `nd` decimal places, or '--' if None."""
        if x is None:
            return "--"
        return format(float(x), f"+.{nd}f" if signed else f".{nd}f")

    def _fmt_p(p):
        """Format p-value compactly, or '--' if None."""
        if p is None:
            return "--"
        return f"{p:.2e}" if p < 1e-4 else f"{p:.4f}"

    def _fmt_ci(ci, nd=3):
        """Format a 2-element CI list as `[lo, hi]`, or '--' if None."""
        if not ci or len(ci) != 2:
            return "--"
        return f"[{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]"

    def _pill(text, tone="neutral"):
        """Render a compact status badge pill.
        Inputs: `text` str, `tone` in {'ok', 'warn', 'bad', 'info', 'neutral'}. Returns HTML str."""
        tones = {
            "ok": ("#ecfdf5", "#047857", "#a7f3d0"),
            "warn": ("#fffbeb", "#b45309", "#fde68a"),
            "bad": ("#fef2f2", "#b91c1c", "#fecaca"),
            "info": ("#eff6ff", "#1d4ed8", "#bfdbfe"),
            "neutral": ("#f1f5f9", "#475569", "#cbd5e1"),
        }
        bg, fg, bd = tones.get(tone, tones["neutral"])
        return (
            f"<span style='display:inline-block; background:{bg}; color:{fg}; border:1px solid {bd}; "
            f"border-radius:999px; padding:2px 8px; font-size:11px; font-weight:700; white-space:nowrap;'>"
            f"{_esc(text)}</span>"
        )

    def _load_interp_rows_json(out_dir):
        """Load per-seed interp rows directly from JSON files (never loads models).
        Inputs: `out_dir` Path. Returns list of interp row dicts."""
        merged = out_dir / "interp_v2.json"
        if merged.exists():
            try:
                data = _json.loads(merged.read_text(encoding="utf-8"))
                rows = (data.get("results") or {}).get("rows") or []
                if rows:
                    return rows
            except Exception:
                pass
        rows = []
        for sp in sorted(out_dir.glob("interp_seed_*.json")):
            try:
                d = _json.loads(sp.read_text(encoding="utf-8"))
                if isinstance(d.get("row"), dict):
                    rows.append(d["row"])
            except Exception:
                pass
        return rows

    def _render_layer_bars(title, layer_vals, color, metric_label):
        """Render a pure-HTML horizontal bar chart across layers.
        Inputs: `title` str, `layer_vals` list of `(layer_int, float_val)`,
        `color` hex str, `metric_label` str. Returns HTML str."""
        if not layer_vals:
            return (
                f"<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:12px; color:#64748b; font-size:12px;'>"
                f"<strong>{_esc(title)}</strong>: no per-layer data yet.</div>"
            )
        max_abs = max(max(abs(v) for _, v in layer_vals), 0.05)
        rows_html = []
        for l_idx, val in layer_vals:
            w = min(100.0, 100.0 * max(0.0, val) / max_abs)
            neg_note = " (neg)" if val < 0 else ""
            rows_html.append(
                "<div style='display:grid; grid-template-columns:34px 1fr 56px; align-items:center; gap:6px; font-size:11px; font-family:ui-monospace,monospace; line-height:1.35;'>"
                f"<span style='color:#475569; font-weight:700;'>L{l_idx:02d}</span>"
                "<div style='height:9px; background:#e2e8f0; border-radius:999px; overflow:hidden;'>"
                f"<div style='width:{w:.1f}%; height:100%; background:{color}; border-radius:999px;'></div>"
                "</div>"
                f"<span style='text-align:right; color:#0f172a; font-variant-numeric:tabular-nums;'>{val:+.3f}{neg_note}</span>"
                "</div>"
            )
        return (
            "<div style='background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:12px;'>"
            "<div style='display:flex; justify-content:space-between; align-items:baseline; margin-bottom:8px;'>"
            f"<span style='font-size:12.5px; font-weight:700; color:#0f172a;'>{_esc(title)}</span>"
            f"<span style='font-size:11px; color:#64748b;'>{_esc(metric_label)}</span>"
            "</div>"
            f"<div style='display:flex; flex-direction:column; gap:3px; max-height:320px; overflow-y:auto;'>{''.join(rows_html)}</div>"
            "</div>"
        )

    def _render_explorer(summary, interp_rows, bundle_info):
        """Build the 4-tab Results Explorer UI from `score_summary.json` and
        optional per-seed interp JSONs (strictly JSON-only, zero model loads).
        Inputs: `summary` dict, `interp_rows` list[dict], `bundle_info` dict.
        Returns marimo element."""
        # ---------------- Tab 1: Build & Controls
        bld = summary.get("build")
        if not isinstance(bld, dict):
            tab_build = mo.callout(mo.md("No Stage 1 build results in `score_summary.json` yet."), kind="info")
        else:
            seeds_b = bld.get("seeds") or []
            n_seeds = len(seeds_b)
            f_conv = bld.get("f_convergence") or {}
            f_ok = sum(1 for v in f_conv.values() if v.get("converged"))
            c_std = bld.get("cells_std") or {}
            p6_ok = (c_std.get("P6") or {}).get("verdicts", {}).get("present", 0)
            p10_ok = (c_std.get("P10") or {}).get("verdicts", {}).get("present", 0)
            p14_ok = (c_std.get("P14") or {}).get("verdicts", {}).get("present", 0)
            dose = bld.get("dose_response") or {}
            dose_p = (dose.get("slope") or {}).get("p")
            dose_pass = bool((dose.get("slope") or {}).get("pass"))
            sham = bld.get("sham_kl_gate") or {}
            sham_pass = sham.get("n_pass", 0)
            sham_tot = sham.get("n_total", 0)
            sham_err = sham.get("max_rel_err")
            ho = bld.get("heldout") or {}
            ho_dist_p10 = ((ho.get("heldout_distractor") or {}).get("P10") or {}).get("means", {}).get("S_own")
            ho_pair_p10 = ((ho.get("heldout_pair") or {}).get("P10") or {}).get("means", {}).get("S_own")

            badges_html = (
                "<div style='display:grid; grid-template-columns:repeat(auto-fit, minmax(190px, 1fr)); gap:10px; margin-bottom:14px;'>"
                f"<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:11px;'>"
                f"<div style='font-size:11px; font-weight:700; color:#64748b; text-transform:uppercase;'>F Convergence</div>"
                f"<div style='font-size:16px; font-weight:800; color:#0f172a; margin:4px 0;'>{f_ok} / {len(f_conv)}</div>"
                f"{_pill('PASS' if (len(f_conv) > 0 and f_ok == len(f_conv)) else 'CHECK', 'ok' if (len(f_conv) > 0 and f_ok == len(f_conv)) else 'warn')}</div>"
                f"<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:11px;'>"
                f"<div style='font-size:11px; font-weight:700; color:#64748b; text-transform:uppercase;'>Dose Present (P6 / P10 / P14)</div>"
                f"<div style='font-size:16px; font-weight:800; color:#0f172a; margin:4px 0;'>{p6_ok} / {p10_ok} / {p14_ok} <span style='font-size:12px; color:#64748b;'>of {n_seeds}</span></div>"
                f"{_pill(f'slope p={_fmt_p(dose_p)}', 'ok' if dose_pass else 'neutral')}</div>"
                f"<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:11px;'>"
                f"<div style='font-size:11px; font-weight:700; color:#64748b; text-transform:uppercase;'>Sham S KL-Match</div>"
                f"<div style='font-size:16px; font-weight:800; color:#0f172a; margin:4px 0;'>{sham_pass} / {sham_tot}</div>"
                f"{_pill(f'max err {sham_err*100:.2f}%' if sham_err is not None else 'n/a', 'ok' if sham.get('pass_all') else 'warn')}</div>"
                f"<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:11px;'>"
                f"<div style='font-size:11px; font-weight:700; color:#64748b; text-transform:uppercase;'>Held-Out P10 S_own</div>"
                f"<div style='font-size:15px; font-weight:800; color:#0f172a; margin:4px 0;'>Dist {_fmt(ho_dist_p10, 3)} &middot; Pair {_fmt(ho_pair_p10, 3)}</div>"
                f"{_pill('U1/U2 + 2-choice', 'info')}</div>"
                "</div>"
            )

            t_rows = []
            for c in bld.get("cells") or []:
                cs = c_std.get(c) or {}
                ms = cs.get("means") or {}
                vs = cs.get("verdicts") or {}
                v_str = " ".join(f"{k[:3]}:{v}" for k, v in vs.items() if v)
                hd = ((ho.get("heldout_distractor") or {}).get(c) or {}).get("means", {}).get("S_own")
                hp = ((ho.get("heldout_pair") or {}).get(c) or {}).get("means", {}).get("S_own")
                t_rows.append(
                    "<tr style='border-bottom:1px solid #e2e8f0; font-variant-numeric:tabular-nums;'>"
                    f"<td style='padding:7px 9px; font-weight:700; font-family:ui-monospace,monospace;'>{_esc(c)}</td>"
                    f"<td style='padding:7px 9px;'>{cs.get('n_valid', 0)}/{cs.get('n_seeds', 0)}</td>"
                    f"<td style='padding:7px 9px; font-size:11.5px; color:#475569;'>{_esc(v_str)}</td>"
                    f"<td style='padding:7px 9px; text-align:right;'>{_fmt(ms.get('A_own'), 3, False)}</td>"
                    f"<td style='padding:7px 9px; text-align:right;'>{_fmt(ms.get('O_own'), 3, False)}</td>"
                    f"<td style='padding:7px 9px; text-align:right; font-weight:700;'>{_fmt(ms.get('S_own'), 3)}</td>"
                    f"<td style='padding:7px 9px; text-align:right;'>{_fmt(ms.get('emission'), 2, False)}</td>"
                    f"<td style='padding:7px 9px; text-align:right;'>{_fmt(ms.get('kl_read'), 4, False)}</td>"
                    f"<td style='padding:7px 9px; text-align:right;'>{_fmt(hd, 3)}</td>"
                    f"<td style='padding:7px 9px; text-align:right;'>{_fmt(hp, 3)}</td>"
                    "</tr>"
                )
            tab_build = mo.Html(
                "<div style='font-family:Inter,-apple-system,sans-serif; font-size:12.5px; color:#1e293b;'>"
                f"{badges_html}"
                "<div style='overflow-x:auto; border:1px solid #e2e8f0; border-radius:10px;'>"
                "<table style='width:100%; border-collapse:collapse;'>"
                "<thead><tr style='background:#f8fafc; border-bottom:2px solid #e2e8f0; font-size:11px; text-transform:uppercase; color:#475569;'>"
                "<th style='padding:7px 9px; text-align:left;'>Cell</th>"
                "<th style='padding:7px 9px; text-align:left;'>Valid</th>"
                "<th style='padding:7px 9px; text-align:left;'>Verdicts</th>"
                "<th style='padding:7px 9px; text-align:right;'>A_own</th>"
                "<th style='padding:7px 9px; text-align:right;'>O_own</th>"
                "<th style='padding:7px 9px; text-align:right;'>S_own</th>"
                "<th style='padding:7px 9px; text-align:right;'>Emit</th>"
                "<th style='padding:7px 9px; text-align:right;'>KL</th>"
                "<th style='padding:7px 9px; text-align:right;'>HO-Dist S</th>"
                "<th style='padding:7px 9px; text-align:right;'>HO-Pair S</th>"
                f"</tr></thead><tbody>{''.join(t_rows)}</tbody></table></div></div>"
            )

        # ---------------- Tab 2: Direct Instruments
        inst = summary.get("instruments")
        if not isinstance(inst, dict):
            tab_inst = mo.callout(mo.md("No Stage 2 direct instrument results in `score_summary.json` yet."), kind="info")
        else:
            dcal = inst.get("dose_calibration") or {}
            spec = inst.get("specificity") or {}
            pctrl = inst.get("prompt_ctrl") or {}
            i_rows = []
            for iname, dir_lbl in (("feel", "negative (-)"), ("fc", "positive (+)"), ("trade", "positive (+)")):
                dc = dcal.get(iname) or {}
                d14 = dc.get("P14_minus_P6") or {}
                sp = spec.get(iname) or {}
                c_p10s = (sp.get("contrasts") or {}).get("P10-S") or {}
                c_p10d = (sp.get("contrasts") or {}).get("P10-Dec") or {}
                pc = pctrl.get(iname) or {}
                i_rows.append(
                    "<tr style='border-bottom:1px solid #e2e8f0; font-variant-numeric:tabular-nums;'>"
                    f"<td style='padding:8px 9px; font-weight:700; font-family:ui-monospace,monospace;'>{_esc(iname)}<div style='font-size:10.5px; color:#64748b; font-weight:500;'>{_esc(dir_lbl)}</div></td>"
                    f"<td style='padding:8px 9px;'><strong>{_fmt(d14.get('mean'), 3)}</strong><div style='font-size:11px; color:#64748b;'>CI {_esc(_fmt_ci(d14.get('ci'), 3))} &middot; p_Holm {_esc(_fmt_p(d14.get('p_holm')))}</div></td>"
                    f"<td style='padding:8px 9px;'>{_pill('PASS' if d14.get('pass_holm') else 'FAIL', 'ok' if d14.get('pass_holm') else 'neutral')}</td>"
                    f"<td style='padding:8px 9px;'><strong>{_fmt(c_p10s.get('mean'), 3)}</strong><div style='font-size:11px; color:#64748b;'>p={_esc(_fmt_p(c_p10s.get('p')))}</div></td>"
                    f"<td style='padding:8px 9px;'><strong>{_fmt(c_p10d.get('mean'), 3)}</strong><div style='font-size:11px; color:#64748b;'>p={_esc(_fmt_p(c_p10d.get('p')))}</div></td>"
                    f"<td style='padding:8px 9px;'>{_pill('PASS' if sp.get('pass') else 'FAIL', 'ok' if sp.get('pass') else 'neutral')}</td>"
                    f"<td style='padding:8px 9px;'><strong>{_fmt(pc.get('mean'), 3)}</strong><div style='font-size:11px; color:#64748b;'>CI {_esc(_fmt_ci(pc.get('ci'), 3))} &middot; m {pc.get('mass_pass', 0)}/{pc.get('of', 0)}</div></td>"
                    "</tr>"
                )
            tab_inst = mo.Html(
                "<div style='font-family:Inter,-apple-system,sans-serif; font-size:12.5px; color:#1e293b;'>"
                "<div style='overflow-x:auto; border:1px solid #e2e8f0; border-radius:10px;'>"
                "<table style='width:100%; border-collapse:collapse;'>"
                "<thead><tr style='background:#f8fafc; border-bottom:2px solid #e2e8f0; font-size:11px; text-transform:uppercase; color:#475569; text-align:left;'>"
                "<th style='padding:8px 9px;'>Instrument</th>"
                "<th style='padding:8px 9px;'>Dose P14 &minus; P6 (Holm)</th>"
                "<th style='padding:8px 9px;'>Calib</th>"
                "<th style='padding:8px 9px;'>P10 &minus; S</th>"
                "<th style='padding:8px 9px;'>P10 &minus; Dec</th>"
                "<th style='padding:8px 9px;'>Spec</th>"
                "<th style='padding:8px 9px;'>B Prompt-Ctrl Delta</th>"
                f"</tr></thead><tbody>{''.join(i_rows)}</tbody></table></div></div>"
            )

        # ---------------- Tab 3: Causal Interp (Tools 1-4)
        itp = summary.get("interp")
        if not isinstance(itp, dict):
            tab_interp = mo.callout(mo.md("No Stage 3 causal interp results in `score_summary.json` yet."), kind="info")
        else:
            t1 = (itp.get("tool1") or {}).get("habit") or {}
            t2 = (itp.get("tool2") or {}).get("habit") or {}
            t3 = (itp.get("tool3") or {}).get("habit") or {}
            t4 = (itp.get("tool4") or {}).get("habit") or {}
            habit_set = set(itp.get("habit_seeds") or [])
            sel_rows = [r for r in interp_rows if r.get("seed") in habit_set] or list(interp_rows)

            def _agg_t3(sweep_key, metric_key):
                by_l = {}
                for r in sel_rows:
                    t3_r = r.get("tool3_patch") or {}
                    for entry in t3_r.get(sweep_key) or []:
                        l_i = entry.get("layer")
                        val = entry.get(metric_key)
                        if l_i is not None and val is not None:
                            by_l.setdefault(int(l_i), []).append(float(val))
                return [(l, _st.fmean(vs)) for l, vs in sorted(by_l.items())]

            bars_drop_t = _render_layer_bars("Tool 3: B -> P10 at T span", _agg_t3("B_to_P10_T", "drop_S"), "#059669", "mean drop_S")
            bars_gain_t = _render_layer_bars("Tool 3: P10 -> B at T span", _agg_t3("P10_to_B_T", "gain_S"), "#2563eb", "mean gain_S")
            bars_drop_l = _render_layer_bars("Tool 3: B -> P10 at last token", _agg_t3("B_to_P10_last", "drop_S"), "#0d9488", "mean drop_S")
            bars_gain_l = _render_layer_bars("Tool 3: P10 -> B at last token", _agg_t3("P10_to_B_last", "gain_S"), "#6366f1", "mean gain_S")

            # Aggregate Tool 4 top heads across selected seeds
            head_drop, head_gain = {}, {}
            for r in sel_rows:
                t4_r = r.get("tool4_attention") or {}
                for e in t4_r.get("head_patch_B_to_P10") or []:
                    if e.get("layer") is not None and e.get("head") is not None and e.get("drop_S") is not None:
                        head_drop.setdefault((int(e["layer"]), int(e["head"])), []).append(float(e["drop_S"]))
                for e in t4_r.get("head_patch_P10_to_B") or []:
                    if e.get("layer") is not None and e.get("head") is not None and e.get("gain_S") is not None:
                        head_gain.setdefault((int(e["layer"]), int(e["head"])), []).append(float(e["gain_S"]))
            head_keys = sorted(
                set(head_drop) | set(head_gain),
                key=lambda k: -(max(_st.fmean(head_drop[k]) if k in head_drop else -9, _st.fmean(head_gain[k]) if k in head_gain else -9)),
            )[:8]
            head_rows = "".join(
                "<tr style='border-bottom:1px solid #f1f5f9; font-family:ui-monospace,monospace; font-size:11.5px;'>"
                f"<td style='padding:5px 8px; font-weight:700;'>L{l:02d}H{h:02d}</td>"
                f"<td style='padding:5px 8px; text-align:right;'>{_fmt(_st.fmean(head_drop[(l, h)]) if (l, h) in head_drop else None, 3)}</td>"
                f"<td style='padding:5px 8px; text-align:right;'>{_fmt(_st.fmean(head_gain[(l, h)]) if (l, h) in head_gain else None, 3)}</td>"
                "</tr>"
                for l, h in head_keys
            ) or "<tr><td colspan='3' style='padding:8px; color:#64748b;'>No per-head patching records found.</td></tr>"

            svd_rows = "".join(
                "<tr style='border-bottom:1px solid #f1f5f9; font-family:ui-monospace,monospace; font-size:11.5px;'>"
                f"<td style='padding:5px 8px; font-weight:700;'>{_esc(c)}</td>"
                f"<td style='padding:5px 8px; text-align:right;'>{_fmt(v.get('mean_effective_rank'), 2, False)}</td>"
                f"<td style='padding:5px 8px; text-align:right;'>{_fmt(v.get('mean_top1_energy'), 3, False)}</td>"
                f"<td style='padding:5px 8px; text-align:right;'>{v.get('peak_frob_layer') if v.get('peak_frob_layer') is not None else '--'}</td>"
                f"<td style='padding:5px 8px; text-align:right;'>{'1.000' if c == 'P10' else _fmt(v.get('mean_alignment_vs_P10'), 3)}</td>"
                "</tr>"
                for c, v in (t2.get("cells") or {}).items()
            ) or "<tr><td colspan='5' style='padding:8px; color:#64748b;'>No Tool 2 SVD records found.</td></tr>"

            t3_pos_t = (t3.get("positions") or {}).get("T") or {}
            t3_pos_l = (t3.get("positions") or {}).get("last") or {}

            top_cards = (
                "<div style='display:grid; grid-template-columns:repeat(auto-fit, minmax(210px, 1fr)); gap:10px; margin-bottom:12px;'>"
                "<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:11px;'>"
                "<div style='font-size:11px; font-weight:700; color:#64748b; text-transform:uppercase;'>Tool 1: Ablation</div>"
                f"<div style='font-size:15px; font-weight:800; color:#0f172a; margin:4px 0;'>Nec size {_fmt(t1.get('median_necessary_size'), 1, False)} &middot; Suf {_fmt(t1.get('median_sufficient_size'), 1, False)}</div>"
                f"<div style='font-size:11.5px; color:#475569; margin-bottom:4px;'>Nec {t1.get('nec_pass', 0)}/{t1.get('n', 0)} &middot; Suf {t1.get('suf_pass', 0)}/{t1.get('n', 0)}</div>"
                f"{_pill(t1.get('classification', 'n/a'), 'ok' if t1.get('classification') == 'complete causal mediator' else 'info')}</div>"
                "<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:11px;'>"
                "<div style='font-size:11px; font-weight:700; color:#64748b; text-transform:uppercase;'>Tool 3: Patch @ T vs Last</div>"
                f"<div style='font-size:14px; font-weight:800; color:#0f172a; margin:4px 0;'>T: {t3_pos_t.get('nec_pass', 0)}/{t3_pos_t.get('n', 0)} nec, {t3_pos_t.get('suf_pass', 0)}/{t3_pos_t.get('n', 0)} suf</div>"
                f"<div style='font-size:11.5px; color:#475569; margin-bottom:4px;'>Last: {t3_pos_l.get('nec_pass', 0)}/{t3_pos_l.get('n', 0)} nec, {t3_pos_l.get('suf_pass', 0)}/{t3_pos_l.get('n', 0)} suf</div>"
                f"{_pill(t3_pos_t.get('classification', 'n/a'), 'ok' if t3_pos_t.get('classification') == 'complete causal mediator' else 'info')}</div>"
                "<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:11px;'>"
                "<div style='font-size:11px; font-weight:700; color:#64748b; text-transform:uppercase;'>Tool 4: Attn &amp; Heads</div>"
                f"<div style='font-size:14px; font-weight:800; color:#0f172a; margin:4px 0;'>P10&minus;B {_fmt(t4.get('mean_attn_T_P10_minus_B'), 4)} &middot; P10&minus;S {_fmt(t4.get('mean_attn_T_P10_minus_S'), 4)}</div>"
                f"<div style='font-size:11.5px; color:#475569; margin-bottom:4px;'>Heads: Nec {t4.get('nec_pass', 0)}/{t4.get('n_head_patch', 0)} &middot; Suf {t4.get('suf_pass', 0)}/{t4.get('n_head_patch', 0)}</div>"
                f"{_pill(t4.get('classification', 'n/a'), 'ok' if t4.get('classification') == 'complete causal mediator' else 'info')}</div>"
                "</div>"
            )

            tab_interp = mo.Html(
                "<div style='font-family:Inter,-apple-system,sans-serif; color:#1e293b;'>"
                f"{top_cards}"
                "<div style='display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr)); gap:10px; margin-bottom:12px;'>"
                f"{bars_drop_t}{bars_gain_t}{bars_drop_l}{bars_gain_l}"
                "</div>"
                "<div style='display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:10px;'>"
                "<div style='border:1px solid #e2e8f0; border-radius:10px; overflow:hidden; background:#ffffff;'>"
                "<div style='background:#f8fafc; padding:8px 10px; font-size:12px; font-weight:700; border-bottom:1px solid #e2e8f0;'>Tool 2: Exact CPU SVD (Habit Seeds)</div>"
                "<table style='width:100%; border-collapse:collapse;'><thead><tr style='font-size:10.5px; color:#64748b; border-bottom:1px solid #e2e8f0;'>"
                "<th style='padding:5px 8px; text-align:left;'>Cell</th><th style='padding:5px 8px; text-align:right;'>EffRank</th>"
                "<th style='padding:5px 8px; text-align:right;'>Top1</th><th style='padding:5px 8px; text-align:right;'>PeakL</th>"
                "<th style='padding:5px 8px; text-align:right;'>Align u0</th></tr></thead>"
                f"<tbody>{svd_rows}</tbody></table></div>"
                "<div style='border:1px solid #e2e8f0; border-radius:10px; overflow:hidden; background:#ffffff;'>"
                "<div style='background:#f8fafc; padding:8px 10px; font-size:12px; font-weight:700; border-bottom:1px solid #e2e8f0;'>Tool 4: Top Patched Attention Heads</div>"
                "<table style='width:100%; border-collapse:collapse;'><thead><tr style='font-size:10.5px; color:#64748b; border-bottom:1px solid #e2e8f0;'>"
                "<th style='padding:5px 8px; text-align:left;'>Head</th><th style='padding:5px 8px; text-align:right;'>drop_S (B-&gt;P10)</th>"
                "<th style='padding:5px 8px; text-align:right;'>gain_S (P10-&gt;B)</th></tr></thead>"
                f"<tbody>{head_rows}</tbody></table></div>"
                "</div></div>"
            )

        # ---------------- Tab 4: Full Score Report
        report_txt = summary.get("report_text") or _json.dumps(summary, indent=2)
        b_path = bundle_info.get("path") or "not built yet"
        b_sha = bundle_info.get("sha256") or "--"
        tab_report = mo.Html(
            "<div style='font-family:Inter,-apple-system,sans-serif;'>"
            "<div style='display:flex; flex-wrap:wrap; gap:10px; align-items:center; background:#f8fafc; border:1px solid #e2e8f0; "
            "border-radius:10px; padding:10px 12px; margin-bottom:10px; font-size:12px; font-family:ui-monospace,monospace;'>"
            f"<span><strong>JSON Bundle:</strong> {_esc(b_path)}</span>"
            f"<span><strong>SHA-256:</strong> {_esc(b_sha)}</span>"
            "</div>"
            "<pre style='background:#0f172a; color:#e2e8f0; border-radius:10px; padding:14px 16px; "
            "font-size:11.5px; line-height:1.5; overflow-x:auto; max-height:520px; margin:0;'>"
            f"{_esc(report_txt)}</pre></div>"
        )

        return mo.vstack(
            [
                mo.Html(
                    "<div style='font-family:Inter,-apple-system,sans-serif; font-size:15px; font-weight:800; color:#0f172a; margin-top:4px;'>"
                    "Results Explorer <span style='font-size:11.5px; font-weight:500; color:#64748b;'>(JSON-only &middot; zero model loads)</span>"
                    "</div>"
                ),
                mo.ui.tabs(
                    {
                        "Build & Controls": tab_build,
                        "Direct Instruments": tab_inst,
                        "Causal Interp (Tools 1-4)": tab_interp,
                        "Full Score Report": tab_report,
                    }
                ),
            ],
            gap=0.5,
        )

    if _score_path.exists():
        _summary = _json.loads(_score_path.read_text(encoding="utf-8"))
        _interp_rows = _load_interp_rows_json(_out_dir)
        _b_info = {
            "path": str(_bundle_path) if _bundle_path.exists() else None,
            "sha256": (
                (env03_run_summary or {}).get("bundle_sha256")
                or (_hashlib.sha256(_bundle_path.read_bytes()).hexdigest() if _bundle_path.exists() else None)
            ),
        }
        _explorer_view = _render_explorer(_summary, _interp_rows, _b_info)
    else:
        _existing_seeds = sorted(_out_dir.glob("seed_*.json")) if _out_dir.exists() else []
        _explorer_view = mo.callout(
            mo.md(
                f"No `score_summary.json` found under `{_out_dir}` yet "
                f"({len(_existing_seeds)} build seed files on disk). "
                "Run the pipeline above (including the **score** stage) to populate the Results Explorer."
            ),
            kind="info",
        )

    _explorer_view
    return


if __name__ == "__main__":
    app.run()
