from __future__ import annotations

import json
from html import escape
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = ["#54e1da", "#ad94ff", "#70afff", "#eea5df", "#ffb020", "#ff4d4d"]

_dark = pio.templates["plotly_dark"]
_dark.layout.colorway = ["#54e1da", "#ad94ff", "#70afff", "#eea5df", "#ffb020", "#ff4d4d"]
_dark.layout.paper_bgcolor = "rgba(0,0,0,0)"
_dark.layout.plot_bgcolor = "rgba(14,27,50,0.55)"
_dark.layout.font = dict(color="#e8e8e8", family="Inter, sans-serif")
_dark.layout.title.font = dict(color="#ffffff", family="Space Grotesk, sans-serif", size=18)
_dark.layout.xaxis.gridcolor = "rgba(255,255,255,0.07)"
_dark.layout.yaxis.gridcolor = "rgba(255,255,255,0.07)"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
RESULTS = PROJECT_ROOT / "results"
FINAL = RESULTS / "final_analysis"
DASH_RESULTS = RESULTS / "dashboard_experiments"
MODELS = PROJECT_ROOT / "models"
PROCESSED = PROJECT_ROOT / "data" / "processed"
CLIENTS = PROJECT_ROOT / "data" / "clients"
DASH_RESULTS.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="ACC Research Lab",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="expanded",
)

import lab

st.markdown("<style>" + Path(__file__).with_name("lab.css").read_text() + "</style>", unsafe_allow_html=True)

# ---------------------------------------------------------------
# Icon token library — small inline-SVG line glyphs used in place
# of plain emoji for a more designed, consistent HUD look.
# ---------------------------------------------------------------
_ICONS = {
    "home": '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 11.5 12 4l9 7.5"/><path d="M5.5 10v9a1 1 0 0 0 1 1H9a1 1 0 0 0 1-1v-4h4v4a1 1 0 0 0 1 1h2.5a1 1 0 0 0 1-1v-9"/></svg>',
    "car": '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 16V11l2-5h12l2 5v5"/><path d="M4 16h16"/><circle cx="7.5" cy="16.5" r="1.6"/><circle cx="16.5" cy="16.5" r="1.6"/></svg>',
    "map": '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 4 4 6v14l5-2 6 2 5-2V4l-5 2-6-2Z"/><path d="M9 4v14M15 6v14"/></svg>',
    "flask": '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 3h6M10 3v6l-5.5 9a1.5 1.5 0 0 0 1.3 2.2h12.4a1.5 1.5 0 0 0 1.3-2.2L14 9V3"/><path d="M7.5 14.5h9"/></svg>',
    "brain": '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 4a3 3 0 0 0-3 3 3 3 0 0 0-1 5.8A3 3 0 0 0 8 17h1V4Z"/><path d="M15 4a3 3 0 0 1 3 3 3 3 0 0 1 1 5.8A3 3 0 0 1 16 17h-1V4Z"/></svg>',
    "handshake": '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="m2 12 4-4 4 2 3-2 4 3 5-3"/><path d="M9 10 5 14l3 3 4-4"/><path d="M15 11l4 4-3 3-4-4"/></svg>',
    "folder": '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6a1 1 0 0 1 1-1h5l2 2h9a1 1 0 0 1 1 1v11a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1Z"/></svg>',
    "globe": '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a15 15 0 0 1 0 18M12 3a15 15 0 0 0 0 18"/></svg>',
    "beaker": '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M5 3h14M7 3v6l-4 9a2 2 0 0 0 2 3h14a2 2 0 0 0 2-3l-4-9V3"/></svg>',
    "chart": '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20V10M11 20V4M18 20v-7"/><path d="M2 20h20"/></svg>',
    "gauge": '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="13" r="8"/><path d="M12 13 16 9M12 5v1M6 13H5M19 13h-1"/></svg>',
    "book": '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 5a2 2 0 0 1 2-2h5v18H6a2 2 0 0 0-2 2Z"/><path d="M20 5a2 2 0 0 0-2-2h-5v18h5a2 2 0 0 1 2 2Z"/></svg>',
    "shield": '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3 4 6v6c0 4.5 3.2 7.7 8 9 4.8-1.3 8-4.5 8-9V6Z"/><path d="m9 12 2 2 4-4"/></svg>',
    "lock": '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="11" width="14" height="9" rx="1.5"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>',
    "bolt": '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M13 2 4 14h6l-1 8 9-12h-6z"/></svg>',
    "cloud": '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M7 18a4 4 0 1 1 .7-7.94A5.5 5.5 0 0 1 18 12.5 3.5 3.5 0 0 1 17.5 18Z"/></svg>',
    "chip": '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="7" y="7" width="10" height="10" rx="1"/><path d="M9 3v3M12 3v3M15 3v3M9 18v3M12 18v3M15 18v3M3 9h3M3 12h3M3 15h3M18 9h3M18 12h3M18 15h3"/></svg>',
}


def icon(name: str, size: int = 20) -> str:
    return _ICONS.get(name, _ICONS["bolt"]).replace('<svg ', f'<svg style="width:{size}px;height:{size}px" ', 1)


def page_header(title: str, subtitle: str = "", icon_name: str = "bolt", kicker: str = "") -> None:
    st.markdown(
        f"""
        <div class="acc-page-header">
          <div class="acc-icon-token">{icon(icon_name, 22)}</div>
          <div class="txt">
            {f'<div class="kicker">{escape(kicker)}</div>' if kicker else ""}
            <h2>{escape(title)}</h2>
            {f'<div class="sub">{escape(subtitle)}</div>' if subtitle else ""}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sticker_row(items: list[tuple[str, str]]) -> None:
    """items: list of (label, tone) where tone in red/orange/green/amber."""
    chips = "".join(
        f'<span class="acc-sticker {tone}"><span class="dot"></span>{escape(label)}</span>'
        for label, tone in items
    )
    st.markdown(f'<div class="acc-sticker-row">{chips}</div>', unsafe_allow_html=True)


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def load_csv(path: Path):
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def clear_cache():
    try:
        st.cache_data.clear()
    except Exception:
        pass


def safe_name(value: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in value.strip())
    return cleaned[:80] or "dashboard_experiment"


def _process_log_html(lines: list[str]) -> str:
    """Render subprocess output as a dashboard-style activity feed."""
    if not lines:
        return '<div class="acc-process-empty">Waiting for activity from the process…</div>'

    rendered = []
    for raw in lines[-80:]:
        text_line = escape(raw) if raw else "&nbsp;"
        low = raw.lower()
        if any(word in low for word in ("error", "failed", "exception", "traceback")):
            kind = "error"
        elif any(word in low for word in ("warning", "warn")):
            kind = "warn"
        elif any(word in low for word in ("success", "completed", "done", "✓")):
            kind = "success"
        else:
            kind = ""
        rendered.append(
            f'<div class="acc-log-line {kind}"><span class="acc-log-dot"></span>'
            f'<span>{text_line}</span></div>'
        )
    return "".join(rendered)


def _render_process_panel(
    placeholder,
    title: str,
    status: str,
    lines: list[str],
    elapsed: float | None = None,
    exit_code: int | None = None,
):
    """Keep process feedback visually consistent with the ACC dashboard."""
    is_live = status == "RUNNING"
    is_done = status == "COMPLETED"
    is_fail = status in {"FAILED", "ERROR"}

    status_class = "acc-process-live" if is_live else ("done" if is_done else "fail")
    icon = "⚡" if is_live else ("✓" if is_done else "!")
    subtitle = (
        "Executing project operation and collecting live activity"
        if is_live
        else "Process activity and execution summary"
    )

    elapsed_text = f"{elapsed:.1f}s" if elapsed is not None else "—"
    exit_text = str(exit_code) if exit_code is not None else "—"
    log_html = _process_log_html(lines)

    result_html = ""
    if is_done:
        result_html = (
            '<div class="acc-process-result">'
            '<span>✓</span><span><strong>Completed successfully.</strong> '
            f'Execution time: {elapsed_text}</span></div>'
        )
    elif is_fail:
        result_html = (
            '<div class="acc-process-result fail">'
            '<span>!</span><span><strong>Process failed.</strong> '
            f'Exit code: {exit_text} · Execution time: {elapsed_text}</span></div>'
        )

    html = f"""
    <div class="acc-process-panel">
      <div class="acc-process-top">
        <div class="acc-process-heading">
          <div class="acc-process-icon">{icon}</div>
          <div>
            <div class="acc-process-title">{escape(title)}</div>
            <div class="acc-process-subtitle">{subtitle}</div>
          </div>
        </div>
        <div class="acc-process-status {status_class}">
          <span class="acc-process-dot"></span>{escape(status)}
        </div>
      </div>
      <div class="acc-process-meta">
        <span>⏱ {elapsed_text}</span>
        <span>Live activity</span>
        {f'<span>↪ Exit {exit_text}</span>' if exit_code is not None else ''}
      </div>
      <div class="acc-process-log">{log_html}</div>
      {result_html}
    </div>
    """
    placeholder.markdown(html, unsafe_allow_html=True)


def run_process(args: list[str], title: str, env_extra: dict[str, str] | None = None):
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if "--clients" in args and title.startswith("Federated training"):
        run = lab.Training(int(args[args.index("--clients")+1]))
        canvas = st.empty()
        def render(status=None):
            canvas.markdown(lab.network(run, status, motion), unsafe_allow_html=True)
        render()
    else:
        run = None
    env["ACC_PROJECT_ROOT"] = str(PROJECT_ROOT)
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    if env_extra:
        env.update(env_extra)

    lines = []
    started = time.perf_counter()
    panel = st.empty()
    _render_process_panel(panel, title, "RUNNING", lines)

    try:
        proc = subprocess.Popen(
            [str(PYTHON), *args],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None

        for line in iter(proc.stdout.readline, ""):
            if line:
                lines.append(line.rstrip())
                if run and run.update(line):
                    render()
                _render_process_panel(
                    panel,
                    title,
                    "RUNNING",
                    lines,
                    time.perf_counter() - started,
                )

        proc.wait()
        if run:
            render("Failed" if proc.returncode else "Completed")
    except Exception as exc:
        if run:
            render("Failed")
        lines.append(f"ERROR: {exc}")
        elapsed = time.perf_counter() - started
        _render_process_panel(panel, title, "ERROR", lines, elapsed)
        return False, "\n".join(lines)

    output = "\n".join(lines)
    elapsed = time.perf_counter() - started

    if proc.returncode == 0:
        _render_process_panel(panel, title, "COMPLETED", lines, elapsed, proc.returncode)
        return True, output

    _render_process_panel(panel, title, "FAILED", lines, elapsed, proc.returncode)
    return False, output


def final_data():
    return {
        "master": load_csv(FINAL / "master_results.csv"),
        "convergence": load_csv(FINAL / "federated_convergence.csv"),
        "cloud": load_csv(FINAL / "cloud_scenario_summary.csv"),
        "network": load_csv(FINAL / "network_results.csv"),
        "privacy": load_csv(FINAL / "privacy_utility.csv"),
        "communication": load_json(FINAL / "communication_summary.json", {}),
        "summary": load_json(FINAL / "analysis_summary.json", {}),
    }


def master_metric(df: pd.DataFrame, experiment: str, metric: str):
    if df.empty or "Experiment" not in df.columns or metric not in df.columns:
        return None
    rows = df[df["Experiment"] == experiment]
    if rows.empty:
        return None
    try:
        return float(rows.iloc[0][metric])
    except Exception:
        return None


def card(title: str, description: str, accent: str = "#54e1da", icon_name: str | None = None):
    icon_html = (
        f'<div class="acc-card-icon" style="--accent:{accent}">{icon(icon_name, 20)}</div>' if icon_name else ""
    )
    st.markdown(
        f'<div class="acc-card acc-cut" style="border-top:3px solid {accent};">{icon_html}<h4>{title}</h4><p>{description}</p></div>',
        unsafe_allow_html=True,
    )


data = final_data()
master = data["master"]
central_r2 = master_metric(master, "Centralized DNN", "R2")
fed_r2 = master_metric(master, "FedAvg", "R2")
secure_r2 = master_metric(master, "Secure FedAvg", "R2")

PAGES = ["Research lab", "ACC scenario lab", "Architecture", "Research scope", "Centralized training", "Federated training", "Data & clients", "Network & cloud", "Analysis & tests", "Results explorer", "Model comparison", "User manual"]
ICONS = ["hub","directions_car","schema","science","neurology","device_hub","database","cloud","biotech","folder_open","monitoring","menu_book"]

def navigate(index):
    st.session_state.screen = index

screen = st.session_state.setdefault("screen", 0)
page = PAGES[screen]
with st.sidebar:
    st.markdown('<div class="brand"><b>ACC</b> Research Lab</div>', unsafe_allow_html=True)
    for i, name in enumerate(PAGES):
        if i in (0,4,8):
            group = {0:"Explore",4:"Experiments",8:"Evaluation"}[i]
            st.markdown(f'<div class="section">{group}</div>', unsafe_allow_html=True)
        st.button(name, key=f"nav{i}", icon=f":material/{ICONS[i]}:", type="primary" if screen==i else "secondary",
                  width="stretch", on_click=navigate, args=(i,))
    st.divider()
    motion = st.toggle("Animate diagrams", True, key="motion")

if screen == 0:
    page_header("Federated learning laboratory", "Adaptive cruise control · One-second vehicle gap prediction", "brain", "Connected vehicle research")
    graph, actions = st.columns([2.3,1])
    with graph:
        st.markdown(lab.network(motion=motion), unsafe_allow_html=True)
    with actions:
        st.markdown("### Experiment desk")
        st.caption("Explore a prediction or start a training run to track individual clients and global accuracy.")
        for i, label in [(5,"Configure training"),(1,"Predict a gap"),(10,"Compare models")]:
            st.button(label, icon=f":material/{ICONS[i]}:", width="stretch", type="primary" if i==5 else "secondary", on_click=navigate, args=(i,))
        report = load_json(PROCESSED / "acc_dataset_validation.json", {}) or {}
        if report.get("rows"):
            st.caption(f"{report['rows']:,} observations · I-24 dataset")
    st.markdown("### Historical results")
    if not master.empty:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Centralized R²", f"{central_r2:.4f}" if central_r2 is not None else "—")
        c2.metric("FedAvg R²", f"{fed_r2:.4f}" if fed_r2 is not None else "—")
        c3.metric("Secure FedAvg R²", f"{secure_r2:.4f}" if secure_r2 is not None else "—")
        c4.metric("Configurations", str(len(master)))

    st.markdown("### One-click operations")
    a, b, c = st.columns(3)
    with a:
        if st.button("Validate ACC dataset", width="stretch"):
            ok, _ = run_process(["-m", "src.data_pipeline.validate_acc_dataset"], "Dataset validation")
            if ok: clear_cache()
        if st.button("Regenerate simulated clients", width="stretch"):
            st.session_state["client_controls"] = True
    with b:
        if st.button("Rebuild master analysis", width="stretch"):
            ok, _ = run_process(["-m", "src.analysis.master_experiment_analysis"], "Master analysis")
            if ok: clear_cache()
        if st.button("Run network simulation", width="stretch"):
            ok, _ = run_process(["-m", "src.network.run_network_experiment"], "Network simulation")
            if ok: clear_cache()
    with c:
        if st.button("Run cloud simulation", width="stretch"):
            ok, _ = run_process(["-m", "src.cloud.run_cloud_experiment"], "Cloud simulation")
            if ok: clear_cache()
        if st.button("Test secure aggregation", width="stretch"):
            ok, _ = run_process(["-m", "src.security.run_secure_aggregation_experiment"], "Secure aggregation test")
            if ok: clear_cache()

    if st.session_state.get("client_controls"):
        st.markdown("### Client partition controls")
        n = st.slider("Number of simulated clients", 2, 10, 10, key="cc_n")
        force = st.checkbox("Replace existing client partition", key="cc_force")
        if st.button("Generate partitions now", width="stretch"):
            args = [str(PROJECT_ROOT / "src" / "modeling" / "create_vehicle_clients.py"), "--clients", str(n)]
            if force: args.append("--force")
            ok, _ = run_process(args, "Client partition generation")
            if ok:
                st.session_state["client_controls"] = False
                clear_cache()

    st.markdown("### Project health")
    checks = [
        ("ACC-ready dataset", PROCESSED / "acc_ready_dataset.csv"),
        ("Centralized DNN", MODELS / "acc_dnn.keras"),
        ("Feature scaler", MODELS / "acc_feature_scaler.joblib"),
        ("Client 01", CLIENTS / "client_01" / "train.csv"),
        ("Final analysis", FINAL / "master_results.csv"),
        ("Dashboard", PROJECT_ROOT / "dashboard" / "app.py"),
    ]
    health = pd.DataFrame([
        {"Component": name, "Status": "READY" if path.exists() else "MISSING", "Path": str(path)}
        for name, path in checks
    ])
    st.dataframe(health, width="stretch", hide_index=True)

    st.markdown("### Research workflow")
    st.markdown(
        """
        <div class="acc-flow">
          <div class="acc-flow-step"><div class="num">01</div><div class="title">Validate</div><div class="desc">Check data and artifacts.</div></div><div class="acc-arrow">→</div>
          <div class="acc-flow-step"><div class="num">02</div><div class="title">Train</div><div class="desc">Centralized or federated learning.</div></div><div class="acc-arrow">→</div>
          <div class="acc-flow-step"><div class="num">03</div><div class="title">Secure</div><div class="desc">Masking and privacy experiments.</div></div><div class="acc-arrow">→</div>
          <div class="acc-flow-step"><div class="num">04</div><div class="title">Simulate</div><div class="desc">Network and cloud conditions.</div></div><div class="acc-arrow">→</div>
          <div class="acc-flow-step"><div class="num">05</div><div class="title">Analyze</div><div class="desc">Reproducible evidence.</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


elif page == "ACC scenario lab":
    page_header("ACC Scenario Lab", "Pick a driving condition or roll your own, then watch the trained model react in real time.", "car", "02 // Inference")
    st.markdown(
        """
        <div class="acc-callout"><strong>Inference / what-if lab:</strong> values are passed to the already-trained
        centralized ACC DNN. A manually entered condition is not treated as a new training dataset.</div>
        """,
        unsafe_allow_html=True,
    )

    features = ["Velocity", "Acceleration", "SpaceGap", "L_Approach", "R_Approach", "L_Adjacent", "R_Adjacent"]
    presets = {
        "Stop / slow traffic": [5.0, -0.5, 8.0, 0.0, 0.0, 1.0, 1.0],
        "Urban following": [30.0, 0.2, 15.0, 0.0, 0.0, 1.0, 1.0],
        "Highway following": [90.0, 0.1, 30.0, 0.0, 0.0, 1.0, 1.0],
        "Closing gap": [65.0, -1.0, 12.0, 1.0, 0.0, 0.0, 1.0],
        "Custom condition": [50.0, 0.0, 20.0, 0.0, 0.0, 1.0, 1.0],
    }
    preset = st.selectbox("Choose a driving condition", list(presets))
    d = presets[preset]

    with st.form("scenario_form"):
        st.markdown("### Vehicle state parameters")
        c1, c2, c3 = st.columns(3)
        with c1:
            velocity = st.number_input("Velocity", -100.0, 200.0, d[0], 1.0)
            acceleration = st.number_input("Acceleration", -20.0, 20.0, d[1], 0.1)
            space_gap = st.number_input("SpaceGap", 0.0, 200.0, d[2], 1.0)
        with c2:
            l_approach = st.number_input("L_Approach", -100.0, 100.0, d[3], 0.5)
            r_approach = st.number_input("R_Approach", -100.0, 100.0, d[4], 0.5)
        with c3:
            l_adjacent = st.number_input("L_Adjacent", -100.0, 100.0, d[5], 1.0)
            r_adjacent = st.number_input("R_Adjacent", -100.0, 100.0, d[6], 1.0)
        predict = st.form_submit_button("Predict future space gap", width="stretch")

    if predict:
        model_path = MODELS / "acc_dnn.keras"
        scaler_path = MODELS / "acc_feature_scaler.joblib"
        if not model_path.exists():
            st.error(f"Model not found: {model_path}")
        elif not scaler_path.exists():
            st.error(f"Scaler not found: {scaler_path}")
        else:
            try:
                import numpy as np
                import joblib
                import tensorflow as tf
                row = pd.DataFrame([[velocity, acceleration, space_gap, l_approach, r_approach, l_adjacent, r_adjacent]], columns=features)
                with st.spinner("Running inference through the trained ACC DNN..."):
                    scaler = joblib.load(scaler_path)
                    model = tf.keras.models.load_model(model_path, compile=False)
                    prediction = float(np.asarray(model.predict(scaler.transform(row.to_numpy()), verbose=0)).reshape(-1)[0])
                st.session_state["scenario_row"] = row
                st.session_state["scenario_prediction"] = prediction
            except Exception as exc:
                st.exception(exc)

    if "scenario_prediction" in st.session_state:
        row = st.session_state["scenario_row"]
        velocity, acceleration, space_gap, l_approach, r_approach, l_adjacent, r_adjacent = row.iloc[0]
        prediction = float(st.session_state["scenario_prediction"])
        st.markdown("### Model response")
        st.markdown(lab.road(float(row.iloc[0]["SpaceGap"]), prediction, motion), unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted future SpaceGap", f"{prediction:.3f}")
        c2.metric("Current SpaceGap", f"{float(row.iloc[0]['SpaceGap']):.3f}")
        c3.metric("Change", f"{prediction - float(row.iloc[0]['SpaceGap']):+.3f}")
        st.markdown(
            """
            <div class="acc-callout acc-good"><strong>Interpretation:</strong> the model estimates the future
            space-gap value approximately 1 second after the current condition, matching the project target.</div>
            """,
            unsafe_allow_html=True,
        )
        fdf = row.T.reset_index(); fdf.columns = ["Feature", "Value"]
        fig = px.bar(fdf, x="Feature", y="Value", title="Selected ACC condition")
        fig.update_layout(template="plotly_dark", height=400)
        st.plotly_chart(fig, theme=None, width="stretch")
        st.markdown("### Condition → DNN → prediction")
        st.markdown(
            f"""
            <div class="acc-flow">
              <div class="acc-flow-step"><div class="num">INPUT</div><div class="title">Current vehicle state</div><div class="desc">Velocity {velocity:.1f}<br>Acceleration {acceleration:.2f}<br>SpaceGap {space_gap:.1f}</div></div><div class="acc-arrow">→</div>
              <div class="acc-flow-step"><div class="num">MODEL</div><div class="title">Trained ACC DNN</div><div class="desc">128 → 64 → 32 → 1<br>ReLU + dropout + linear output</div></div><div class="acc-arrow">→</div>
              <div class="acc-flow-step"><div class="num">OUTPUT</div><div class="title">Future SpaceGap</div><div class="desc">≈ 1 second ahead<br><strong>{prediction:.3f}</strong></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("### Sensitivity explorer")
        st.caption("Vary current SpaceGap while holding the other selected parameters constant. This visualizes model response, not causality.")
        try:
            import joblib
            import tensorflow as tf
            model = tf.keras.models.load_model(MODELS / "acc_dnn.keras", compile=False)
            scaler = joblib.load(MODELS / "acc_feature_scaler.joblib")
            gaps = list(range(max(1, int(space_gap) - 10), min(201, int(space_gap) + 11), 2))
            sdf = pd.DataFrame([
                [velocity, acceleration, g, l_approach, r_approach, l_adjacent, r_adjacent]
                for g in gaps
            ], columns=features)
            sdf["PredictedFutureSpaceGap"] = model.predict(scaler.transform(sdf.to_numpy()), verbose=0).reshape(-1)
            fig = px.line(sdf, x="SpaceGap", y="PredictedFutureSpaceGap", markers=True, title="Predicted future SpaceGap vs current SpaceGap")
            fig.update_layout(template="plotly_dark", height=430)
            st.plotly_chart(fig, theme=None, width="stretch")
        except Exception as exc:
            st.info(f"Sensitivity visualization unavailable: {exc}")


elif page == "Architecture":
    page_header("How This Project Works", "The whole pipeline, mapped out so it actually makes sense.", "map", "03 // Architecture")
    st.markdown(
        """
        <div class="acc-flow">
          <div class="acc-flow-step"><div class="num">01 · DATA</div><div class="title">I-24 trajectories</div><div class="desc">Trajectory records become ACC features.</div></div><div class="acc-arrow">→</div>
          <div class="acc-flow-step"><div class="num">02 · LEARNING</div><div class="title">ACC DNN</div><div class="desc">Predicts future SpaceGap.</div></div><div class="acc-arrow">→</div>
          <div class="acc-flow-step"><div class="num">03 · FEDERATION</div><div class="title">10 simulated clients</div><div class="desc">Local training keeps raw records local.</div></div><div class="acc-arrow">→</div>
          <div class="acc-flow-step"><div class="num">04 · SECURITY</div><div class="title">Secure aggregation</div><div class="desc">Pairwise additive masking in the prototype.</div></div><div class="acc-arrow">→</div>
          <div class="acc-flow-step"><div class="num">05 · INFRASTRUCTURE</div><div class="title">Network + cloud</div><div class="desc">Analytical scenarios study latency and failures.</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### System architecture")
    fig = go.Figure()
    nodes = [(0,"I-24 Data","Trajectory records"),(3,"ACC Dataset","7 model features"),(6,"DNN","Future SpaceGap"),(9,"Vehicle Clients","10 simulated clients"),(12,"Secure Aggregator","Masked weighted update"),(15,"Cloud Coordinator","Round orchestration")]
    for x, title, desc in nodes:
        fig.add_trace(go.Scatter(x=[x], y=[2], mode="markers+text", marker=dict(size=45), text=[f"{title}<br><sup>{desc}</sup>"], textposition="bottom center", hovertext=[desc], hoverinfo="text", showlegend=False))
    for i in range(len(nodes)-1):
        fig.add_annotation(x=nodes[i+1][0]-.45, y=2, ax=nodes[i][0]+.45, ay=2, xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2)
    fig.update_layout(template="plotly_dark", height=360, xaxis=dict(visible=False, range=[-1,16]), yaxis=dict(visible=False, range=[0,4]), margin=dict(l=20,r=20,t=20,b=20))
    st.plotly_chart(fig, theme=None, width="stretch")
    st.markdown("### What moves between clients and cloud?")
    c1,c2,c3=st.columns(3)
    with c1: card("Raw data","Raw training records remain local to the simulated clients.","#54e1da","lock")
    with c2: card("Model updates","Clients train locally and contribute model updates for aggregation.","#ad94ff","chip")
    with c3: card("Global model","The coordinator produces an updated global model for the next round.","#70afff","cloud")
    st.markdown("### Round lifecycle")
    st.dataframe(pd.DataFrame([
        [1,"Receive global model","Client starts from current global parameters"],
        [2,"Local training","Client trains for configured local epochs"],
        [3,"Create update","Local parameters are compared with global parameters"],
        [4,"Optional DP","Update clipping/noise can be enabled"],
        [5,"Secure masking","Pairwise additive masking is applied"],
        [6,"Aggregation","Example-weighted global update is reconstructed"],
        [7,"Evaluation","Global model is evaluated on the project test split"],
    ], columns=["Step","Stage","Purpose"]), width="stretch", hide_index=True)
    st.markdown("<div class=\"acc-callout acc-warn\"><strong>Scope:</strong> clients are simulated vehicle clients, and network/cloud outputs are analytical simulations.</div>", unsafe_allow_html=True)


elif page == "Research scope":
    page_header("Why This Project Stands Out", "Compare the training methods and review the limits of the simulations.", "beaker", "04 // Positioning")
    st.markdown("<div class=\"acc-callout\"><strong>Positioning:</strong> the project combines ACC prediction, federated training, secure aggregation, an update-level privacy study, network simulation, cloud simulation, communication analysis and an interactive reproducibility dashboard.</div>", unsafe_allow_html=True)
    comparison = pd.DataFrame([
        ["Centralized ACC ML","One central model","ACC prediction","No federated collaboration"],
        ["Basic Federated Learning","Local clients + FedAvg","Distributed learning","Security/privacy/infrastructure may be limited"],
        ["Privacy-focused FL","FL + privacy mechanism","Privacy/utility trade-off","May not include detailed ACC + network/cloud study"],
        ["Network simulation project","Latency/bandwidth/failure modeling","Infrastructure behavior","Does not itself establish ACC model quality"],
        ["This prototype","ACC + FL + security + privacy + network + cloud","Integrated experimental workflow","Prototype integrations have explicit limitations"],
    ], columns=["Project scope","Typical focus","Main evidence","Potentially outside scope"])
    st.dataframe(comparison, width="stretch", hide_index=True)
    st.markdown("### Evidence from this implementation")
    _accents = ["#54e1da", "#ad94ff", "#70afff", "#62e5b4", "#ffb020", "#ff4d4d", "#54e1da"]
    for i, (title, desc) in enumerate([
        ("ACC model","Centralized DNN: MAE 1.925252, RMSE 9.071709, R² 0.930346."),
        ("Federated convergence","Official 10-client × 5-round FedAvg reaches R² 0.919272 at round 5."),
        ("Secure federated control","Standalone 10-client × 5-round secure run reaches R² 0.920634."),
        ("Secure aggregation validation","Validated secure-vs-plain relative errors remain below the configured 1e-4 threshold."),
        ("Network study","Five analytical scenarios model changing latency, bandwidth and stochastic failures."),
        ("Cloud study","Five deterministic analytical cloud scenarios provide latency and success-rate evidence."),
        ("Dashboard","Training, inference, simulations, testing and research visualization are exposed from one interface."),
    ]):
        accent = _accents[i % len(_accents)]
        st.markdown(f'<div class="acc-card acc-cut" style="margin-bottom:.7rem;border-top:3px solid {accent};"><div class="acc-card-icon" style="--accent:{accent}">{icon("bolt",18)}</div><h4>{title}</h4><p>{desc}</p></div>', unsafe_allow_html=True)
    st.markdown("### Research contribution map")
    labels=["ACC modeling","Federated learning","Security","Privacy study","Network analysis","Cloud analysis","Reproducibility"]
    fig=go.Figure(go.Scatterpolar(r=[1]*8, theta=labels+[labels[0]], fill="toself", name="Implemented research layers"))
    fig.update_layout(template="plotly_dark",height=500,polar=dict(radialaxis=dict(visible=True,range=[0,1],tickvals=[0,1])),showlegend=False)
    st.plotly_chart(fig, theme=None, width="stretch")
    st.markdown("### Suggested viva explanation")
    st.code("Our project stands out at the prototype level because it integrates ACC prediction, federated learning, secure aggregation, an update-level privacy experiment, analytical network and cloud studies, and an interactive reproducible dashboard in one workflow. We present measured results and explicitly state the prototype limitations instead of claiming production deployment.", language="text")
    st.markdown("### What we do NOT claim")
    for x in [
        "The 166 source CSV files are not treated as 166 confirmed vehicles.",
        "TrackID is not presented as a confirmed physical vehicle identifier.",
        "Network results are analytical simulations, not physical CAN/DSRC/C-V2X/5G measurements.",
        "AES-256-GCM is an application-level encryption component and is not equivalent to Flower TLS/mTLS.",
        "DP clipping/noise is an update-level prototype without formal epsilon/delta accounting.",
        "Secure aggregation is a prototype without dropout recovery, formal malicious-client protection, or a formal cryptographic proof.",
    ]: st.markdown(f"- {x}")


elif page == "Centralized training":
    page_header("Train a Custom Centralized ACC DNN", "Tune the architecture and hyperparameters, then launch a run.", "brain", "05 // Training")
    st.markdown("<div class=\"acc-callout acc-warn\">Custom experiments are saved under <strong>results/dashboard_experiments/</strong> and do not overwrite the official centralized baseline.</div>", unsafe_allow_html=True)
    with st.form("central_form"):
        name=st.text_input("Experiment name",f"central_{datetime.now():%Y%m%d_%H%M%S}")
        c1,c2,c3=st.columns(3)
        with c1: l1=st.number_input("Layer 1 units",8,512,128,8); l2=st.number_input("Layer 2 units",4,256,64,4)
        with c2: l3=st.number_input("Layer 3 units",2,128,32,2); dropout=st.slider("Dropout",0.0,0.8,0.20,0.05)
        with c3: epochs=st.number_input("Maximum epochs",1,100,20); batch=st.number_input("Batch size",32,8192,2048,32)
        lr=st.number_input("Learning rate",0.000001,0.1,0.001,format="%.6f")
        patience=st.number_input("Early stopping patience",1,30,8)
        submit=st.form_submit_button("Train custom centralized model",width="stretch")
    if submit:
        exp=safe_name(name); script=PROJECT_ROOT/"dashboard"/"train_custom_centralized.py"
        if not script.exists(): st.error(f"Training script not found: {script}")
        else:
            args=[str(script),"--experiment-name",exp,"--l1",str(l1),"--l2",str(l2),"--l3",str(l3),"--dropout",str(dropout),"--epochs",str(epochs),"--batch-size",str(batch),"--learning-rate",str(lr),"--patience",str(patience)]
            ok,_=run_process(args,f"Custom centralized training: {exp}")
            if ok: clear_cache()


elif page == "Federated training":
    page_header("Run Secure Federated ACC Training", "Simulated vehicle clients train locally; only updates are aggregated.", "handshake", "06 // Federated")
    st.markdown("<div class=\"acc-callout\">This page launches the standalone secure federated runner. Raw client training data stays local to the simulated clients.</div>", unsafe_allow_html=True)
    dp=st.checkbox("Enable DP clipping + Gaussian noise",False)
    with st.form("fed_form"):
        name=st.text_input("Experiment name",f"dashboard_secure_{datetime.now():%Y%m%d_%H%M%S}")
        c1,c2,c3=st.columns(3)
        with c1: clients=st.slider("Simulated vehicle clients",2,10,10); rounds=st.slider("Federated rounds",1,20,5)
        with c2: local_epochs=st.slider("Local epochs",1,10,1); batch=st.select_slider("Batch size",options=[128,256,512,1024,2048,4096],value=2048)
        with c3: lr=st.number_input("Learning rate",0.000001,0.1,0.001,format="%.6f"); secure_seed=st.number_input("Secure aggregation seed",0,999999,42)
        dp_noise=st.slider("DP noise multiplier",0.0,1.0,0.10,0.05,disabled=not dp)
        dp_clip=st.number_input("DP clipping norm",0.001,100.0,1.0,disabled=not dp)
        dp_seed=st.number_input("DP seed",0,999999,42,disabled=not dp)
        submit=st.form_submit_button("Start federated training",width="stretch")
    if submit:
        exp=safe_name(name); runner=PROJECT_ROOT/"src"/"security"/"run_standalone_secure_federated_acc.py"
        if not runner.exists(): st.error(f"Federated runner not found: {runner}")
        else:
            args=[str(runner),"--clients",str(clients),"--rounds",str(rounds),"--local-epochs",str(local_epochs),"--batch-size",str(batch),"--learning-rate",str(lr),"--secure-seed",str(secure_seed),"--experiment-name",exp]
            if dp: args += ["--dp","--dp-clipping-norm",str(dp_clip),"--dp-noise-multiplier",str(dp_noise),"--dp-seed",str(dp_seed)]
            ok,_=run_process(args,f"Federated training: {exp}")
            if ok: clear_cache()
    st.markdown("### Official validated secure control")
    st.code("10 simulated clients × 5 rounds × 1 local epoch × batch 2048 × lr 0.001\nSecure aggregation: pairwise additive masking\nDP: disabled for the official secure control\nOfficial secure round-5 R²: 0.920634",language="text")


elif page == "Data & clients":
    page_header("Dataset & Simulated-Client Management", "Validate the ACC dataset and manage simulated vehicle-client partitions.", "folder", "07 // Data")
    c1,c2=st.columns(2)
    with c1:
        st.markdown("### Dataset validation")
        if st.button("Run ACC dataset validation",width="stretch"):
            ok,_=run_process(["-m","src.data_pipeline.validate_acc_dataset"],"Dataset validation")
            if ok: clear_cache()
        df=load_csv(PROCESSED/"acc_ready_dataset.csv")
        if not df.empty:
            st.metric("ACC-ready rows",f"{len(df):,}")
            if "split" in df.columns: st.dataframe(df["split"].value_counts().rename_axis("split").reset_index(name="rows"),width="stretch",hide_index=True)
            st.markdown("### Feature preview"); st.dataframe(df.head(10),width="stretch",hide_index=True)
        else: st.warning("ACC-ready dataset was not found.")
    with c2:
        st.markdown("### Simulated vehicle clients")
        n=st.slider("Number of clients to generate",2,10,10); force=st.checkbox("Replace existing client partition",False)
        if st.button("Generate client partitions",width="stretch"):
            args=[str(PROJECT_ROOT/"src"/"modeling"/"create_vehicle_clients.py"),"--clients",str(n)]
            if force: args.append("--force")
            ok,_=run_process(args,"Client partition generation")
            if ok: clear_cache()
        manifest=CLIENTS/"client_manifest.json"
        if manifest.exists(): st.markdown("### Current manifest"); st.json(load_json(manifest,{}))


elif page == "Network & cloud":
    page_header("Analytical Network & Cloud Simulations", "Controlled scenarios modeling latency, bandwidth and coordination.", "globe", "08 // Infrastructure")
    st.markdown("<div class=\"acc-callout acc-warn\">These are controlled analytical simulations. They do not claim to measure physical CAN, DSRC, C-V2X, 5G, Ethernet, TCP or radio traffic.</div>",unsafe_allow_html=True)
    c1,c2=st.columns(2)
    with c1:
        st.markdown("### Network simulation")
        if st.button("▶ Run network experiment",width="stretch"):
            ok,_=run_process(["-m","src.network.run_network_experiment"],"Network experiment")
            if ok: clear_cache()
        net=load_csv(FINAL/"network_results.csv")
        if not net.empty:
            st.dataframe(net,width="stretch",hide_index=True)
            if {"scenario","average_communication_time_ms"}.issubset(net.columns):
                fig=px.bar(net,x="scenario",y="average_communication_time_ms",title="Average simulated communication time"); fig.update_layout(template="plotly_dark"); st.plotly_chart(fig, theme=None, width="stretch")
    with c2:
        st.markdown("### Cloud simulation")
        if st.button("▶ Run cloud experiment",width="stretch"):
            ok,_=run_process(["-m","src.cloud.run_cloud_experiment"],"Cloud experiment")
            if ok: clear_cache()
        cloud=load_csv(FINAL/"cloud_scenario_summary.csv")
        if not cloud.empty:
            st.dataframe(cloud,width="stretch",hide_index=True)
            if {"scenario","average_total_round_time_ms"}.issubset(cloud.columns):
                fig=px.line(cloud,x="scenario",y="average_total_round_time_ms",markers=True,title="Cloud round latency"); fig.update_layout(template="plotly_dark"); st.plotly_chart(fig, theme=None, width="stretch")
            if {"scenario","success_rate_percent"}.issubset(cloud.columns):
                fig=px.bar(cloud,x="scenario",y="success_rate_percent",title="Cloud scenario success rate"); fig.update_layout(template="plotly_dark"); st.plotly_chart(fig, theme=None, width="stretch")


elif page == "Analysis & tests":
    page_header("Analysis, Validation & Testing", "Rebuild the master analysis and run the project test suite.", "flask", "09 // Validation")
    c1,c2=st.columns(2)
    with c1:
        if st.button("Rebuild master experiment analysis",width="stretch"):
            ok,_=run_process(["-m","src.analysis.master_experiment_analysis"],"Master analysis")
            if ok: clear_cache()
        if st.button("Run secure aggregation experiment",width="stretch"): run_process(["-m","src.security.run_secure_aggregation_experiment"],"Secure aggregation experiment")
        if st.button("Run project test suite",width="stretch"): run_process(["-m","pytest","-q"],"Project test suite")
    with c2:
        st.markdown("### Current analysis summary"); st.json(load_json(FINAL/"analysis_summary.json",{}))
        st.markdown("### Test command"); st.code("pytest -q",language="powershell")
    st.markdown("### Validation reminders")
    for x in ["No NaN values should appear in final master analysis.","Network scenario latency should remain monotonic from ideal to severe.","Secure aggregation should reproduce the plain aggregate within the configured tolerance.","Official centralized baseline artifacts should not be overwritten by dashboard experiments."]: st.markdown(f"- {x}")


elif page == "Results explorer":
    page_header("Results Explorer", "Inspect any saved experiment folder in detail.", "chart", "10 // Artifacts")
    roots=[p for p in [RESULTS/"secure_federated",RESULTS/"dashboard_experiments",RESULTS/"differential_privacy",RESULTS/"federated",RESULTS/"centralized"] if p.exists()]
    if not roots: st.info("No results groups were found.")
    else:
        root=st.selectbox("Results group",roots,format_func=lambda p:str(p.relative_to(PROJECT_ROOT)))
        folders=sorted([p for p in root.iterdir() if p.is_dir()])
        if folders:
            folder=st.selectbox("Experiment",folders,format_func=lambda p:p.name)
            fm=load_json(folder/"final_metrics.json",{})
            if fm:
                c1,c2,c3=st.columns(3)
                for col,label,key in [(c1,"MAE","mae"),(c2,"RMSE","rmse"),(c3,"R²","r2")]:
                    try: col.metric(label,f"{float(fm.get(key,0)):.6f}")
                    except Exception: col.metric(label,"—")
                st.json(fm)
            rd=load_csv(folder/"round_metrics.csv")
            if not rd.empty:
                st.markdown("### Round metrics"); st.dataframe(rd,width="stretch",hide_index=True)
                rc="round" if "round" in rd.columns else "Round" if "Round" in rd.columns else None
                r2c="r2" if "r2" in rd.columns else "R2" if "R2" in rd.columns else None
                if rc and r2c:
                    fig=px.line(rd,x=rc,y=r2c,markers=True,title=f"R² convergence — {folder.name}"); fig.update_layout(template="plotly_dark"); st.plotly_chart(fig, theme=None, width="stretch")
        else: st.info("No experiment folders found.")


elif page == "Model comparison":
    page_header("Validated Research Dashboard", "The presentation-oriented, validated-results view for demos and viva.", "gauge", "11 // Results")
    if master.empty:
        st.error("Final analysis artifacts are missing. Run Master analysis from the Research lab.")
        st.stop()
    st.markdown("### Historical experiments and test baseline")
    st.caption("Saved training runs predate the split correction. The test rows are unchanged. Masking is simulated and DP runs have no formal privacy budget.")
    report = load_json(PROCESSED / "acc_dataset_validation.json", {}) or {}
    if report.get("overall_pass") and report.get("persistence_test"):
        baseline = {"Experiment": "Persistence (current gap)", "Type": "Baseline", **report["persistence_test"]}
        master = pd.concat([master, pd.DataFrame([baseline])], ignore_index=True)
    st.dataframe(master.round(6),width="stretch",hide_index=True)
    metric=st.selectbox("Compare metric",["R2","MAE","RMSE"])
    fig=px.bar(master,x="Experiment",y=metric,text_auto=".4f",title=f"{metric} across validated configurations"); fig.update_layout(template="plotly_dark",xaxis_tickangle=-25); st.plotly_chart(fig, theme=None, width="stretch")
    conv=data["convergence"]
    if not conv.empty:
        rc="Round" if "Round" in conv.columns else "round" if "round" in conv.columns else None
        ec="Experiment" if "Experiment" in conv.columns else None
        r2c="R2" if "R2" in conv.columns else "r2" if "r2" in conv.columns else None
        if rc and ec and r2c:
            names=conv[ec].dropna().unique().tolist(); defaults=[x for x in ["FedAvg","Secure FedAvg"] if x in names]
            selected=st.multiselect("Convergence experiments",names,default=defaults)
            p=conv[conv[ec].isin(selected)]
            if not p.empty:
                fig=px.line(p,x=rc,y=r2c,color=ec,markers=True,title="Federated R² convergence"); fig.update_layout(template="plotly_dark"); st.plotly_chart(fig, theme=None, width="stretch")
    privacy=data["privacy"]
    if not privacy.empty:
        st.markdown("### Privacy / utility"); st.dataframe(privacy.round(6),width="stretch",hide_index=True)
        if {"noise_multiplier","R2"}.issubset(privacy.columns):
            fig=px.line(privacy,x="noise_multiplier",y="R2",markers=True,title="Privacy-noise / utility relationship"); fig.update_layout(template="plotly_dark"); st.plotly_chart(fig, theme=None, width="stretch")
    st.markdown("### Communication");
    if data["communication"]: st.json(data["communication"])
    st.markdown("<div class=\"acc-callout acc-warn\"><strong>Scope:</strong> simulated vehicle clients; analytical network/cloud simulations; update-level DP prototype without formal epsilon/delta accounting; AES-256-GCM is not equivalent to Flower TLS/mTLS; secure aggregation is a prototype without dropout recovery or malicious-client protection.</div>",unsafe_allow_html=True)


elif page == "User manual":
    page_header("User Manual", "Setup, workflow and troubleshooting reference, built in.", "book", "12 // Reference")
    st.markdown("### 1. Start the project")
    st.write("Double-click ACC Dashboard.exe in the project folder. Use the tray icon to stop the dashboard. For manual startup, run the following in PowerShell.")
    st.code("python -m streamlit run dashboard/app.py", language="powershell")
    st.markdown("Then open `http://localhost:8501`.")
    st.markdown("### 2. Recommended first run")
    for i,x in enumerate(["Open Research lab.","Run ACC dataset validation.","Check Project health.","Open ACC Scenario Lab and test a driving condition.","Use Train Centralized DNN for custom experiments.","Use Federated Training for secure federated experiments.","Run Network & Cloud simulations.","Run Analysis & Testing.","Use Research Dashboard for validated results."],1): st.markdown(f"**{i}.** {x}")
    st.markdown("### 3. ACC Scenario Lab")
    st.markdown("Select Stop / slow traffic, Urban following, Highway following, Closing gap, or Custom condition. Adjust Velocity, Acceleration, SpaceGap, L_Approach, R_Approach, L_Adjacent and R_Adjacent, then run inference.")
    st.markdown("### 4. Custom centralized training")
    st.markdown("Change layer sizes, dropout, epochs, batch size, learning rate and early-stopping patience. Custom results are isolated under `results/dashboard_experiments/`.")
    st.markdown("### 5. Federated training")
    st.markdown("Configure simulated clients, rounds, local epochs, batch size, learning rate, secure seed and optional update-level DP settings.")
    st.markdown("### 6. Academic terminology")
    st.dataframe(pd.DataFrame([
        ["Simulated vehicle clients","Do not claim these are confirmed physical vehicles."],
        ["Analytical network simulation","Use for latency, bandwidth and stochastic failure experiments."],
        ["Update-level DP prototype","Do not claim a formal privacy guarantee without epsilon/delta accounting."],
        ["AES-256-GCM component","Not equivalent to Flower transport TLS/mTLS."],
        ["Prototype secure aggregation","No dropout recovery or formal malicious-client protection is claimed."],
    ],columns=["Term","Correct usage"]),width="stretch",hide_index=True)
    st.markdown("### 7. Troubleshooting")
    with st.expander("Dashboard does not start"):
        st.code("python -m py_compile dashboard/app.py", language="powershell")
    with st.expander("Scenario Lab cannot load the model"):
        st.markdown("Verify `models/acc_dnn.keras` and `models/acc_feature_scaler.joblib` exist.")
    st.markdown("### 8. Protect official experiments")
    st.code("dashboard_secure_20260916_1300\ncustom_model_test_01\nscenario_experiment_02",language="text")

