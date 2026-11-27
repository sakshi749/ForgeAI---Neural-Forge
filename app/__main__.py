import sys
from pathlib import Path
import json
import html

if __name__ == "__main__" and len(sys.argv) > 1:
    from app.cli import main

    raise SystemExit(main())

import streamlit as st
import plotly.graph_objects as go

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"

st.set_page_config(
    page_title="NeuralForge | Agent Foundry",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------
# PREMIUM DESIGN SYSTEM
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --abyss: #06131F;
    --ocean: #0E293B;
    --surface: #102D40;
    --tidal: #00D5C5;
    --iris: #6885FF;
    --pearl: #ECF8FC;
    --muted: #91AFC1;
}

html, body, [class*="css"], [data-testid="stApp"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(
            ellipse at 85% 5%,
            rgba(0,213,197,.11),
            transparent 40%
        ),
        radial-gradient(
            ellipse at 15% 85%,
            rgba(104,133,255,.09),
            transparent 45%
        ),
        #06131F;
    color: #ECF8FC;
}

[data-testid="stSidebar"] {
    background: #081B2B;
    border-right: 1px solid rgba(255,255,255,.08);
}

[data-testid="stSidebar"] * {
    color: #ECF8FC;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif;
    letter-spacing: -0.035em;
    color: #ECF8FC !important;
}

p, label {
    color: #C2D7E2;
}

.nf-hero {
    padding: 35px;
    border-radius: 24px;
    background:
        radial-gradient(
            circle at 95% 10%,
            rgba(0,213,197,.18),
            transparent 40%
        ),
        linear-gradient(125deg,#102D40,#071A2B);
    border: 1px solid rgba(0,213,197,.2);
    margin-bottom: 24px;
}

.nf-eyebrow {
    color: #00D5C5;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.nf-title {
    color: #ECF8FC;
    font-size: clamp(30px,4vw,50px);
    font-family: 'Space Grotesk',sans-serif;
    font-weight: 700;
    line-height: 1.12;
    margin: 14px 0;
}

.nf-subtitle {
    color: #A8C4D2;
    font-size: 16px;
    max-width: 740px;
    line-height: 1.7;
}

.nf-card {
    background: linear-gradient(
        145deg,
        rgba(20,55,75,.95),
        rgba(9,29,45,.95)
    );
    border: 1px solid rgba(136,207,222,.13);
    border-radius: 20px;
    padding: 24px;
    margin-bottom: 15px;
    min-height: 145px;
    transition:
        transform .25s ease,
        border-color .25s ease,
        box-shadow .25s ease;
}

.nf-card:hover {
    transform: translateY(-5px);
    border-color: rgba(0,213,197,.5);
    box-shadow: 0 16px 40px rgba(0,0,0,.18);
}

.nf-card-title {
    font-family: 'Space Grotesk',sans-serif;
    font-size: 17px;
    font-weight: 600;
    color: #ECF8FC;
    margin-bottom: 9px;
}

.nf-card-desc {
    color: #9AB7C7;
    font-size: 13px;
    line-height: 1.7;
}

.nf-metric {
    background: rgba(16,45,64,.9);
    border: 1px solid rgba(255,255,255,.08);
    border-radius: 18px;
    padding: 20px;
    margin-bottom: 12px;
}

.nf-metric-label {
    color: #A3BFCE;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.nf-metric-value {
    font-size: 32px;
    font-weight: 700;
    font-family: 'Space Grotesk',sans-serif;
    color: #ECF8FC;
    margin-top: 8px;
}

.nf-chip {
    display: inline-block;
    background: rgba(0,213,197,.1);
    color: #65E9DB;
    border: 1px solid rgba(0,213,197,.25);
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 12px;
    margin: 5px 5px 5px 0;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(90deg,#00BFAF,#00D5C5);
    color: #06131F;
    border: none;
    border-radius: 12px;
    font-weight: 700;
}

.stButton > button {
    border-radius: 12px;
}

div[data-testid="stMetric"] {
    background: #102D40;
    padding: 18px;
    border-radius: 16px;
    border: 1px solid rgba(255,255,255,.08);
}

div[data-testid="stMetricValue"] {
    color: #ECF8FC;
}

div[data-testid="stMetricLabel"] {
    color: #A3BFCE;
}

[data-testid="stDataFrame"] {
    border-radius: 14px;
    overflow: hidden;
}

@media (prefers-reduced-motion: reduce) {
    .nf-card {
        transition: none;
    }
    .nf-card:hover {
        transform: none;
    }
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DATA HELPERS
# --------------------------------------------------

def read_json(path):
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        st.warning(f"Cannot read {path.name}: {exc}")
    return None


def safe(value):
    return html.escape(str(value))


def find_artifact(name, run_dir):
    """Look in the selected run, including its evidence subfolder."""
    matches = sorted(run_dir.rglob(name))
    return matches[0] if matches else None


def load_artifact(name, run_dir):
    path = find_artifact(name, run_dir)
    return read_json(path) if path else None


def artifact_download(name, run_dir):
    path = find_artifact(name, run_dir)
    if path and path.is_file():
        st.download_button(
            label=f"Download {name}",
            data=path.read_bytes(),
            file_name=path.name,
            mime="application/json" if path.suffix == ".json" else "text/plain",
            key=f"download_{run_dir.name}_{name}",
        )


def card(title, description, icon="✦"):
    st.markdown(
        f"""
        <div class="nf-card">
            <div style="font-size:25px;margin-bottom:12px">{safe(icon)}</div>
            <div class="nf-card-title">{safe(title)}</div>
            <div class="nf-card-desc">{safe(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero(label, title, subtitle):
    st.markdown(
        f"""
        <div class="nf-hero">
            <div class="nf-eyebrow">{safe(label)}</div>
            <div class="nf-title">{safe(title)}</div>
            <div class="nf-subtitle">{safe(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def json_view(data):
    if data is None:
        st.info("No saved artifact found for this section.")
    else:
        st.json(data, expanded=False)


def available_runs():
    if not ARTIFACTS.exists():
        return []
    return sorted(
        [p for p in ARTIFACTS.iterdir() if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def show_json_file(name, run_dir):
    data = load_artifact(name, run_dir)
    with st.expander(name, expanded=False):
        json_view(data)
        if data is not None:
            artifact_download(name, run_dir)


def scorecard_summary(scorecard):
    if not isinstance(scorecard, dict):
        return {}
    return scorecard.get("summary", {})


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.markdown("## 🌊 NeuralForge")
st.sidebar.caption("THE AUTONOMOUS AGENT FOUNDRY")
st.sidebar.markdown("---")

pages = [
    "Mission Control",
    "Evidence Atlas",
    "Neural Blueprint",
    "Simulation Lab",
    "Self-Healing Lab",
    "TrustGate",
]

page = st.sidebar.radio(
    "Workspace",
    pages,
    label_visibility="collapsed",
)

runs = available_runs()

if runs:
    selected_name = st.sidebar.selectbox(
        "Saved artifact run",
        [p.name for p in runs],
    )
    run_dir = ARTIFACTS / selected_name
else:
    run_dir = ARTIFACTS
    st.sidebar.warning("No artifact runs found.")

st.sidebar.markdown("---")
st.sidebar.caption("LOCAL WORKSPACE")
st.sidebar.success("Dashboard loaded")
st.sidebar.caption("Design • Simulate • Validate • Deploy")


# --------------------------------------------------
# MISSION CONTROL
# --------------------------------------------------

if page == "Mission Control":
    hero(
        "01 / Mission Control",
        "Intelligence, forged from evidence.",
        "Transform unfamiliar briefs and documents into grounded, "
        "evaluated and auditable AI agents.",
    )

    a, b, c = st.columns(3)

    with a:
        card(
            "Neural Blueprint",
            "Structured requirements, groundability analysis and agent definitions.",
            "🧠",
        )
    with b:
        card(
            "Evidence Passport",
            "Trace source passages, document hashes and retrieval evidence.",
            "🧬",
        )
    with c:
        card(
            "Simulation Lab",
            "Inspect generated evaluations, agent responses and judge results.",
            "🧪",
        )

    st.markdown("### Factory workspace")

    brief = st.text_area(
        "Describe your agent",
        placeholder="I need an assistant that answers shore staff HR policy questions...",
        height=125,
    )

    uploaded = st.file_uploader(
        "Upload knowledge documents",
        type=["pdf", "csv", "txt", "md", "docx"],
        accept_multiple_files=True,
    )

    if uploaded:
        st.caption(f"{len(uploaded)} document(s) selected.")

    st.button(
        "Build Agent",
        type="primary",
        disabled=True,
        help="Factory execution is not connected to this dashboard yet.",
    )

    st.info(
        "This dashboard currently reads real saved artifacts. "
        "Factory execution must be integrated before Build Agent can run."
    )

    st.markdown("### Recent artifact runs")

    if runs:
        for path in runs[:8]:
            st.markdown(
                f"""
                <div class="nf-card" style="min-height:70px;padding:16px">
                    <div class="nf-card-title">{safe(path.name)}</div>
                    <div class="nf-card-desc">
                        Saved project artifact directory
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.warning("No saved runs available.")


# --------------------------------------------------
# EVIDENCE ATLAS
# --------------------------------------------------

elif page == "Evidence Atlas":
    hero(
        "02 / Evidence Atlas",
        "Every claim has a source.",
        "Explore document provenance, retrieval configuration "
        "and the Evidence Passport.",
    )

    a, b, c = st.columns(3)

    with a:
        card("Source Integrity", "Preserve document hashes and original references.", "📄")
    with b:
        card("Hybrid Retrieval", "FAISS semantic search combined with BM25.", "🔎")
    with c:
        card("Evidence DNA", "Trace individual chunks to their source.", "🧬")

    st.markdown("### Evidence artifacts")

    for name in [
        "document_manifest.json",
        "evidence_passport.json",
        "ingestion_report.json",
        "retrieval_config.json",
        "groundability_matrix.json",
    ]:
        show_json_file(name, run_dir)


# --------------------------------------------------
# NEURAL BLUEPRINT
# --------------------------------------------------

elif page == "Neural Blueprint":
    hero(
        "03 / Neural Blueprint",
        "From intention to architecture.",
        "Explore generated requirements, safety boundaries, "
        "retrieval parameters and the declarative agent definition.",
    )

    a, b = st.columns(2)

    with a:
        card(
            "Requirement Intelligence",
            "Extract scope, audience, tone and refusal policies.",
            "✦",
        )

    with b:
        card(
            "Minimal Tool Selection",
            "Attach only tools justified by the requested capabilities.",
            "⚙️",
        )

    for name in [
        "requirements.json",
        "clarification_history.json",
        "blueprint_validation.json",
        "generation_log.json",
    ]:
        show_json_file(name, run_dir)

    st.markdown("### Generated agent definition")

    yaml_path = find_artifact("agent_definition.yaml", run_dir)

    if yaml_path:
        st.code(
            yaml_path.read_text(encoding="utf-8"),
            language="yaml",
        )
        st.download_button(
            "Download agent definition",
            yaml_path.read_bytes(),
            file_name="agent_definition.yaml",
        )
    else:
        st.info("No agent definition found in this selected run.")


# --------------------------------------------------
# SIMULATION LAB
# --------------------------------------------------

elif page == "Simulation Lab":
    hero(
        "04 / Simulation Lab",
        "Challenge every assumption.",
        "Inspect actual evaluation cases, judgments, failures "
        "and measured agent quality.",
    )

    scorecard = load_artifact("scorecard.json", run_dir)
    summary = scorecard_summary(scorecard)

    a, b, c, d = st.columns(4)

    with a:
        st.metric("Total cases", summary.get("total_cases", "—"))
    with b:
        st.metric("Passed", summary.get("passed_count", "—"))
    with c:
        st.metric("Failed", summary.get("failed_count", "—"))
    with d:
        st.metric("Eval errors", summary.get("evaluation_error_count", "—"))

    if summary:
        pass_rate = summary.get("pass_rate")

        if isinstance(pass_rate, (int, float)):
            st.metric("Measured pass rate", f"{pass_rate * 100:.1f}%")
        else:
            st.info("Pass rate unavailable or evaluation incomplete.")

        labels = ["Passed", "Failed", "Evaluation errors", "Not executed"]
        values = [
            summary.get("passed_count", 0),
            summary.get("failed_count", 0),
            summary.get("evaluation_error_count", 0),
            summary.get("not_executed_count", 0),
        ]

        if sum(values) > 0:
            fig = go.Figure(
                data=[
                    go.Pie(
                        labels=labels,
                        values=values,
                        hole=0.72,
                        marker=dict(
                            colors=[
                                "#00D5C5",
                                "#FF708B",
                                "#F4BE68",
                                "#6885FF",
                            ]
                        ),
                    )
                ]
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=15, r=15, t=25, b=15),
                height=320,
                showlegend=True,
            )

            st.plotly_chart(fig, use_container_width=True)

        cases = scorecard.get("cases", [])

        if cases:
            st.markdown("### Per-case results")
            st.dataframe(cases, use_container_width=True)

    else:
        st.warning("No scorecard found in the selected artifact directory.")

    st.markdown("### Evaluation evidence")

    for name in [
        "eval_validation.json",
        "generated_evals.json",
        "agent_responses.json",
        "judge_results.json",
        "simulation_log.json",
        "scorecard.json",
    ]:
        show_json_file(name, run_dir)


# --------------------------------------------------
# SELF-HEALING LAB
# --------------------------------------------------

elif page == "Self-Healing Lab":
    hero(
        "05 / Self-Healing Lab",
        "Diagnose. Repair. Re-evaluate.",
        "Inspect targeted optimization attempts and their actual measured impact.",
    )

    a, b, c = st.columns(3)

    with a:
        card("Retrieval Miss", "Investigate missing or irrelevant evidence.", "🔍")
    with b:
        card("Prompt Defect", "Inspect problematic agent instructions.", "🛠️")
    with c:
        card("Wrong Refusal", "Identify incorrect abstention behavior.", "🛡️")

    candidates = [
        "iteration_logs.json",
        "optimization_log.json",
        "optimization_history.json",
        "iteration_scorecard.json",
    ]

    found = False

    for name in candidates:
        if find_artifact(name, run_dir):
            found = True
            show_json_file(name, run_dir)

    if not found:
        st.info(
            "No optimizer iteration artifacts found for this run. "
            "The Self-Healing Optimizer has not been verified here."
        )


# --------------------------------------------------
# TRUSTGATE
# --------------------------------------------------

elif page == "TrustGate":
    hero(
        "06 / TrustGate",
        "Trust is earned, not assumed.",
        "Review agent readiness, unresolved failures "
        "and exportable execution evidence.",
    )

    scorecard = load_artifact("scorecard.json", run_dir)
    summary = scorecard_summary(scorecard)
    validation = load_artifact("eval_validation.json", run_dir)

    complete = (
        isinstance(validation, dict)
        and validation.get("complete") is True
        and summary.get("total_cases", 0) >= 20
        and summary.get("evaluation_error_count", 0) == 0
        and summary.get("not_executed_count", 0) == 0
    )

    if complete:
        st.success(
            "Evaluation coverage is complete. "
            "Review quality thresholds and remaining failures before release."
        )
    else:
        st.warning(
            "NOT VERIFIED — required evaluation coverage or "
            "execution evidence is incomplete."
        )

    st.markdown("### Agent Passport")

    for name in [
        "requirements.json",
        "groundability_matrix.json",
        "blueprint_validation.json",
        "eval_validation.json",
        "scorecard.json",
    ]:
        show_json_file(name, run_dir)

    st.markdown("### Live agent chat")

    st.button(
        "Launch Agent Chat",
        disabled=True,
        help="Generic runner integration is not connected to this UI yet.",
    )

    st.caption(
        "Use the existing CLI runner for live agent demonstrations "
        "until the UI integration is implemented."
    )

st.markdown("---")
st.caption(
    "NeuralForge • Autonomous Agent Foundry • "
    "Evidence-first engineering • Local workspace"
)
