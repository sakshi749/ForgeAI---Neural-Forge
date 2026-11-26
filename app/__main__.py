from pathlib import Path
import json
import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / 'artifacts'
st.set_page_config(page_title='NeuralForge | Agent Foundry', page_icon='🌊', layout='wide', initial_sidebar_state='expanded')

st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html,body,[class*="css"], [data-testid="stApp"] {font-family:'DM Sans',sans-serif;}
[data-testid="stApp"] {background:radial-gradient(ellipse at 80% 0%,#10384b 0%,#06131f 46%,#050d17 100%);color:#eaf7fa;}
[data-testid="stSidebar"] {background:#091c2b;border-right:1px solid #214053;}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.035em;}
h1 {font-size:2.6rem!important;}
.block-container {padding-top:2rem;max-width:1400px;}
.nf-hero {background:linear-gradient(115deg,rgba(0,213,197,.13),rgba(104,133,255,.08));border:1px solid #285467;border-radius:24px;padding:30px;margin:8px 0 24px;position:relative;overflow:hidden;}
.nf-hero:after {content:'';position:absolute;width:220px;height:220px;border-radius:50%;background:#00d5c5;filter:blur(105px);opacity:.16;right:-30px;top:-70px;pointer-events:none;}
.nf-eyebrow {color:#50e5da;letter-spacing:.16em;font-size:.72rem;font-weight:700;}
.nf-title {font-size:2.4rem;font-family:'Space Grotesk',sans-serif;font-weight:700;line-height:1.12;margin:10px 0;color:#f1fdff;}
.nf-sub {color:#b0c8d5;font-size:1rem;max-width:740px;}
.nf-card {background:rgba(15,39,57,.88);border:1px solid #24485a;border-radius:18px;padding:22px;min-height:125px;transition:transform .25s ease,border-color .25s ease,box-shadow .25s ease;}
.nf-card:hover {transform:translateY(-5px);border-color:#00d5c5;box-shadow:0 12px 32px rgba(0,213,197,.08);}
.nf-card .label {color:#9cbac8;font-size:.82rem;}
.nf-card .value {color:#f0ffff;font-size:2rem;font-weight:700;font-family:'Space Grotesk',sans-serif;margin:8px 0;}
.nf-card .foot {color:#50e5da;font-size:.76rem;}
.nf-section {font-size:1.15rem;font-weight:700;margin:20px 0 10px;}
.nf-pill {display:inline-block;background:#103e46;color:#71f5e7;border:1px solid #276b72;border-radius:99px;padding:5px 11px;font-size:.72rem;margin:4px 4px 4px 0;}
[data-testid="stMetric"] {background:#102638;border:1px solid #254657;border-radius:16px;padding:15px;}
.stButton>button[kind="primary"] {background:linear-gradient(90deg,#00c5bd,#38e0cf);color:#05202a;border:none;border-radius:12px;font-weight:700;}
@media(prefers-reduced-motion:reduce){.nf-card{transition:none}.nf-card:hover{transform:none}}
</style>''', unsafe_allow_html=True)

def load_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        st.warning(f'Could not read {path.name}: {exc}')
        return None

def card(label, value, foot='Saved artifact data'):
    st.markdown(f'<div class="nf-card"><div class="label">{label}</div><div class="value">{value}</div><div class="foot">{foot}</div></div>', unsafe_allow_html=True)

def artifact_dirs():
    if not ARTIFACTS.exists():
        return []
    return sorted([p for p in ARTIFACTS.iterdir() if p.is_dir()], key=lambda p:p.stat().st_mtime, reverse=True)

def find_data(folder, name):
    direct=folder/name
    if direct.exists():
        return load_json(direct)
    return None

def downloadable(folder):
    files=sorted([p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in ('.json','.yaml','.yml','.md','.txt')])[:100]
    for p in files:
        with st.container(border=True):
            a,b=st.columns([4,1]);a.caption(str(p.relative_to(folder)))
            b.download_button('Download',p.read_bytes(),file_name=p.name,key='dl'+str(p),use_container_width=True)

st.sidebar.markdown('## 🌊 NeuralForge')
st.sidebar.caption('THE AUTONOMOUS AGENT FOUNDRY')
st.sidebar.markdown('**Design · Simulate · Validate · Deploy**')
page=st.sidebar.radio('WORKSPACE',['Mission Control','Evidence Atlas','Neural Blueprint','Simulation Lab','Self-Healing Lab','TrustGate'],label_visibility='collapsed')
dirs=artifact_dirs()
if dirs:
    chosen=st.sidebar.selectbox('Artifact run',dirs,format_func=lambda p:p.name)
else:
    chosen=None
st.sidebar.divider()
st.sidebar.caption('LOCAL ARTIFACT EXPLORER · No simulated metrics')

st.markdown(f'''<div class="nf-hero"><div class="nf-eyebrow">NEURALFORGE / {page.upper()}</div><div class="nf-title">Intelligence, forged from evidence.</div><div class="nf-sub">An evidence-first autonomous agent factory. Explore real requirements, source provenance, evaluation results and release readiness.</div><div style="margin-top:14px"><span class="nf-pill">HYBRID RETRIEVAL</span><span class="nf-pill">EVIDENCE PASSPORT</span><span class="nf-pill">TRUSTGATE</span></div></div>''',unsafe_allow_html=True)

if not chosen:
    st.info('No artifact folders found. Run the existing factory CLI to create artifacts, then refresh this page.')
    st.stop()

if page=='Mission Control':
    st.subheader('Run overview')
    validation=find_data(chosen,'eval_validation.json') or {}
    score=find_data(chosen,'scorecard.json') or {}
    summary=score.get('summary',{})
    cols=st.columns(4)
    with cols[0]:card('VALID EVALUATIONS',str(validation.get('valid_count','—')),'Verified candidate cases')
    with cols[1]:card('EXECUTED CASES',str(summary.get('total_cases','—')),'Persisted scorecard')
    with cols[2]:card('PASSED',str(summary.get('passed_count','—')),'Actual judgments')
    with cols[3]:
        rate=summary.get('pass_rate');card('PASS RATE',f'{rate*100:.1f}%' if isinstance(rate,(int,float)) else '—','Not a reliability guarantee')
    st.markdown('<div class="nf-section">Selected run</div>',unsafe_allow_html=True)
    st.code(str(chosen))
    st.info('This view explores saved runs. Factory execution is available through your existing CLI; the UI does not yet launch a run.')
    st.markdown('**Brief workspace (draft only)**')
    st.text_area('Describe the agent you want to build',placeholder='I need an assistant that answers shore-staff HR policy questions...',height=110)
    st.file_uploader('Select documents (not submitted until backend integration)',accept_multiple_files=True,type=['pdf','csv','txt','md','docx'])
    st.caption('Inputs are not sent to the factory in this artifact-viewer version.')
elif page=='Evidence Atlas':
    st.subheader('Evidence provenance')
    manifests=list(chosen.rglob('evidence_passport.json'))+list(chosen.rglob('document_manifest.json'))
    if not manifests:st.info('No Evidence Passport or document manifest in this selected run. Select a Phase 2/3 artifact bundle.')
    for p in manifests[:3]:
        with st.expander(str(p.relative_to(chosen)),expanded=True):
            data=load_json(p)
            if data is not None:st.json(data,expanded=False)
    ground=find_data(chosen,'groundability_matrix.json')
    if ground is not None:
        st.subheader('Groundability matrix');st.json(ground,expanded=False)
elif page=='Neural Blueprint':
    st.subheader('Generated agent definition')
    candidates=[chosen/'agent_definition.yaml',chosen/'agent_definition.yml',chosen/'agent_definition.json']
    found=next((p for p in candidates if p.exists()),None)
    if found:
        st.code(found.read_text(encoding='utf-8'),language='yaml' if found.suffix in ('.yaml','.yml') else 'json')
        st.download_button('Download agent definition',found.read_bytes(),file_name=found.name)
    else:st.info('No agent definition in this run. Select the Phase 3 blueprint artifact directory.')
    for name in ['requirements.json','blueprint_validation.json']:
        data=find_data(chosen,name)
        if data is not None:
            with st.expander(name):st.json(data,expanded=False)
elif page=='Simulation Lab':
    st.subheader('Evaluation scorecard')
    validation=find_data(chosen,'eval_validation.json') or {}
    score=find_data(chosen,'scorecard.json') or {}
    summary=score.get('summary',{})
    a,b,c,d=st.columns(4)
    a.metric('Valid cases',validation.get('valid_count','—'))
    b.metric('Passed',summary.get('passed_count','—'))
    c.metric('Failed',summary.get('failed_count','—'))
    d.metric('Evaluation errors',summary.get('evaluation_error_count','—'))
    if validation and not validation.get('complete',False):st.warning('Evaluation coverage is incomplete. Do not treat this scorecard as a complete certification.')
    cases=score.get('cases',[])
    if cases:
        df=pd.json_normalize(cases)
        st.dataframe(df,use_container_width=True,hide_index=True)
        if 'status' in df:
            st.bar_chart(df['status'].value_counts())
    else:st.info('No judged cases in this run.')
    for name in ['eval_validation.json','generated_evals.json','judge_results.json']:
        data=find_data(chosen,name)
        if data is not None:
            with st.expander(name):st.json(data,expanded=False)
elif page=='Self-Healing Lab':
    st.subheader('Repair audit trail')
    names=['iteration_logs.json','optimization_log.json','optimization_history.json','iterations.json']
    found=[p for p in chosen.rglob('*.json') if p.name in names]
    if not found:st.info('No optimizer iteration log found in this run. This module is not yet verified; no repairs are claimed.')
    for p in found:
        with st.expander(str(p.relative_to(chosen)),expanded=True):
            data=load_json(p)
            if data is not None:st.json(data,expanded=False)
elif page=='TrustGate':
    st.subheader('Agent Passport / Release readiness')
    score=find_data(chosen,'scorecard.json') or {}
    validation=find_data(chosen,'eval_validation.json') or {}
    if not validation.get('complete',False):
        st.error('NOT VERIFIED — evaluation coverage does not meet the required gate or is unavailable.')
    else:
        st.info('Evaluation coverage is recorded as complete. Review failures and other release gates before declaring readiness.')
