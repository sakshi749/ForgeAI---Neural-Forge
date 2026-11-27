import json
import html
import sys
import subprocess
from pathlib import Path
from datetime import datetime

import streamlit as st

ROOT = Path(__file__).resolve().parents[2] if Path(__file__).parent.name == 'ui' else Path.cwd()
ART = ROOT / 'artifacts'
DEMOS = ROOT / 'demos'
st.set_page_config(page_title='NeuralForge | Agent Foundry', page_icon='🌊', layout='wide', initial_sidebar_state='expanded')
st.markdown('''<style>
.stApp {background:radial-gradient(ellipse at 82% 5%,#163e50 0%,transparent 40%),linear-gradient(125deg,#071522,#0b1e32 65%,#10253a);color:#effaff}
[data-testid="stSidebar"]{background:linear-gradient(165deg,#0b2739,#071726);border-right:1px solid #31546a}
.block-container{max-width:1450px;padding-top:1.4rem}
h1,h2,h3{color:#f1fbff!important;letter-spacing:-.025em}
.nfhero{padding:32px 34px;border:1px solid #35687a;border-radius:23px;background:linear-gradient(110deg,#143b4f,#0c2639);margin-bottom:22px;position:relative;overflow:hidden}
.nfhero:after{content:'◈';position:absolute;right:40px;top:-28px;font-size:180px;color:#40dccb12}
.nfeyebrow{color:#55eadb;font-size:12px;font-weight:800;letter-spacing:2.5px}
.nfhero h1{font-size:42px;margin:10px 0;color:#f2fdff}.nfhero p{color:#bad3df;max-width:780px;font-size:16px}
.nfcard{padding:22px;border-radius:18px;background:linear-gradient(140deg,#15384b,#0d273a);border:1px solid #2b5064;min-height:145px;margin-bottom:15px;transition:transform .2s,border-color .2s,box-shadow .2s}
.nfcard:hover{transform:translateY(-5px);border-color:#49dfcd;box-shadow:0 15px 30px #0004}
.nfcard b{font-size:18px;color:#f3ffff}.nfcard p{color:#aac7d5;font-size:13px;line-height:1.6}
.nfchip{display:inline-block;padding:5px 12px;border:1px solid #3a7d87;border-radius:100px;color:#67e6d5;background:#153b47;margin:4px;font-size:12px}
div[data-testid="stMetric"]{background:#123145;border:1px solid #2a566a;border-radius:16px;padding:18px}
div[data-testid="stMetric"]:hover{border-color:#4adcca}
div[data-testid="stMetricValue"]{color:#eaffff}
[data-testid="stExpander"]{background:#102d41;border:1px solid #315166;border-radius:13px}
div.stButton>button[kind="primary"]{background:linear-gradient(95deg,#29c8bb,#69e9dc);color:#072333;border:0;font-weight:800}
@media(prefers-reduced-motion:reduce){.nfcard{transition:none}.nfcard:hover{transform:none}}
</style>''', unsafe_allow_html=True)

def esc(s): return html.escape(str(s))
def read(path):
    try:
        if path and path.is_file(): return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e: st.warning(f'Could not read {path.name}: {e}')
    return None

def locate(folder, name):
    if not folder or not folder.is_dir(): return None
    p=folder/name
    if p.is_file(): return p
    return next(folder.rglob(name),None)

def data(folder,name): return read(locate(folder,name))
def hero(k,t,d): st.markdown(f'<div class="nfhero"><span class="nfeyebrow">{esc(k)}</span><h1>{esc(t)}</h1><p>{esc(d)}</p></div>',unsafe_allow_html=True)
def card(t,d,icon='✦'): st.markdown(f'<div class="nfcard"><span style="font-size:27px;color:#65e9d9">{esc(icon)}</span><br><b>{esc(t)}</b><p>{esc(d)}</p></div>',unsafe_allow_html=True)
def chips(items): st.markdown(''.join(f'<span class="nfchip">{esc(x)}</span>' for x in items),unsafe_allow_html=True)
def fallback(title): st.info(f'{title} is not available in this selected run. Select the corresponding artifact workspace.')
def source_ref(e):
    s=e.get('source_reference') or {}
    if isinstance(s,dict):
        return ' · '.join(str(x) for x in [s.get('filename'), ('page '+str(s['page_number'])) if s.get('page_number') else None, ('row '+str(s['csv_row'])) if s.get('csv_row') else None] if x)
    return str(s)
def download(folder,name):
    p=locate(folder,name)
    if p: st.download_button('Export '+name, p.read_bytes(), file_name=name, key='dl'+str(folder)+name)
def spawn(args, log_path):
    log_path.parent.mkdir(parents=True,exist_ok=True)
    with log_path.open('w',encoding='utf-8') as out:
        p=subprocess.Popen([sys.executable,'-m',*args],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return p.pid

runs=sorted([p for p in ART.iterdir() if p.is_dir()],key=lambda p:p.stat().st_mtime,reverse=True) if ART.exists() else []
labels=['Mission Control','Agent Factory','Evidence Atlas','Neural Blueprint','Simulation Lab','Self-Healing Lab','TrustGate','Agent Playground']
st.sidebar.markdown('## 🌊 NeuralForge')
st.sidebar.caption('POWERED BY FORGEAI  /  OCEANAI')
st.sidebar.divider()
page=st.sidebar.radio('WORKSPACE',labels)
st.sidebar.divider()
preferred={'Evidence Atlas':'demo-shorecrew-v4','Neural Blueprint':'demo-shorecrew-v4','Simulation Lab':'phase5-recovery-targeted-v2','Self-Healing Lab':'optimizer-run-01','TrustGate':'trustgate-current','Agent Playground':'demo-shorecrew-v4'}
options=[p.name for p in runs]
default=preferred.get(page,'')
index=options.index(default) if default in options else 0
selected=st.sidebar.selectbox('Artifact workspace',options,index=index) if options else None
folder=ART/selected if selected else None
st.sidebar.caption('LOCAL OLLAMA  ·  FAISS + BM25')
st.sidebar.caption('Measured outcomes only · No fabricated scores')

if page=='Mission Control':
    hero('NEURALFORGE  /  MISSION CONTROL','The agent that builds agents.','An evidence-first AI foundry: interview, ground, generate, challenge, repair and report — with every decision traceable to source documents.')
    a,b,c,d=st.columns(4)
    a.metric('Saved workspaces',len(runs)); b.metric('Automated tests','121 passed*'); c.metric('Eval target','20+ valid'); d.metric('Repair budget','≤ 3')
    st.caption('* Last reported local test run; not rerun by this dashboard.')
    st.markdown('### The autonomous factory')
    chips(['01 · Intake','02 · Groundability','03 · Agent blueprint','04 · Evidence Passport','05 · Evaluation','06 · Critic / Optimizer','07 · TrustGate'])
    a,b,c=st.columns(3)
    with a: card('Neural Blueprint','Requirements, source support, model configuration and authorized tools.','◈')
    with b: card('Evidence Atlas','Document lineage, exact source passages, hashes and hybrid retrieval.','⌁')
    with c: card('TrustGate','Honest evaluation readiness, incomplete coverage and remaining failures.','◇')
    st.markdown('### Two different domains. One reusable factory.')
    a,b=st.columns(2)
    with a: card('ShoreCrew · HR Navigator','Leave, attendance, remote work and reimbursements; synthetic policies.','♧')
    with b: card('MarineSpare · Procurement','Spare parts, supplier terms and procurement approval; synthetic documents.','⚓')
    st.warning('Current recorded Phase 5 evaluation has not met the 20-valid-case acceptance threshold. This dashboard does not represent it as complete.')

elif page=='Agent Factory':
    hero('01 / AGENT FACTORY','From brief to blueprint.','Provide an unfamiliar brief and knowledge documents. The existing Python factory runs in a separate local process; inspect its log before claiming success.')
    name=st.text_input('Agent label','new-agent')
    brief=st.text_area('Describe your agent in one paragraph',height=130,placeholder='Create an assistant that answers questions from these policies and refuses unsupported claims...')
    files=st.file_uploader('Upload documents',type=['pdf','txt','md','csv','docx'],accept_multiple_files=True)
    if st.button('Forge a new agent',type='primary'):
        if not brief.strip() or not files: st.error('Add a brief and at least one document.')
        else:
            safe=''.join(c if c.isalnum() or c in '-_' else '-' for c in name).strip('-') or 'agent'
            job=ART/('ui-'+safe+'-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
            inp=job/'inputs'; inp.mkdir(parents=True,exist_ok=True)
            (job/'brief.txt').write_text(brief,encoding='utf-8')
            for f in files: (inp/Path(f.name).name).write_bytes(f.getvalue())
            try:
                pid=spawn(['app','blueprint','--brief-file',str(job/'brief.txt'),'--input-dir',str(inp),'--output-dir',str(job/'agent'),'--mode','unattended'],job/'build.log')
                st.success(f'Build started (PID {pid}). Output: {job.name}. Refresh to inspect build.log.')
            except OSError as e: st.error(str(e))
    st.markdown('### Existing build logs')
    for job in sorted(ART.glob('ui-*'),reverse=True)[:5]:
        with st.expander(job.name):
            p=job/'build.log'; st.code(p.read_text(encoding='utf-8',errors='replace')[-5000:] if p.exists() else 'No log yet')
            if (job/'agent'/'agent_definition.yaml').exists(): st.success('Agent definition exists; validate quality separately.')
    st.caption('Unattended mode uses conservative defaults. A created definition is not proof of a successful evaluation.')

elif page=='Evidence Atlas':
    hero('02 / EVIDENCE ATLAS','Every answer needs a source.','Trace provenance from original documents to verifiable evidence IDs. Inspect source excerpts instead of raw JSON.')
    manifest=data(folder,'document_manifest.json')
    passport=data(folder,'evidence_passport.json')
    ingestion=data(folder,'ingestion_report.json')
    if manifest is not None:
        st.markdown('### Source manifest')
        if isinstance(manifest,dict):
            docs=manifest.get('source_documents',manifest.get('documents',[]))
            if isinstance(docs,list) and docs: st.dataframe(docs,use_container_width=True,hide_index=True)
            else: st.json(manifest,expanded=False)
        elif isinstance(manifest,list): st.dataframe(manifest,use_container_width=True,hide_index=True)
    if passport is not None:
        entries=passport.get('evidence',passport.get('records',passport.get('evidence_records',[]))) if isinstance(passport,dict) else passport
        if not isinstance(entries,list): entries=[]
        st.metric('Evidence records',len(entries))
        term=st.text_input('Search source excerpts',placeholder='annual leave, approval, supplier...')
        filtered=[e for e in entries if isinstance(e,dict) and term.casefold() in json.dumps(e,ensure_ascii=False).casefold()]
        for e in filtered[:35]:
            title=source_ref(e) or e.get('evidence_id','Evidence record')
            with st.expander(title):
                st.caption('Evidence ID: '+str(e.get('evidence_id','—')))
                st.write(e.get('passage_text',e.get('text',e.get('quote','No text in this record.'))))
                if e.get('document_hash'): st.caption('SHA-256: '+str(e['document_hash']))
        if not entries: st.json(passport,expanded=False)
    if manifest is None and passport is None: fallback('Evidence Passport')
    if ingestion: 
        with st.expander('Ingestion health'): st.json(ingestion,expanded=False)
    if folder: download(folder,'evidence_passport.json')

elif page=='Neural Blueprint':
    hero('03 / NEURAL BLUEPRINT','Architecture, not just a prompt.','See the actual generated agent contract, scope, tool permissions and capability-to-evidence assessments.')
    req=data(folder,'requirements.json'); matrix=data(folder,'groundability_matrix.json')
    definition=locate(folder,'agent_definition.yaml')
    if req:
        st.markdown('### Structured intake')
        for k,v in req.items():
            if isinstance(v,(str,int,float)) and v: st.markdown(f'**{k.replace("_"," ").title()}** · {v}')
        with st.expander('Complete structured requirements'): st.json(req,expanded=False)
    if matrix:
        assessments=matrix.get('assessments',[]) if isinstance(matrix,dict) else []
        counts={x:sum(1 for a in assessments if a.get('support_status')==x) for x in ['SUPPORTED','PARTIALLY_SUPPORTED','UNSUPPORTED','UNCERTAIN']}
        a,b,c,d=st.columns(4)
        a.metric('Supported',counts['SUPPORTED']);b.metric('Partial',counts['PARTIALLY_SUPPORTED']);c.metric('Unsupported',counts['UNSUPPORTED']);d.metric('Uncertain',counts['UNCERTAIN'])
        st.markdown('### Groundability decisions')
        for a in assessments:
            with st.expander(f"{a.get('support_status','UNKNOWN')} · {a.get('requested_capability','Capability')}"):
                st.write(a.get('coverage_explanation','No rationale recorded.'))
                if a.get('identified_gap'): st.warning(a['identified_gap'])
                st.caption('Evidence: '+', '.join(a.get('supporting_evidence_ids',[])))
    if definition:
        st.markdown('### Generated agent definition')
        content=definition.read_text(encoding='utf-8',errors='replace')
        try:
            import yaml
            obj=yaml.safe_load(content)
            if isinstance(obj,dict):
                for field in ['name','description','role','scope','audience','grounding_policy']:
                    if obj.get(field): st.markdown(f'**{field.replace("_"," ").title()}** · {obj[field]}')
                if obj.get('supported_topics'): chips(obj['supported_topics'])
                if obj.get('tool_selection'): st.markdown('#### Authorized tool selection');st.dataframe(obj['tool_selection'],use_container_width=True)
        except Exception: pass
        with st.expander('Technical YAML contract'): st.code(content,language='yaml')
        st.download_button('Export agent definition',content,file_name='agent_definition.yaml')
    else: fallback('Agent definition')

elif page=='Simulation Lab':
    hero('04 / SIMULATION LAB','Challenge the agent.','Real generated test cases, independent judge outcomes and measured failure categories. No invented evaluation results.')
    val=data(folder,'eval_validation.json') or {};score=data(folder,'scorecard.json') or {};summary=score.get('summary',{})
    count=val.get('valid_count',0); minimum=val.get('minimum_required',20)
    a,b,c,d=st.columns(4)
    a.metric('Valid generated',count);b.metric('Required',minimum);c.metric('Passed',summary.get('passed_count','—'));d.metric('Unexecuted',summary.get('not_executed_count','—'))
    st.progress(min(1.0,count/max(1,minimum)))
    if val.get('complete') is not True: st.warning('Generation coverage incomplete. This run has not satisfied the 20-case requirement.')
    if summary:
        a,b,c=st.columns(3)
        a.metric('Failed',summary.get('failed_count',0));b.metric('Evaluation errors',summary.get('evaluation_error_count',0));c.metric('Pass rate',f"{summary['pass_rate']*100:.1f}%" if isinstance(summary.get('pass_rate'),(int,float)) else 'N/A')
        cases=score.get('cases',[])
        if cases: st.markdown('### Case-level judgment');st.dataframe(cases,use_container_width=True,hide_index=True)
    tests=data(folder,'generated_evals.json')
    if tests:
        with st.expander('Generated evaluation cases'): st.json(tests,expanded=False)
    if not val and not score: fallback('Evaluation scorecard')
    if folder: download(folder,'scorecard.json')

elif page=='Self-Healing Lab':
    hero('05 / SELF-HEALING LAB','Repair only what failed.','Critic-driven targeted changes with a maximum of three iterations. Show before/after measurements only where recorded.')
    a,b,c=st.columns(3)
    with a: card('Retrieval miss','Relevant source not retrieved or ranked poorly.','⌕')
    with b: card('Wrong refusal','Verified fact exists, but the agent abstains.','⊘')
    with c: card('Prompt or tool defect','Fix instructions, scope or authorized tool behavior.','⚙')
    report=data(folder,'trustgate_report.json')
    for name in ['optimization_log.json','optimization_history.json','iteration_logs.json','iteration_scorecard.json']:
        obj=data(folder,name)
        if obj:
            st.markdown('### '+name.replace('.json','').replace('_',' ').title())
            if isinstance(obj,list): st.dataframe(obj,use_container_width=True)
            elif isinstance(obj,dict):
                for k,v in obj.items():
                    if isinstance(v,list) and v and isinstance(v[0],dict): st.markdown('**'+k.replace('_',' ').title()+'**');st.dataframe(v,use_container_width=True)
                    elif isinstance(v,(str,int,float)): st.write(k.replace('_',' ').title()+':',v)
                with st.expander('Full optimizer trace'): st.json(obj,expanded=False)
    if report:
        with st.expander('Saved TrustGate report'): st.json(report,expanded=False)
    if not report and not any(data(folder,n) for n in ['optimization_log.json','optimization_history.json','iteration_logs.json']): st.info('No verified optimizer iterations in this workspace. Zero iterations must not be presented as three repairs.')

elif page=='TrustGate':
    hero('06 / TRUSTGATE','Trust is earned, not assumed.','Readiness is based on actual coverage, execution and unresolved failures — not a decorative green badge.')
    val=data(folder,'eval_validation.json') or {};score=data(folder,'scorecard.json') or {};summary=score.get('summary',{});report=data(folder,'trustgate_report.json')
    complete=(val.get('complete') is True and val.get('valid_count',0)>=20 and summary.get('total_cases',0)>=20 and summary.get('not_executed_count',0)==0 and summary.get('evaluation_error_count',0)==0)
    if complete: st.info('Coverage complete; review quality thresholds and unresolved failures before release.')
    else: st.error('UNVERIFIED · Missing or incomplete evaluation evidence. Do not claim deployment readiness.')
    a,b,c=st.columns(3)
    a.metric('Valid cases',val.get('valid_count','—'));b.metric('Not executed',summary.get('not_executed_count','—'));c.metric('Evaluation errors',summary.get('evaluation_error_count','—'))
    if report:
        st.markdown('### Saved readiness report')
        for k,v in report.items():
            if isinstance(v,(str,int,float,bool)): st.markdown(f'**{k.replace("_"," ").title()}** · {v}')
        with st.expander('Full audit report'): st.json(report,expanded=False)
    else: st.info('Select trustgate-current or optimizer-run-01 to inspect an existing saved report.')
    if folder: download(folder,'trustgate_report.json')

elif page=='Agent Playground':
    hero('07 / AGENT PLAYGROUND','Run the real agent.','Launch a grounded question through the generic CLI runner and inspect the actual answer, refusal and execution trace.')
    if folder and locate(folder,'agent_definition.yaml'):
        question=st.text_input('Ask a question','How many annual leave days do full-time shore employees receive?')
        st.caption('Local Ollama can be slow. A refusal is displayed honestly.')
        if st.button('Run grounded question',type='primary'):
            if question.strip():
                with st.spinner('Running local model and evidence verification...'):
                    try:
                        proc=subprocess.run([sys.executable,'-m','app','run-agent','--agent-dir',str(folder),'--question',question],cwd=ROOT,capture_output=True,text=True,timeout=180)
                        if proc.returncode: st.error('Runner failed');st.code((proc.stderr or proc.stdout)[-4000:])
                        else: st.code(proc.stdout,language='text')
                    except subprocess.TimeoutExpired: st.warning('The local model exceeded 180 seconds. No answer was fabricated.')
                    except OSError as e: st.error(str(e))
    else: st.info('Choose a blueprint workspace containing agent_definition.yaml, such as demo-shorecrew-v4.')

st.divider()
st.caption('NeuralForge · Powered by ForgeAI · OceanAI Jr. GenAI Engineer assignment · Evidence-first / Local execution')
