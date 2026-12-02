"""Demo: add symptoms, get the top-5 diseases with explanations (redesigned UI).

Run:  streamlit run app/demo.py
Research prototype only. Not for medical use.
"""
import csv
import html
import io
import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rarexai.demo_core import load_explainer  # noqa: E402
from rarexai.explain import _how  # noqa: E402

st.set_page_config(page_title="RareGenXAI · Rare disease explainer", page_icon="🧬", layout="wide")

CSS = """
<style>
:root{--surface:#111b2b;--surface2:#142135;--edge:#263548;--text:#eaf0f7;--muted:#96a4b8;
--mint:#52e5c5;--mint2:#21bfa4;--amber:#eecb83;--red:#f08a8a}
.stApp{background:radial-gradient(ellipse 50% 25% at 94% 0%,#14233669,transparent 70%),#080f1b}
[data-testid="stSidebar"]{background:#0c1523;border-right:1px solid #1f2b3d}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:2rem;max-width:1280px}
html,body,.stApp,.stApp p,.stApp li,.stApp label,.stApp input,.stApp textarea,.stApp button,.stMarkdown,[data-baseweb="select"]{font-size:17px!important;line-height:1.55}
.stApp h2{font-size:2rem!important}
[data-testid="stSidebar"]{min-width:370px!important;width:370px!important}
[data-testid="stSidebar"] .stButton button{min-height:2.7rem}
[data-testid="stMetricValue"]{font-size:2.3rem!important}
[data-testid="stDataFrame"]{font-size:16px}
[data-baseweb="tab"]{font-size:17px!important;padding:10px 16px!important}
.card{padding:22px 24px 16px;margin-bottom:14px}
.row{margin:10px 0}.miss{padding:9px 0}
.brand{display:flex;align-items:center;gap:12px;margin-bottom:6px}
.brand-mark{height:42px;width:42px;display:grid;place-items:center;border-radius:13px;font-size:25px;
 background:linear-gradient(145deg,#244f50,#17332e);border:1px solid #3b796e}
.brand b{font-size:24px;color:#fff;letter-spacing:-.6px}.brand b span{color:var(--mint)}
.eyebrow{color:var(--mint);font-size:13px;font-weight:800;letter-spacing:2px;margin-bottom:4px}
.hero h1{font-size:3rem;line-height:1.1;margin:0 0 .5rem;padding:0;color:#fff}
.hero h1 em{color:var(--mint);font-style:normal}
.hero p{color:var(--muted);max-width:720px;margin:0 0 1rem}
.notice{background:#2a2412;border:1px solid #5b4d22;color:var(--amber);border-radius:12px;
 padding:10px 14px;font-size:15px;margin-bottom:1.2rem}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 10px}
.chip{border-radius:999px;padding:3px 11px;font-size:14px;border:1px solid var(--edge);background:var(--surface2)}
.chip.p{border-color:#2f7d70;color:var(--mint)}.chip.a{border-color:#7a4545;color:var(--red)}
.card{background:var(--surface);border:1px solid var(--edge);border-radius:16px;padding:18px 20px 14px;margin-bottom:6px}
.card.top{border-color:#2f7d70;box-shadow:0 0 0 1px #2f7d7044,0 8px 30px #0bd6b110}
.card-head{display:flex;justify-content:space-between;gap:14px;align-items:flex-start}
.rank{width:34px;height:34px;flex:0 0 34px;border-radius:10px;display:grid;place-items:center;font-weight:800;
 background:#123b3a;color:var(--mint);border:1px solid #2f7d70}
.card h3{margin:0;font-size:21px;color:#fff;line-height:1.3}
.did{color:var(--muted);font-size:14px;margin-top:2px}
.score{text-align:right;white-space:nowrap}.score b{font-size:25px;color:var(--mint)}
.score small{display:block;color:var(--muted);font-size:13px}
.badges{margin-top:10px;display:flex;gap:6px;flex-wrap:wrap}
.badge{font-size:13px;padding:2px 9px;border-radius:999px;background:#123b3a;color:var(--mint);font-weight:600}
.badge.neg{background:#3a1d1d;color:var(--red)}.badge.amb{background:#2a2412;color:var(--amber)}
.sec{color:#8aa0b8;font-size:13px;font-weight:800;letter-spacing:1.6px;margin:14px 0 6px}
.row{display:grid;grid-template-columns:minmax(150px,1.1fr) 1.2fr 64px;gap:12px;align-items:center;margin:7px 0}
.row .t{font-size:16px;color:var(--text)}.row .why{color:var(--muted);font-size:14px;margin-top:1px}
.bar{height:8px;border-radius:99px;background:#1b2a3c;overflow:hidden}
.bar i{display:block;height:100%;border-radius:99px}
.bar.pos i{background:linear-gradient(90deg,var(--mint2),var(--mint))}.bar.neg i{background:var(--red)}
.val{text-align:right;font-variant-numeric:tabular-nums;font-size:15px}
.val.pos{color:var(--mint)}.val.neg{color:var(--red)}
.miss{display:flex;justify-content:space-between;gap:10px;padding:7px 0;border-bottom:1px solid #1b2a3c;font-size:15px}
.miss span{color:var(--muted)}
.foot{color:var(--muted);font-size:14px;margin-top:1.5rem}
.empty{border:1px dashed var(--edge);border-radius:16px;padding:44px 20px;text-align:center;color:var(--muted)}
.empty div{font-size:37px;margin-bottom:6px}
.how{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:6px}
.how div{background:var(--surface);border:1px solid var(--edge);border-radius:14px;padding:14px 16px;font-size:16px}
.how b{display:block;color:var(--mint);font-size:14px;letter-spacing:1.5px;margin-bottom:4px}
.plain{background:var(--surface2);border-radius:10px;padding:9px 12px;margin-top:10px;font-size:15px}
.caution{color:var(--amber);font-size:14px;margin-top:8px}
@media(max-width:800px){.how{grid-template-columns:1fr}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
e = html.escape
LIGHT = """<style>
:root{--surface:#fff;--surface2:#eef3f9;--edge:#d3dde9;--text:#16202e;--muted:#5c6b7e;--mint:#0b8f78;--mint2:#0fa58a;--amber:#8a6a12;--red:#c0392b}
.stApp{background:#f4f7fb!important}
[data-testid="stSidebar"]{background:#fff!important;border-right:1px solid #d3dde9}
.stApp,.stApp p,.stApp label,.stApp li,.stApp h1,.stApp h2,.stApp h3,.card h3,.brand b,.hero h1,.row .t,.stMarkdown{color:#16202e!important}
.hero h1 em,.eyebrow,.score b,.brand b span{color:#0b8f78!important}
.hero p,.did,.why,.score small,.foot,.miss span,.sec{color:#5c6b7e!important}
.rank,.badge{background:#dff5ef;color:#0b6e5c}.card.top{border-color:#0b8f78}
.badge.neg{background:#fde8e6;color:#c0392b}.badge.amb{background:#fbf1d6;color:#8a6a12}
.notice{background:#fbf1d6;border-color:#e3cd82;color:#6f5410!important}.notice *{color:#6f5410!important}
.stButton button,.stDownloadButton button,[data-testid="stFileUploader"] section,[data-testid="stFileUploader"] button{background:#fff!important;border:1px solid #d3dde9!important;color:#16202e!important}
[data-baseweb="select"]>div,[data-baseweb="select"] div[class],[data-baseweb="input"],[data-baseweb="base-input"],[data-testid="stExpander"] details{background:#fff!important;border-color:#d3dde9!important}
[data-baseweb="select"] *,[data-baseweb="base-input"] *{color:#16202e!important;background-color:#fff!important}
[data-testid="stMetricValue"],[data-testid="stMetricLabel"],[data-testid="stCaptionContainer"]{color:#16202e!important}
[data-testid="stSelectbox"] div,[data-testid="stMultiSelect"] div,[data-testid="stTextInput"] div{background-color:#fff!important;color:#16202e!important}
[data-testid="stTabs"] button[kind],[data-baseweb="tab-list"] div{background-color:transparent!important}
input::placeholder,textarea::placeholder{color:#5c6b7e!important;opacity:1!important;-webkit-text-fill-color:#5c6b7e!important}
.bar{background:#e3eaf3}.miss{border-color:#e3eaf3}.chip{background:#eef3f9}.empty,.how{background:#fff}
</style>"""
if st.session_state.get("light"):
    st.markdown(LIGHT, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading ontology, disease knowledge and model ...")
def get():
    return load_explainer()


explainer, onto = get()
if "terms" not in st.session_state:
    st.session_state.terms, st.session_state.absent = [], []
S = st.session_state


def snap():
    S.setdefault("hist", []).append((list(S.terms), list(S.absent)))
    S.hist = S.hist[-30:]


def undo():
    if S.get("hist"):
        S.terms, S.absent = S.hist.pop()


def clear_all():
    snap()
    S.update(terms=[], absent=[])


def add(kind, term):
    snap()
    other = "absent" if kind == "terms" else "terms"
    S[other] = [t for t in S[other] if t != term]
    S[kind] = list(dict.fromkeys(S[kind] + [term]))


@st.cache_data(show_spinner=False)
def symptom_labels() -> dict:
    """Autocomplete entries: every HPO symptom name, plus its synonyms (shown as 'synonym → name')."""
    import re
    out, cur = {}, None
    for line in (Path(__file__).resolve().parents[1] / "data" / "hp.obo").read_text().splitlines():
        if line.startswith("id: HP:"):
            cur = line[4:].strip()
        elif line.startswith("synonym:") and cur in onto.names:
            m = re.match(r'synonym: "(.+?)"', line)
            if m and m.group(1).lower() != onto.names[cur].lower():
                out[f"{m.group(1)}  →  {onto.names[cur]}"] = cur
    for t, n in onto.names.items():
        if t.startswith("HP:"):
            out[n] = t
    return dict(sorted(out.items(), key=lambda kv: (len(kv[0]), kv[0].lower())))


@st.cache_data(show_spinner=False)
def disease_options() -> list:
    kb = explainer.kb
    return sorted(f"{kb.disease_names.get(d, d)} ({d})" for d in kb.diseases)


def plain_sentence(d, n_symptoms) -> str:
    """One plain-English sentence per disease, built only from the explanation fields."""
    if d.supporting:
        best = d.supporting[0].name
        txt = (f"{d.disease_name} is ranked #{d.rank}. {len(d.supporting)} of the {n_symptoms} symptoms "
               f"count in its favour, mostly “{best}”.")
    else:
        txt = f"{d.disease_name} is ranked #{d.rank}, but none of the entered symptoms clearly supports it."
    if d.missing:
        txt += " Symptoms usually seen in this disease that are not recorded: " + ", ".join(
            m.name for m in d.missing[:3]) + "."
    return txt


def pick_add(kind, term):
    add(kind, term)
    st.session_state.pick = None


def remove(term):
    snap()
    S.terms = [t for t in S.terms if t != term]
    S.absent = [t for t in S.absent if t != term]


# ---------------------------------------------------------------- sidebar: input
with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-mark">🧬</div><b>RareGen<span>XAI</span></b></div>'
                '<div class="eyebrow">PATIENT SYMPTOMS</div>', unsafe_allow_html=True)
    st.toggle("Light mode", key="light", help="Switch between the dark and light look")
    labels = symptom_labels()
    pick = st.selectbox("Search a symptom", list(labels), index=None, key="pick",
                        placeholder="Start typing, e.g. seiz…",
                        help="Suggestions come from HPO symptom names and synonyms and filter as you type.")
    if pick:
        term = labels[pick]
        st.markdown(f"<span style='font-size:15px'>{e(onto.names[term])} <span style='color:#96a4b8'>({term})</span></span>",
                    unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.button("+ Present", key="addp", use_container_width=True, on_click=pick_add, args=("terms", term))
        c2.button("− Absent", key="adda", use_container_width=True, on_click=pick_add, args=("absent", term),
                  help="Doctor checked: absent")
    if st.button("Load example symptoms", use_container_width=True,
                 help="Fictional example: seizure, hypotonia, global developmental delay"):
        for t in ("HP:0001250", "HP:0001252", "HP:0001263"):
            add("terms", t)
    with st.expander("Add by HPO id"):
        id_labels = {f"{t} · {n}": t for n, t in symptom_labels().items() if "→" not in n}
        chosen = st.multiselect("HPO ids", list(id_labels), key="idpick",
                                placeholder="Type an id such as HP:0001250 or a name",
                                label_visibility="collapsed")
        if st.button("Add ids") and chosen:
            for c in chosen:
                add("terms", id_labels[c])
            st.session_state.idpick = []
            st.rerun()
    st.markdown('<div class="sec">SELECTED</div>', unsafe_allow_html=True)
    if not S.terms and not S.absent:
        st.caption("Nothing yet. Use + for a symptom the patient has and − for one the doctor found absent.")
    for kind, label in (("terms", "present"), ("absent", "absent")):
        for t in S[kind]:
            c0, c1 = st.columns([6, 1])
            cls = "p" if kind == "terms" else "a"
            c0.markdown(f'<span class="chip {cls}">{e(onto.names[t])} · {label}</span>', unsafe_allow_html=True)
            c1.button("✕", key=f"r{kind}{t}", on_click=remove, args=(t,), help="Remove")
    if S.terms or S.absent:
        c1, c2 = st.columns(2)
        c1.button("Undo", on_click=undo, disabled=not S.get("hist"), use_container_width=True,
                  help="Undo the last change to the symptom list")
        c2.button("Clear all", on_click=clear_all, use_container_width=True)
    with st.expander("Save or load a case"):
        st.download_button("Save this case (JSON)", json.dumps({"present": S.terms, "absent": S.absent}),
                           "case.json", "application/json", disabled=not S.terms, use_container_width=True)
        up = st.file_uploader("Load a saved case", type="json", label_visibility="collapsed")
        if up is not None and st.button("Load this file", use_container_width=True):
            try:
                data = json.loads(up.getvalue())
                ok = lambda L: [t for t in L if isinstance(t, str) and t in onto.names]
                snap()
                S.terms, S.absent = ok(data.get("present", [])), ok(data.get("absent", []))
                st.rerun()
            except Exception:
                st.error("That file is not a case saved by this app.")

# ---------------------------------------------------------------- main
st.markdown(
    '<div class="hero"><div class="eyebrow">EXPLAINABLE RARE DISEASE RANKING</div>'
    '<h1>Rare diseases.<br><em>Clearer evidence.</em></h1>'
    '<p>Enter a patient’s symptoms as HPO terms. The model suggests the five most likely rare genetic '
    'diseases and shows which symptoms support each one and which expected symptoms are missing.</p></div>'
    '<div class="notice">Research prototype. Not a medical device; do not use it to diagnose anyone or enter '
    'identifiable patient data. On unseen patients the correct disease is ranked first only about 4 times in 10.</div>',
    unsafe_allow_html=True)

result = None
if S.terms:
    if len(S.terms) > 12:
        st.caption("More than 12 symptoms: values are estimated from random orders and may take a while.")
    with st.spinner("Explaining ..."):
        try:
            result = explainer.explain(S.terms, S.absent)
        except Exception as exc:  # keep the page usable
            st.error(f"Could not rank these symptoms ({exc}). Try removing the last symptom you added.")

tab_dx, tab_cmp, tab_dis, tab_eval, tab_about = st.tabs(
    ["Diagnose", "Compare", "Disease explorer", "Evaluation", "About and limits"])

with tab_dx:
    if not S.terms:
        st.markdown('<div class="empty"><div>🔍</div><b>Add at least one symptom to start</b></div>'
                    '<div class="how"><div><b>STEP 1</b>Search a symptom in the left panel and press <i>+ Present</i> '
                    '(or <i>− Absent</i> if the doctor checked and it is not there). Or press <i>Load example symptoms</i>.</div>'
                    '<div><b>STEP 2</b>The model lists the 5 most likely rare diseases, best first.</div>'
                    '<div><b>STEP 3</b>Each card shows which symptoms support the disease and which common symptoms are '
                    'missing. Use the Compare tab to put two diseases side by side.</div></div>',
                    unsafe_allow_html=True)
    elif result is not None:

        chips = "".join(f'<span class="chip p">{e(onto.names[t])}</span>' for t in S.terms)
        chips += "".join(f'<span class="chip a">not {e(onto.names[t])}</span>' for t in S.absent)
        st.markdown(f'<div class="eyebrow">ANALYSIS INPUT</div><div class="chips">{chips}</div>', unsafe_allow_html=True)

        st.markdown('<div class="eyebrow" style="margin-top:14px">ANALYSIS OUTPUT</div>'
                    '<h2 style="margin:0 0 10px;color:#fff">Top 5 candidate diseases</h2>', unsafe_allow_html=True)


        def contrib_rows(items, sign):
            if not items:
                return ""
            mx = max(abs(c.value) for c in items) or 1.0
            out = ""
            for c in items:
                w = max(4, round(100 * abs(c.value) / mx))
                out += (f'<div class="row"><div><div class="t">{e(c.name)}</div><div class="why">{e(_how(c))}</div></div>'
                        f'<div class="bar {sign}"><i style="width:{w}%"></i></div>'
                        f'<div class="val {sign}">{c.value:+.2f}</div></div>')
            return out


        for d in result.diseases[:5]:
            badges = f'<span class="badge">{len(d.supporting)} supporting</span>'
            if d.opposing:
                badges += f'<span class="badge neg">{len(d.opposing)} pull down</span>'
            if d.unexplained:
                badges += f'<span class="badge amb">{len(d.unexplained)} unexplained</span>'
            if d.missing:
                badges += f'<span class="badge amb">{len(d.missing)} expected missing</span>'
            body = ""
            if d.supporting:
                body += '<div class="sec">SYMPTOMS THAT SUPPORT IT</div>' + contrib_rows(d.supporting[:5], "pos")
            if d.opposing:
                body += '<div class="sec">SYMPTOMS THAT PULL THE SCORE DOWN</div>' + contrib_rows(d.opposing[:5], "neg")
            if d.unexplained:
                body += '<div class="sec">NOT EXPLAINED BY THIS DISEASE</div>' + "".join(
                    f'<div class="miss"><div>{e(c.name)}</div><span>{e(_how(c))}</span></div>' for c in d.unexplained[:5])
            if d.missing:
                body += '<div class="sec">EXPECTED SYMPTOMS THAT ARE MISSING (MOST COMMON FIRST)</div>' + "".join(
                    f'<div class="miss"><div>{e(s.name)}</div><span>{e(s.frequency_text)} · '
                    f'{"doctor checked: absent" if s.status == "checked and absent" else "not recorded"}</span></div>'
                    for s in d.missing[:5])
            caution = ("Only %d symptom%s entered, so this ranking is weak; add more if you can. "
                       % (len(S.terms), "" if len(S.terms) == 1 else "s") if len(S.terms) < 3 else "")
            caution += "Scores rank diseases; they are not probabilities."
            body += f'<div class="plain">{e(plain_sentence(d, len(S.terms)))}</div><div class="caution">⚠ {e(caution)}</div>'
            st.markdown(
                f'<div class="card {"top" if d.rank == 1 else ""}"><div class="card-head">'
                f'<div style="display:flex;gap:12px"><div class="rank">{d.rank}</div><div><h3>{e(d.disease_name)}</h3>'
                f'<div class="did">{e(d.disease_id)}</div></div></div>'
                f'<div class="score"><b>{d.score:.2f}</b><small>model score</small></div></div>'
                f'<div class="badges">{badges}</div>'
                f'<div class="did" style="margin-top:8px">Score without any symptoms: {d.score_without_symptoms:.2f}. '
                f'The values below add up to the difference ({e(d.method)}).</div>{body}</div>',
                unsafe_allow_html=True)

        rows = [[d.rank, d.disease_id, d.disease_name, round(d.score, 4),
                 "; ".join(f"{c.name} ({c.value:+.3f})" for c in d.supporting),
                 "; ".join(f"{c.name} ({c.value:+.3f})" for c in d.opposing),
                 "; ".join(s.name for s in d.missing)] for d in result.diseases[:5]]
        header = ["rank", "disease_id", "disease_name", "model_score", "supporting_symptoms",
                  "opposing_symptoms", "missing_expected_symptoms"]
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(header)
        for r in rows:  # neutralise spreadsheet formulas in text cells
            w.writerow([("'" + str(x)) if isinstance(x, str) and x[:1] in "=+-@" else x for x in r])
        c1, c2, _ = st.columns([1, 1, 3])
        c1.download_button("Download CSV", buf.getvalue(), "top5_candidates.csv", "text/csv")
        c2.download_button("Download JSON", json.dumps(result.to_dict(), indent=2), "top5_candidates.json",
                           "application/json")
        st.markdown('<div class="foot">“Supports” and “pulls down” are Shapley values of the model score; they add up '
                    'exactly. They describe what the model did, not medical truth. Scores are not probabilities.</div>',
                    unsafe_allow_html=True)

with tab_dis:
    st.markdown('<div class="eyebrow">KNOWLEDGE BASE</div><h2 style="margin:0 0 10px;color:#fff">Disease explorer</h2>',
                unsafe_allow_html=True)
    kb = explainer.kb
    pick_d = st.selectbox("Search a disease by name or id", disease_options(), index=None, key="dpick",
                          placeholder="Start typing, e.g. Rett or OMIM:312750")
    if pick_d:
        pick = pick_d.rsplit("(", 1)[1].rstrip(")")
        g = kb.annotations[kb.annotations["disease_id"] == pick]
        st.caption(f"{g['hpo_id'].nunique()} annotated symptoms (from the HPO annotation file).")
        g = g.assign(symptom=g["hpo_id"].map(lambda t: onto.names.get(t, t)))
        st.dataframe(g[["hpo_id", "symptom"]].drop_duplicates("hpo_id"),
                     use_container_width=True, hide_index=True)

with tab_about:
    st.markdown("""
**What this is.** An M.Tech research prototype. It ranks rare genetic diseases from HPO symptoms with a LightGBM
re-ranker and explains each ranking with symptom-level Shapley values.

**How to read an explanation**
- *Supports / pulls down*: how much each recorded symptom moved the model score. The values add up exactly to
  (score with all symptoms) minus (score with none).
- *Not explained*: symptoms the disease has nothing close to in the HPO tree.
- *Expected symptoms missing*: symptoms reported in at least half of the disease's patients that this patient lacks.

**Limits.** Scores are not probabilities. The model is not clinically validated; on held-out papers the correct
disease is ranked first about 4 times in 10 (see the project README for the exact numbers and intervals).
Explanations describe the model, not the biology. Do not enter identifiable patient data.
""")

with tab_cmp:
    st.markdown('<div class="eyebrow">SIDE BY SIDE</div><h2 style="margin:0 0 10px">Compare two diseases</h2>',
                unsafe_allow_html=True)
    if result is None:
        st.info("Add symptoms first. Then pick two of the top 5 diseases here to compare their evidence.")
    else:
        opts = {f"{d.rank}. {d.disease_name}": d for d in result.diseases[:5]}
        names = list(opts)
        c1, c2 = st.columns(2)
        a = c1.selectbox("First disease", names, index=0)
        b = c2.selectbox("Second disease", names, index=min(1, len(names) - 1))
        for col, key in ((c1, a), (c2, b)):
            d = opts[key]
            sup = contrib_rows(d.supporting[:5], "pos") or "<div class='did'>None</div>"
            opp = contrib_rows(d.opposing[:5], "neg")
            mis = "".join(f'<div class="miss"><div>{e(m.name)}</div><span>{e(m.frequency_text)}</span></div>'
                          for m in d.missing[:5]) or "<div class='did'>None</div>"
            col.markdown(
                f'<div class="card"><h3>{e(d.disease_name)}</h3><div class="did">{e(d.disease_id)} · score {d.score:.2f}</div>'
                f'<div class="sec">SUPPORTING SYMPTOMS</div>{sup}'
                + (f'<div class="sec">PULLING THE SCORE DOWN</div>{opp}' if opp else "")
                + f'<div class="sec">EXPECTED BUT MISSING</div>{mis}</div>', unsafe_allow_html=True)

with tab_eval:
    import pandas as pd
    st.markdown('<div class="eyebrow">HOW WELL DOES IT WORK?</div><h2 style="margin:0 0 10px">Evaluation results</h2>',
                unsafe_allow_html=True)
    try:
        m = pd.read_csv(Path(__file__).resolve().parents[1] / "results" / "phase7b_test_metrics.csv").set_index("step")
        base, final = m.loc["Phase 3 baseline"], m.loc["New model, step C (second test use)"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Top-1, our model", f"{final.top1:.1%}", f"{100*(final.top1 - base.top1):+.1f} points vs baseline")
        c2.metric("Top-5, our model", f"{final.top5:.1%}", f"{100*(final.top5 - base.top5):+.1f} points vs baseline")
        c3.metric("Top-1, baseline", f"{base.top1:.1%}")
        c4.metric("Top-5, baseline", f"{base.top5:.1%}")
        st.caption("Top-1: the correct disease is ranked first. Top-5: it is among the first five. "
                   "Tested on 2,073 patients from 373 papers the model never saw (leave-one-paper-out).")
        st.dataframe(m.reset_index()[["step", "top1", "top1_ci", "top5", "top5_ci", "MRR"]],
                     use_container_width=True, hide_index=True)
    except Exception:
        st.warning("Result file results/phase7b_test_metrics.csv was not found.")
    st.markdown("""
**Read these numbers carefully.** The 95% intervals are wide, because the test set has only 373 papers.
The test split was used twice (once for the first model, once after the accuracy improvement), and both results are
reported. On the outside RareBench check the improved model was not better than the first one, so the gain may not
carry over to other kinds of patients. Details are in the project README and the phase documents.

**This is a research tool, not a medical device.** It must not be used to diagnose, treat or decide care for anyone.
""")
