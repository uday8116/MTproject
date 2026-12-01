"""Small demo: type or pick symptoms, get the top-5 diseases with explanations.

Run:  streamlit run app/demo.py
Research prototype only. Not for medical use.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rarexai.demo_core import load_explainer, parse_term_ids, search_terms  # noqa: E402
from rarexai.explain import render_text  # noqa: E402

st.set_page_config(page_title="Rare disease explainer", layout="wide")
st.title("Explainable rare disease suggestions")
st.warning("Research prototype. It is not a medical device and must not be used to diagnose anyone. "
           "On unseen patients the correct disease is ranked first only about 4 times in 10.")


@st.cache_resource(show_spinner="Loading ontology, disease knowledge and model ...")
def get():
    return load_explainer()


explainer, onto = get()
if "terms" not in st.session_state:
    st.session_state.terms, st.session_state.absent = [], []

left, right = st.columns([1, 2])
with left:
    st.subheader("1. Add symptoms")
    q = st.text_input("Search a symptom by name (for example: seizure)")
    for term, name in search_terms(onto.names, q):
        c1, c2 = st.columns(2)
        c1.write(f"{name} ({term})")
        if c2.button("present", key=f"p{term}"):
            st.session_state.terms = list(dict.fromkeys(st.session_state.terms + [term]))
        if c2.button("absent", key=f"a{term}"):
            st.session_state.absent = list(dict.fromkeys(st.session_state.absent + [term]))
    pasted = st.text_input("Or paste HPO ids (comma separated)")
    if st.button("Add pasted ids") and pasted:
        ok, bad = parse_term_ids(pasted, onto.names)
        st.session_state.terms = list(dict.fromkeys(st.session_state.terms + ok))
        if bad:
            st.error("Unknown ids: " + ", ".join(bad))
    st.write("**Present:** " + (", ".join(onto.names[t] for t in st.session_state.terms) or "none yet"))
    st.write("**Doctor says absent:** " + (", ".join(onto.names[t] for t in st.session_state.absent) or "none"))
    if st.button("Clear all"):
        st.session_state.terms, st.session_state.absent = [], []
        st.rerun()

with right:
    st.subheader("2. Top 5 diseases and why")
    if not st.session_state.terms:
        st.info("Add at least one symptom.")
    else:
        if len(st.session_state.terms) > 12:
            st.caption("More than 12 symptoms: values are estimated from random orders and may take a while.")
        with st.spinner("Explaining ..."):
            result = explainer.explain(st.session_state.terms, st.session_state.absent)
        st.code(render_text(result, onto.names), language=None)
        st.caption("'Supports' and 'pulls down' are Shapley values of the model score; they add up exactly. "
                   "They describe what the model did, not medical truth.")
