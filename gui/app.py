"""Slope-stability screening tool.  Start with:  streamlit run app.py   (from the gui folder)
Screening aid only: it does not replace limit-equilibrium or numerical analysis or site-specific judgement."""
import base64, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import numpy as np, pandas as pd, joblib, shap, streamlit as st
from lem import bishop_fs
FEATS = ["gamma", "c", "phi", "beta", "H", "ru"]
NAMES = {"gamma": "Unit weight, γ (kN/m³)", "c": "Cohesion, c (kPa)", "phi": "Friction angle, φ (°)", "beta": "Slope angle, β (°)", "H": "Slope height, H (m)", "ru": "Pore pressure ratio, ru (–)"}
HARD = {"gamma": (10., 35.), "c": (0., 500.), "phi": (0., 60.), "beta": (5., 85.), "H": (1., 1000.), "ru": (0., 1.)}
EX = {"Failed case (record 47)": [18.84, 14.36, 25, 20, 30.5, .45], "Stable case (record 109)": [19.97, 40.06, 30.02, 30, 15, .3], "High rock slope (record 113)": [25, 46, 35, 47, 443, .25]}

@st.cache_resource
def load():
    p = [q for q in (os.path.join(HERE, "slope_model.joblib"), os.path.join(HERE, "..", "slope_model.joblib")) if os.path.exists(q)][0]
    b = joblib.load(p); return b, shap.TreeExplainer(b["model"].named_steps["model"])
def distance(b, x):
    X = b["X"]; return float(np.sort(np.sqrt((((x-X)/X.std(0))**2).sum(1)))[:3].mean()/b["ad_limit"])
def assess(b, x, cut):
    x = np.asarray(x, float); X = b["X"]; pf = float(1-b["model"].predict_proba(x[None])[0, 1]); dist = distance(b, x)
    out = [NAMES[f] for f, v, lo, hi in zip(FEATS, x, X.min(0), X.max(0)) if v < lo-1e-9 or v > hi+1e-9]
    fs = bishop_fs(*x) if x[1]+x[2] > 0 else 0.; flag = pf >= cut
    if x[0] >= 24.5: v = "Not supported: no model detected any failure for unit weights of 24.5 kN/m³ or more - analyse directly"
    elif out or dist > 1: v = "Outside the applicability domain - analyse directly"
    elif flag: v = "Flagged as potentially unstable - detailed analysis required"
    elif fs < 1: v = "Conflict: model says stable but Bishop FS < 1 - detailed analysis required"
    else: v = "Not flagged - routine verification"
    return dict(pf=pf, dist=dist, out=out, fs=fs, flag=flag, verdict=v)


RED, GREEN, AMBER, BLUE = ("#E53935", "#B71C1C"), ("#2EAD4B", "#1B7A33"), ("#FB8C00", "#D95F00"), ("#1E88E5", "#0D47A1")
SYM = {"gamma": "Unit weight", "c": "Cohesion", "phi": "Friction angle", "beta": "Slope angle", "H": "Slope height", "ru": "Pore pressure ratio"}
UNIT = {"gamma": " kN/m³", "c": " kPa", "phi": "°", "beta": "°", "H": " m", "ru": ""}
CSS = """<style>
html, body, .stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp div {font-family: Arial, 'Liberation Sans', Helvetica, sans-serif}
header[data-testid="stHeader"] {display:none} .block-container {padding:0 1.6rem 1rem; max-width:1500px} .block-container>div {gap:.7rem}
.bar {background:linear-gradient(90deg,#0D2C54,#1565C0 60%,#00A6D6); color:#fff; margin:0 -1.6rem 6px; padding:15px 28px; font-size:27px; font-weight:700; box-shadow:0 3px 10px #0d2c5455}
.st-key-inputs {background:#fff; border-radius:14px; padding:0 18px 18px; box-shadow:0 2px 10px #0d2c5426; overflow:hidden; gap:.62rem}
.head {background:#0D2C54; color:#fff; font-size:17px; font-weight:700; margin:0 -18px 2px; padding:11px 18px}
.st-key-inputs label p {font-weight:700; font-size:14.5px; color:#10243E} .st-key-inputs input {font-size:17px; font-weight:700; color:#0D47A1}
.st-key-inputs div[data-baseweb="input"], .st-key-inputs div[data-baseweb="select"]>div {background:#EAF3FF; border:1.5px solid #90BDF0; border-radius:8px}
.st-key-inputs button {background:#D3E6FC} button[data-baseweb="tab"] p {font-size:16px; font-weight:700}
.verdict {border-radius:14px; color:#fff; padding:15px 24px; display:flex; align-items:center; gap:18px; box-shadow:0 3px 12px #0d2c5440}
.verdict b {font-size:30px; display:block; line-height:1.15} .verdict span {font-size:17px}
.card {background:#fff; border-radius:14px; padding:12px 16px; box-shadow:0 2px 10px #0d2c5426; height:236px; box-sizing:border-box} .card h4 {font-size:16px; margin:0; padding:0; color:#0D2C54; font-weight:700}
.tile {border-radius:14px; color:#fff; padding:13px 18px; height:112px; margin-bottom:12px; box-sizing:border-box; box-shadow:0 2px 10px #0d2c5433} .tile p {font-size:16px; font-weight:700; margin:0} .tile div {font-size:39px; font-weight:700; line-height:1.25}
.row {display:grid; grid-template-columns:255px 1fr; align-items:center; font-size:16px; margin-top:8px}
</style>"""
grad = lambda c: f"background:linear-gradient(120deg,{c[0]},{c[1]})"
def state(r, x):
    v = r["verdict"]
    if v.startswith("Not supported"): return AMBER, "!", "NOT SUPPORTED", "Rock slope (γ ≥ 24.5 kN/m³): analyse directly"
    if v.startswith("Outside"): return AMBER, "!", "OUTSIDE MODEL RANGE", "Analyse directly" + (": " + ", ".join(n.split(",")[0].lower() for n in r["out"]) if r["out"] else "")
    if v.startswith("Flagged"): return RED, "▲", "POTENTIALLY UNSTABLE", "Detailed analysis required"
    if v.startswith("Conflict"): return AMBER, "!", "CHECK REQUIRED", "Bishop FS is below 1"
    return GREEN, "✓", "NOT FLAGGED", "Routine verification"
def img(svg):
    svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" font-family="Arial, Liberation Sans, sans-serif" ', 1).replace('width="100%" height="188"', "")
    return f'<img style="width:100%;height:192px;object-fit:contain" src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}">'
def gauge(p, cut, col):
    pt = lambda q, r: (130-r*np.cos(np.pi*q), 128+-r*np.sin(np.pi*q))
    def arc(a, b, col): (x0, y0), (x1, y1) = pt(a, 92), pt(b, 92); return f'<path d="M{x0:.1f} {y0:.1f}A92 92 0 0 1 {x1:.1f} {y1:.1f}" fill="none" stroke="{col}" stroke-width="27"/>'
    nx, ny = pt(p, 74); (cx, cy), (dx, dy), (tx, ty) = pt(cut, 74), pt(cut, 110), pt(cut, 119)
    return ('<svg viewBox="0 0 260 188" width="100%" height="188">' + arc(0, cut, "#2EAD4B") + arc(cut, 1, "#E53935") + f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{dx:.1f}" y2="{dy:.1f}" stroke="#10243E" stroke-width="4"/>'
            f'<text x="{tx:.1f}" y="{ty:.1f}" font-size="13" font-weight="700" text-anchor="{"end" if cut < .45 else "middle" if cut < .55 else "start"}" fill="#10243E">{cut:.2f}</text><line x1="130" y1="128" x2="{nx:.1f}" y2="{ny:.1f}" stroke="#10243E" stroke-width="5" stroke-linecap="round"/><circle cx="130" cy="128" r="8" fill="#10243E"/>'
            f'<text x="38" y="147" font-size="13" text-anchor="middle" fill="#10243E">0</text><text x="222" y="147" font-size="13" text-anchor="middle" fill="#10243E">1</text><text x="130" y="178" font-size="37" font-weight="700" text-anchor="middle" fill="{col}">{p:.2f}</text></svg>')
def section(beta, H, col):
    t = np.tan(np.radians(beta)); w = min(170, 112/t); h = w*t; x0, y0 = 62+(170-w)/2, 158; x1, y1 = x0+w, y0-h; a = min(34, w*.6); ex, ey = x0+a*np.cos(np.radians(beta)), y0-a*np.sin(np.radians(beta)); lx = min(x1+38, 292)
    return (f'<svg viewBox="0 0 330 188" width="100%" height="188"><defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#E0A458"/><stop offset="1" stop-color="#8D5524"/></linearGradient></defs>'
            f'<path d="M8 {y0}L{x0:.1f} {y0}L{x1:.1f} {y1:.1f}L322 {y1:.1f}L322 182L8 182Z" fill="url(#g)"/><path d="M8 {y0}L{x0:.1f} {y0}L{x1:.1f} {y1:.1f}L322 {y1:.1f}" fill="none" stroke="{col}" stroke-width="5" stroke-linejoin="round"/>'
            f'<path d="M{x0:.1f} {y0}L{x0+a+14:.1f} {y0}M{x0+a:.1f} {y0}A{a} {a} 0 0 0 {ex:.1f} {ey:.1f}" fill="none" stroke="#fff" stroke-width="2.5"/><text x="{x0+a+18:.1f}" y="{y0+17}" font-size="16" font-weight="700" fill="#fff">β = {beta:g}°</text>'
            f'<line x1="{lx:.1f}" y1="{y1+4:.1f}" x2="{lx:.1f}" y2="{y0}" stroke="#fff" stroke-width="2.5"/><path d="M{lx-6:.1f} {y1+4:.1f}h12M{lx-6:.1f} {y0}h12" stroke="#fff" stroke-width="2.5"/><text x="{min(x1+10, 322):.1f}" y="{max(y1-11, 16):.1f}" font-size="16" font-weight="700" fill="#10243E" text-anchor="{"start" if x1 < 235 else "end"}">H = {H:g} m</text></svg>')
def bars(v, x):
    o = np.argsort(-np.abs(v)); m = np.abs(v).max() or 1; out = []
    for i in o:
        w, neg = 38*abs(v[i])/m, v[i] < 0; col = grad(RED if neg else GREEN); num = f"{v[i]:+.3f}".replace("-", "−")
        out.append(f'<div class="row"><div><b>{SYM[FEATS[i]]}</b>&nbsp; {x[i]:g}{UNIT[FEATS[i]]}</div><div style="position:relative;height:24px;background:#F1F6FC;border-radius:4px"><div style="position:absolute;top:0;height:24px;width:{w:.1f}%;{"right" if neg else "left"}:50%;{col};border-radius:4px"></div><div style="position:absolute;left:50%;top:-4px;height:32px;width:2px;background:#10243E"></div><div style="position:absolute;top:2px;font-weight:700;{"right" if neg else "left"}:calc({50+w:.1f}% + 8px)">{num}</div></div></div>')
    return '<div class="card" style="height:auto;padding-bottom:16px"><div style="display:flex;justify-content:space-between"><h4>Effect of each input (SHAP)</h4><div style="font-size:15px;font-weight:700"><span style="color:#C62828">◀ failed</span> &nbsp;|&nbsp; <span style="color:#1B7A33">stable ▶</span></div></div>' + "".join(out) + "</div>"

if __name__ == "__main__":
    st.set_page_config(page_title="Slope stability screening", layout="wide", initial_sidebar_state="collapsed"); b, ex = load()
    st.html(CSS); st.html('<div class="bar">Slope Stability Screening</div>')
    left, right = st.columns([1, 3], gap="medium")
    with left, st.container(key="inputs"):
        st.html('<div class="head">Input</div>'); pick = st.selectbox("Example", list(EX)); x = []
        for f, v in zip(FEATS, EX[pick]):
            lo, hi = HARD[f]; x.append(st.number_input(NAMES[f].replace(" (–)", ""), lo, hi, float(v), step=.01 if f in ("ru", "gamma") else .5, format="%.2f", key=f"{pick}-{f}"))
        R = st.selectbox("Cost ratio (missed failure : false alarm)", list(b["cutoffs"]), index=2, format_func=lambda r: f"{r} : 1"); cut = b["cutoffs"][R]
    with right:
        one, many = st.tabs(["Single slope", "Batch (CSV)"])
    with one:
        r = assess(b, x, cut); col, ic, big, small = state(r, x)
        st.html(f'<div class="verdict" style="{grad(col)}"><div style="font-size:42px;font-weight:700">{ic}</div><div><b>{big}</b><span>{small}</span></div></div>')
        a, m, t = st.columns([1.05, 1.35, .9], gap="small")
        a.html(f'<div class="card"><h4>Failure probability</h4>{img(gauge(r["pf"], cut, col[1]))}</div>'); m.html(f'<div class="card"><h4>Slope section</h4>{img(section(x[3], x[4], col[0]))}</div>')
        t.html(f'<div class="tile" style="{grad(BLUE if r["fs"] >= 1 else RED)}"><p>Bishop FS</p><div>{r["fs"]:.2f}</div></div><div class="tile" style="{grad(("#8E44AD", "#5B2C83") if r["dist"] <= 1 else AMBER)};margin:0"><p>Distance to data</p><div>{r["dist"]:.2f}</div></div>')
        v = np.array(ex.shap_values(np.array([x]))); st.html(bars((v[..., 1] if v.ndim == 3 else v)[0], x))
        st.caption("Screening aid only. Not a substitute for stability analysis.")
    with many:
        st.write("Columns: "+", ".join(FEATS)); up = st.file_uploader("CSV file", type="csv")
        if up is not None:
            t = pd.read_csv(up); miss = [f for f in FEATS if f not in t]
            if miss: st.error("Missing columns: "+", ".join(miss))
            elif t[FEATS].apply(pd.to_numeric, errors="coerce").isna().any().any(): st.error("Every input must be numeric and non-empty.")
            else:
                q = pd.DataFrame([assess(b, v, cut) for v in t[FEATS].values]); t["P_failed"], t["Bishop_FS"], t["AD_distance"], t["Assessment"] = q.pf.round(3), q.fs.round(2), q.dist.round(2), q.verdict
                st.dataframe(t); st.download_button("Download results", t.to_csv(index=False).encode(), "screening_results.csv")
