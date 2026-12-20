from html import escape
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(page_title="RatePredictr | Restaurant Rating Predictor", page_icon="⭐", layout="wide")

st.html("""
<style>
.stApp {
  --rp-text: #162031; --rp-muted: #4b5769; --rp-border: #dce1e9;
  color:var(--rp-text);
  background:radial-gradient(ellipse at 50% 5%,#fff 0%,#f1f4f8 67%,#e7ecf2 100%);
}
[data-testid="stHeader"] {background:transparent}
[data-testid="stMainBlockContainer"] {max-width:1160px;padding:3.5rem 1.25rem 2.4rem}
.rp-header {
  display:flex;align-items:center;justify-content:space-between;gap:1rem;
  padding:.85rem 1.2rem;background:#fff;border:1px solid var(--rp-border);
  border-radius:16px;box-shadow:0 8px 24px #2338570a;
}
.rp-brand {display:flex;align-items:center;gap:.6rem;font-size:1.17rem;font-weight:780;letter-spacing:-.04em}
.rp-logo {display:grid;place-items:center;width:30px;height:30px;color:white;border-radius:8px;
  background:linear-gradient(135deg,#6955ce,#ed9263);font-size:1.05rem}
.rp-nav {display:flex;gap:1.3rem;font-size:.86rem}
.rp-nav a {color:#364254;text-decoration:none}
.rp-nav a:hover,.rp-nav a:focus-visible {text-decoration:underline}
.st-key-rp_form,.st-key-rp_results {background:#fff!important;border:1px solid var(--rp-border)!important;
  border-radius:16px!important;padding:1.2rem!important;box-shadow:0 2px 4px #27364e0c,0 10px 30px #31496708}
.rp-title {margin:0!important;padding:0!important;color:#111b2d!important;
  font-size:clamp(1.4rem,3vw,1.85rem)!important;letter-spacing:-.04em;line-height:1.2}
.rp-subtitle {color:var(--rp-muted);font-size:.93rem;margin:.25rem 0 .5rem}
.st-key-rp_form [data-testid="stWidgetLabel"] p {color:#182335;font-weight:630}
.st-key-rp_form [data-testid="stNumberInput"] input {background:#fff;color:#182335}
.st-key-rp_form [data-testid="stSlider"] [data-testid="stSliderThumbValue"],
.st-key-rp_form [data-testid="stSlider"] [data-testid="stSliderTickBarMin"],
.st-key-rp_form [data-testid="stSlider"] [data-testid="stSliderTickBarMax"] {color:#536078}
.st-key-rp_form [role="slider"] {background:#6a54d4;border-color:#6a54d4}
.st-key-rp_form [data-testid="stNumberInput"] svg {color:#27344a}
.st-key-rp_form [data-baseweb="input"] {background:#fff;border-color:#c9d1dc}
.st-key-rp_form [data-testid="stNumberInput"] button {background:#f5f6f9;color:#27344a}
.st-key-rp_form [data-testid="stSegmentedControl"] button {
  color:#243249; background:#f0f2f6; border-color:#dce1e9; min-height:2.25rem;
}
.st-key-rp_form [data-testid="stSegmentedControl"] button[aria-pressed="true"],
.st-key-rp_form [data-testid="stSegmentedControl"] button[aria-selected="true"] {
  background:#fff;color:#30218b;border-color:#9789dd;box-shadow:0 1px 4px #28235320;
}
.st-key-rp_delivery [data-testid="stSegmentedControl"] button[aria-pressed="true"],
.st-key-rp_delivery [data-testid="stSegmentedControl"] button[aria-selected="true"]{
  background:#d3f3e6;color:#075e48;border-color:#68bfab;
}
.st-key-rp_predict button {
  min-height:2.75rem;color:#fff!important;background:linear-gradient(100deg,#5345c7,#6750dc)!important;
  border:1px solid #6650d5!important;border-radius:10px!important;font-weight:720;
  box-shadow:0 0 0 2px #f2b29b,0 5px 14px #5846c128;
}
.st-key-rp_predict button:hover {filter:brightness(1.09)}
.st-key-rp_form :is(button,input):focus-visible,.rp-nav a:focus-visible {outline:2px solid #6a55d2;outline-offset:2px}
.rp-score {
  display:flex;align-items:center;justify-content:space-between;gap:.65rem;min-height:118px;
  padding:1rem;background:linear-gradient(120deg,#fff0eb,#fff8e7);border:1px solid #efc4a9;
  border-radius:13px;box-shadow:0 3px 8px #78431d16
}
.rp-score-number {font-size:2rem;line-height:1.1;font-weight:800;letter-spacing:-.05em;color:#142035}
.rp-score-number small {font-size:.88rem;font-weight:600;letter-spacing:0;color:#5d5260}
.rp-score-label {color:#514353;font-size:.83rem;margin-top:.34rem;line-height:1.35}
.rp-gauge {flex:0 0 72px;display:grid;justify-items:center;gap:.15rem}
.rp-gauge svg {width:72px;height:41px;display:block}
.rp-stars {color:#9c520d;font-size:.78rem;letter-spacing:.06em;white-space:nowrap}
.rp-summary {display:grid;gap:.5rem;margin-top:.95rem}
.rp-row,.rp-insights {border:1px solid #e0e4ec;border-radius:10px;background:#f7f8fb;padding:.67rem .78rem;color:#253147}
.rp-row {display:flex;justify-content:space-between;align-items:center;gap:.5rem;font-size:.88rem}
.rp-pill {background:#e7eaf1;color:#334051;padding:.15rem .55rem;border-radius:99px;font-size:.75rem;white-space:nowrap}
.rp-pill.is-green {background:#d4f1e6;color:#07563b}
.rp-pill.is-amber {background:#ffefc8;color:#704700}
.rp-insights {margin-top:.95rem;font-size:.86rem}
.rp-insights h3 {color:#182335;font-size:.96rem;margin:0 0 .35rem;padding:0}
.rp-insights .rp-row {padding:.4rem 0;background:none;border:0;border-bottom:1px solid #e0e4ec;border-radius:0}
.rp-up {color:#075f49}.rp-down {color:#9c2140}
.rp-help {margin:.55rem 0 0;color:#526174;font-size:.76rem;line-height:1.38}
.rp-footer {color:#526174;font-size:.82rem;border-top:1px solid var(--rp-border);padding:.9rem .15rem 0;margin-top:.3rem}
.rp-footer strong {color:#2b3649}
@media(max-width:760px) {
  [data-testid="stMainBlockContainer"] {padding:2.6rem .8rem 1.25rem}
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-rp_results) {flex-wrap:wrap!important}
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-rp_results) > [data-testid="stColumn"] {flex:1 1 100%!important;width:100%!important}
  .rp-header {padding:.7rem .8rem}.rp-nav {gap:.65rem}.st-key-rp_form,.st-key-rp_results {padding:.85rem!important}
}
@media(max-width:410px) {.rp-nav a:first-child{display:none}.rp-brand{font-size:1.05rem}}

/* Compact, light dashboard and instrument-style prediction gauge. */
.rp-header {padding:.75rem 1.12rem;box-shadow:0 4px 16px #2338570a}
.rp-intro .rp-subtitle,.rp-subtitle {margin-bottom:.25rem}
.st-key-rp_form,.st-key-rp_results {padding:1.07rem!important}
.st-key-rp_form [data-testid="stNumberInput"] input,
.st-key-rp_form [data-testid="stNumberInput"] button {background:#fbfcfe!important;color:#27344a!important}
.st-key-rp_form [data-testid="stNumberInput"] [data-baseweb="input"] {background:#fff!important;border-color:#d2d8e0!important}
.st-key-rp_form [role="slider"] {background:#fff!important;border:2px solid #cf8465!important}
.st-key-rp_form [role="radiogroup"] {background:#eff1f5;border:1px solid #e0e4ea;border-radius:8px;padding:2px;gap:2px}
.st-key-rp_form [role="radiogroup"] :is(button,[role="radio"],label) {
  border:1px solid transparent!important;background:#eff1f5!important;color:#263449!important;
  border-radius:6px!important;box-shadow:none!important;min-height:2rem;
}
.st-key-rp_form [role="radiogroup"] :is([aria-checked="true"],[aria-pressed="true"],[aria-selected="true"],label:has(input:checked)) {
  border-color:#dae0e9!important;background:#fff!important;color:#151d2b!important;box-shadow:0 1px 3px #29395413!important;
}
.st-key-rp_delivery [role="radiogroup"] :is([aria-checked="true"],[aria-pressed="true"],[aria-selected="true"],label:has(input:checked)) {
  border-color:#13836d!important;background:#12836d!important;color:white!important;
}
.rp-score {min-height:106px;border-radius:12px 12px 0 0;border-bottom:0;box-shadow:none;padding:.8rem .85rem .48rem}
.rp-score-scale {display:flex;justify-content:space-between;gap:.5rem;font-size:.75rem;padding:.45rem .85rem;
   background:linear-gradient(110deg,#fff1ed,#fff7e8);border:1px solid #efc4a9;border-top-color:#f2d9c9;
   color:#62586b;border-radius:0 0 12px 12px;margin-top:-.02rem}
.rp-gauge {flex:0 0 104px;gap:.08rem}
.rp-dial {position:relative;width:100px;height:54px;margin-bottom:0}
.rp-arc {position:absolute;bottom:5px;left:2px;width:96px;height:48px;border-radius:100px 100px 0 0;
 background:conic-gradient(from 270deg at 50% 100%,#6554cd,#9f65b2 62deg,#fa9c5b 135deg,#e5e3eb 138deg 180deg,transparent 180deg);
 mask:radial-gradient(circle at 50% 100%,transparent 36px,#000 37px)}
.rp-tick {position:absolute;width:1px;height:5px;left:49.5px;bottom:41px;background:#687088;
  transform-origin:50% 36px;pointer-events:none;opacity:.75}
.rp-tick1 {transform:rotate(-72deg)}.rp-tick2 {transform:rotate(-36deg)}.rp-tick3 {transform:rotate(0)}
.rp-tick4 {transform:rotate(36deg)}.rp-tick5 {transform:rotate(72deg)}
.rp-needle {position:absolute;left:48px;bottom:5px;width:4px;height:40px;border-radius:100% 100% 2px 2px;
 background:linear-gradient(#ff9b68,#7760ca);transform-origin:50% 100%;transform:rotate(var(--rp-needle));
 animation-duration:950ms;animation-timing-function:cubic-bezier(.27,.68,.37,1);animation-fill-mode:backwards;
 filter:drop-shadow(1px 2px 2px #4b315056)}
.rp-hub {position:absolute;width:10px;height:10px;bottom:0;left:45px;border-radius:50%;background:#6252aa;border:2px solid #f4ecff}
.rp-scale-labels {width:91px;display:flex;justify-content:space-between;color:#6b6075;font-size:.66rem}
.rp-stars {margin-top:-.08rem;min-height:1em}
@media(prefers-reduced-motion:reduce){.rp-needle{animation:none!important}}
@media(max-width:410px){.rp-gauge{flex-basis:104px}.rp-score-number{font-size:1.65rem}}


.rp-arc {
 overflow:hidden;
 background:conic-gradient(from 270deg at 50% 100%,#6554cd,#9f65b2 62deg,#fa9c5b 145deg,#f8ad73 180deg,transparent 180deg);
}
.rp-arc-cover {
 position:absolute;left:0;top:0;width:100%;aspect-ratio:1;
 background:conic-gradient(from 270deg,#e5e3eb 0deg 180deg,transparent 180deg);
 transform:rotate(var(--rp-sweep-angle)); pointer-events:none;
}
.rp-needle {transform:rotate(var(--rp-needle-angle))}
.rp-needle,.rp-arc-cover {animation-duration:950ms;animation-timing-function:cubic-bezier(.27,.68,.37,1);animation-fill-mode:backwards}
@media(prefers-reduced-motion:reduce){.rp-needle,.rp-arc-cover{animation:none!important}}
</style>
""")

FEATURES = ["Average Cost for two", "Has Table booking", "Has Online delivery", "Price range"]
TIERS = {1: "Budget", 2: "Moderate", 3: "Premium", 4: "Luxury"}
APP_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_assets():
    return joblib.load(APP_DIR / "Restaurant_rating.pkl"), joblib.load(APP_DIR / "Rating_predict.pkl")


def predict_rows(rows):
    scaler, model = load_assets()
    frame = pd.DataFrame(rows, columns=FEATURES)
    return [float(value) for value in model.predict(scaler.transform(frame))]


def rating_label(score):
    if score < 2.5:
        return "Bad"
    if score < 3.5:
        return "Average"
    if score < 4.0:
        return "Good"
    return "Excellent"


def gauge(score, previous, run):
    fraction = 0 if score is None else max(0, min(1, score / 5))
    start = 0 if previous is None else max(0, min(1, previous / 5))
    if start == fraction:
        start = 0
    stars = "" if score is None else "★" * round(fraction * 5) + "☆" * (5 - round(fraction * 5))
    start_deg, final_deg = start * 180 - 90, fraction * 180 - 90
    overshoot = min(90, max(-90, final_deg + (4 if final_deg >= start_deg else -4)))
    animated = "" if score is None else f"""
      <style>
      @keyframes rpMeter{run} {{
        0% {{ transform: rotate({start_deg:.2f}deg) }}
        72% {{ transform: rotate({overshoot:.2f}deg) }}
        100% {{ transform: rotate({final_deg:.2f}deg) }}
      }}
      @keyframes rpArc{run} {{
        0% {{ transform: rotate({start_deg + 90:.2f}deg) }}
        72% {{ transform: rotate({overshoot + 90:.2f}deg) }}
        100% {{ transform: rotate({final_deg + 90:.2f}deg) }}
      }}
      </style>"""
    return f"""
    {animated}
    <div class="rp-gauge" aria-hidden="true" style="--rp-sweep-angle:{final_deg + 90:.2f}deg;--rp-needle-angle:{final_deg:.2f}deg">
      <div class="rp-dial">
        <span class="rp-arc"><span class="rp-arc-cover" style="animation-name:{'none' if score is None else f'rpArc{run}'}"></span></span>
        <span class="rp-tick rp-tick1"></span><span class="rp-tick rp-tick2"></span><span class="rp-tick rp-tick3"></span>
        <span class="rp-tick rp-tick4"></span><span class="rp-tick rp-tick5"></span>
        <span class="rp-needle" style="animation-name:{'none' if score is None else f'rpMeter{run}'}"></span>
        <span class="rp-hub"></span>
      </div>
      <div class="rp-scale-labels"><span>0</span><span>5</span></div>
      <span class="rp-stars">{stars}</span>
    </div>
    """


def insight_row(label, delta):
    direction = "rp-up" if delta >= 0 else "rp-down"
    return f'<div class="rp-row"><span>{escape(label)}</span><strong class="{direction}">{delta:+.2f}</strong></div>'


st.html("""
<div class="rp-header">
  <div class="rp-brand"><span class="rp-logo" aria-hidden="true">✦</span>RatePredictr</div>
  <nav class="rp-nav" aria-label="App sections">
    <a href="#prediction-tool">Prediction Tool</a><a href="#about-prediction">How it works</a>
  </nav>
</div>
""")

left, right = st.columns([2, 1], gap="medium")
with left:
    with st.container(border=True, key="rp_form"):
        st.html("""
        <h1 class="rp-title" id="prediction-tool">Restaurant Rating Predictor</h1>
        <p class="rp-subtitle">Estimate a restaurant’s rating from four details.</p>
        """)
        cost = st.slider("Average Cost for Two (₹)", min_value=50, max_value=5000,
                         value=500, step=1, key="rp_cost")
        booking = st.segmented_control("Table Booking Available?", ["Yes", "No"], default="No",
                                       required=True, width="stretch", key="rp_booking")
        delivery = st.segmented_control("Online Delivery Available?", ["Yes", "No"], default="Yes",
                                        required=True, width="stretch", key="rp_delivery")
        tier = st.segmented_control("Price Range (1–4)", [1, 2, 3, 4], default=2,
                                    required=True, width="stretch", key="rp_tier")
        st.html(f'<p class="rp-subtitle">{TIERS[tier]} price tier</p>')
        inputs = (int(cost), int(booking == "Yes"), int(delivery == "Yes"), int(tier))
        if st.button("Predict Rating", type="primary", width="stretch", key="rp_predict"):
            cheaper = max(50, round(cost * .75))
            rows = [inputs, (inputs[0], inputs[1], 1 - inputs[2], inputs[3]),
                    (cheaper, inputs[1], inputs[2], inputs[3])]
            score, delivery_alt, cost_alt = predict_rows(rows)
            previous = st.session_state.get("rp_prediction")
            st.session_state.rp_needle_from = previous[1] if previous else None
            st.session_state.rp_gauge_run = st.session_state.get("rp_gauge_run", 0) + 1
            st.session_state.rp_prediction = (inputs, score, delivery_alt - score, cost_alt - score, cheaper)

with right:
    with st.container(border=True, key="rp_results"):
        result = st.session_state.get("rp_prediction")
        current = result is not None and result[0] == inputs
        score = result[1] if current else None
        previous_score = st.session_state.get("rp_needle_from")
        run = st.session_state.get("rp_gauge_run", 0)
        headline = f'{score:.1f} <small>/ 5</small>' if current else "No rating yet"
        message = f"Predicted rating · {rating_label(score)}" if current else (
            "Inputs changed. Predict again to refresh." if result is not None else "Fill in the form and select Predict Rating.")
        st.html(f"""
        <section class="rp-score" aria-label="Prediction result" aria-live="polite">
          <div><div class="rp-score-number">{headline}</div><div class="rp-score-label">{message}</div></div>
          {gauge(score, previous_score, run)}
        </section>
        <div class="rp-score-scale" aria-label="Rating scale from zero to five">
          <span>Rating scale</span><span>{"— / 5" if score is None else f"{score:.1f} / 5"}</span>
        </div>
        <div class="rp-summary" aria-label="Selected inputs">
          <div class="rp-row"><span>Cost Tier</span><span class="rp-pill is-amber">{TIERS[tier]}</span></div>
          <div class="rp-row"><span>Delivery</span><span class="rp-pill {'is-green' if delivery == 'Yes' else ''}">{'Active' if delivery == 'Yes' else 'Not Available'}</span></div>
          <div class="rp-row"><span>Booking</span><span class="rp-pill {'is-green' if booking == 'Yes' else ''}">{'Available' if booking == 'Yes' else 'Not Available'}</span></div>
        </div>
        """)
        if current:
            delivery_case = "If delivery were off" if delivery == "Yes" else "If delivery were on"
            cost_row = insight_row(f"If cost were ₹{result[4]:,}", result[3]) if result[4] != cost else ""
            insights = insight_row(delivery_case, result[2]) + cost_row
            help_text = "Change in the model estimate when one input changes. This does not establish cause and effect."
        else:
            insights = ""
            help_text = "Run a prediction to see how changing one input affects the model estimate."
        st.html(f'<section class="rp-insights"><h3>Prediction Insights</h3>{insights}<p class="rp-help">{help_text}</p></section>')

st.html("""
<div class="rp-footer" id="about-prediction"><strong>How it works:</strong> The existing restaurant rating model uses average cost, table booking, online delivery, and price tier to estimate a rating out of 5.</div>
""")
