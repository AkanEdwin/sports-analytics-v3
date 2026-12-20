"""
Multi-Sport Forecast Lab — Version 2.0
Non-wagering sports analytics, forecasting, and historical model evaluation.
No bookmaker integration, betting odds, bet slips, or wagering actions.
"""
from __future__ import annotations
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Multi-Sport Forecast Lab v2", page_icon="📊", layout="wide")

SPORTS = {
    "NBA": ("basketball", "nba", "basketball"),
    "NFL": ("football", "nfl", "football"),
    "NHL": ("hockey", "nhl", "hockey"),
    "MLB": ("baseball", "mlb", "baseball"),
    "English Premier League": ("soccer", "eng.1", "football"),
    "Spanish La Liga": ("soccer", "esp.1", "football"),
    "Italian Serie A": ("soccer", "ita.1", "football"),
    "German Bundesliga": ("soccer", "ger.1", "football"),
    "French Ligue 1": ("soccer", "fra.1", "football"),
    "MLS": ("soccer", "usa.1", "football"),
}
FEATURES = ["elo_diff", "home_form", "away_form", "form_diff", "home_win_rate", "away_win_rate"]
HISTORY_COLUMNS = {"date", "sport", "home_team", "away_team", "home_score", "away_score"}
INJURY_COLUMNS = {"team", "player", "status", "impact_score"}

st.title("📊 Multi-Sport Forecast Lab")
st.caption("Version 2.0 · Sport-specific models · Model agreement · Injury review · Backtesting")
st.warning("Non-wagering research tool. It does not connect to bookmakers, show betting odds, create betting slips, or place bets.")

@st.cache_data(ttl=1800, show_spinner=False)
def get_scoreboard(sport, league, date_str):
    url = f"https://site.api.espn.com/apis/site/v2/sports/{sport}/{league}/scoreboard"
    r = requests.get(url, params={"dates": date_str}, timeout=18,
                     headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return r.json()

def parse_record(comp):
    for rec in comp.get("records") or []:
        s = rec.get("summary", "")
        try:
            a, b = [float(x) for x in s.split("-")[:2]]
            if a + b > 0:
                return a / (a + b)
        except Exception:
            continue
    return np.nan

def event_rows(payload, league_name):
    rows = []
    for ev in payload.get("events", []):
        comps = ev.get("competitions") or []
        if not comps:
            continue
        comp = comps[0]
        teams = comp.get("competitors") or []
        if len(teams) < 2:
            continue
        home = next((x for x in teams if x.get("homeAway") == "home"), teams[0])
        away = next((x for x in teams if x.get("homeAway") == "away"), teams[1])
        ht = home.get("team", {})
        at = away.get("team", {})
        rows.append({
            "league": league_name,
            "sport": SPORTS[league_name][2],
            "date": ev.get("date", ""),
            "event_id": ev.get("id", ""),
            "home_team": ht.get("displayName", "Home"),
            "away_team": at.get("displayName", "Away"),
            "home_id": str(ht.get("id", "")),
            "away_id": str(at.get("id", "")),
            "home_record_rate": parse_record(home),
            "away_record_rate": parse_record(away),
            "status": comp.get("status", {}).get("type", {}).get("detail", ""),
        })
    return rows

def make_training_frame(raw):
    """Build pre-match Elo and rolling-form features in chronological order."""
    d = raw.copy()
    d["date"] = pd.to_datetime(d["date"], utc=True, errors="coerce")
    for c in ["home_score", "away_score"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["date", "home_score", "away_score", "home_team", "away_team", "sport"])
    d = d.sort_values("date")
    ratings, histories, out = {}, {}, []
    for r in d.itertuples(index=False):
        sport = str(r.sport).lower()
        h, a = str(r.home_team), str(r.away_team)
        rh = ratings.get((sport, h), 1500.0)
        ra = ratings.get((sport, a), 1500.0)
        hh = histories.get((sport, h), [])
        ah = histories.get((sport, a), [])
        hf = float(np.mean(hh[-5:])) if hh else 0.5
        af = float(np.mean(ah[-5:])) if ah else 0.5
        hw = float(np.mean(hh)) if hh else 0.5
        aw = float(np.mean(ah)) if ah else 0.5
        y = int(float(r.home_score) > float(r.away_score))
        out.append({"sport": sport, "date": r.date, "home_team": h, "away_team": a,
                    "elo_diff": rh-ra, "home_form": hf, "away_form": af,
                    "form_diff": hf-af, "home_win_rate": hw, "away_win_rate": aw, "target": y})
        expected = 1 / (1 + 10 ** ((ra-rh)/400))
        k = 20.0
        change = k * (y-expected)
        ratings[(sport,h)] = rh + change
        ratings[(sport,a)] = ra - change
        histories.setdefault((sport,h), []).append(y)
        histories.setdefault((sport,a), []).append(1-y)
    return pd.DataFrame(out), ratings, histories

def build_models():
    return {
        "Logistic regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                              LogisticRegression(max_iter=1200, class_weight="balanced")),
        "Random forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestClassifier(n_estimators=350, min_samples_leaf=4,
                                                              max_features="sqrt", class_weight="balanced",
                                                              random_state=41)),
        "Gradient boosting": make_pipeline(SimpleImputer(strategy="median"),
                                           HistGradientBoostingClassifier(max_iter=180, learning_rate=0.06,
                                                                          l2_regularization=1.5,
                                                                          random_state=41)),
    }

def fit_sport_models(train):
    models = {}
    for sport, group in train.groupby("sport"):
        if len(group) < 60 or group["target"].nunique() < 2:
            continue
        fitted = {}
        for name, model in build_models().items():
            try:
                model.fit(group[FEATURES], group["target"])
                fitted[name] = model
            except Exception:
                pass
        if len(fitted) == 3:
            models[sport] = fitted
    return models

def backtest(train):
    rows = []
    for sport, g in train.groupby("sport"):
        g = g.sort_values("date")
        cut = int(len(g)*0.8)
        tr, te = g.iloc[:cut], g.iloc[cut:]
        if len(tr) < 60 or len(te) < 15 or tr.target.nunique() < 2:
            continue
        for name, model in build_models().items():
            try:
                model.fit(tr[FEATURES], tr.target)
                p = model.predict_proba(te[FEATURES])[:, 1]
                rows.append({"Sport": sport, "Model": name, "Test matches": len(te),
                             "Accuracy": accuracy_score(te.target, p >= .5),
                             "Brier score": brier_score_loss(te.target, p),
                             "Log loss": log_loss(te.target, np.clip(p, 1e-6, 1-1e-6), labels=[0,1])})
            except Exception:
                continue
    return pd.DataFrame(rows)

def current_feature(row, ratings, histories):
    sport, h, a = row["sport"], row["home_team"], row["away_team"]
    rh, ra = ratings.get((sport,h),1500.0), ratings.get((sport,a),1500.0)
    hh, ah = histories.get((sport,h),[]), histories.get((sport,a),[])
    hf = float(np.mean(hh[-5:])) if hh else row.get("home_record_rate", np.nan)
    af = float(np.mean(ah[-5:])) if ah else row.get("away_record_rate", np.nan)
    hw = float(np.mean(hh)) if hh else row.get("home_record_rate", np.nan)
    aw = float(np.mean(ah)) if ah else row.get("away_record_rate", np.nan)
    return pd.DataFrame([{"elo_diff":rh-ra, "home_form":hf, "away_form":af,
                          "form_diff":hf-af if pd.notna(hf) and pd.notna(af) else np.nan,
                          "home_win_rate":hw, "away_win_rate":aw}])[FEATURES]

def read_upload(upload, required, label):
    if upload is None:
        return None
    try:
        frame = pd.read_csv(upload)
        missing = required - set(frame.columns)
        if missing:
            st.error(f"{label} missing required columns: {', '.join(sorted(missing))}")
            return None
        return frame
    except Exception as e:
        st.error(f"Could not read {label}: {e}")
        return None

with st.sidebar:
    st.header("Data inputs")
    st.markdown("**Historical results CSV**")
    st.caption("Required: date, sport, home_team, away_team, home_score, away_score. Sport values: football, basketball, hockey, baseball.")
    history_file = st.file_uploader("Upload historical match results", type=["csv"], key="hist")
    st.markdown("**Player availability CSV**")
    st.caption("Required: team, player, status, impact_score (0–1). Optional: sport, league, as_of_utc, notes.")
    injury_file = st.file_uploader("Upload injury / availability report", type=["csv"], key="inj")
    st.caption("Injury data is not reliably available from the current public fixture feed. Upload a verified report; missing reports are never treated as a clean bill of health.")

history = read_upload(history_file, HISTORY_COLUMNS, "Historical results")
injuries = read_upload(injury_file, INJURY_COLUMNS, "Injury report")
if history is not None:
    history["sport"] = history["sport"].astype(str).str.lower().replace({"soccer":"football","nba":"basketball","nfl":"football","nhl":"hockey","mlb":"baseball"})
    train, ratings, histories = make_training_frame(history)
    models = fit_sport_models(train)
    bt = backtest(train)
else:
    train, ratings, histories, models, bt = pd.DataFrame(), {}, {}, {}, pd.DataFrame()

tab_today, tab_eval, tab_data = st.tabs(["Daily forecast board", "Backtesting & model health", "Data requirements"])

with tab_today:
    today = datetime.now(timezone.utc).date()
    day = st.date_input("Fixture date (UTC)", today)
    selected = st.multiselect("Leagues to scan", list(SPORTS.keys()), default=list(SPORTS.keys()))
    if st.button("Refresh public fixture data", type="primary"):
        st.cache_data.clear()
    fixtures, errors = [], []
    with st.spinner("Retrieving public fixture data..."):
        for league in selected:
            try:
                sport, league_code, _ = SPORTS[league]
                fixtures += event_rows(get_scoreboard(sport, league_code, day.strftime("%Y%m%d")), league)
            except Exception as e:
                errors.append(f"{league}: {e}")
    if errors:
        with st.expander(f"{len(errors)} source(s) unavailable"):
            st.write("\n".join(errors))
    if fixtures:
        fdf = pd.DataFrame(fixtures)
        st.metric("Fixtures retrieved", len(fdf))
        results = []
        injury_rows = injuries.to_dict("records") if injuries is not None else []
        for r in fdf.to_dict("records"):
            sport = r["sport"]
            if sport not in models:
                results.append({**r, "home_probability":np.nan, "away_probability":np.nan,
                                "agreement":"MODEL UNAVAILABLE", "confidence":np.nan,
                                "decision":"EXCLUDED — insufficient sport-specific training data",
                                "reason":"Upload at least 60 historical matches for this sport."})
                continue
            x = current_feature(r, ratings, histories)
            probs = []
            for model in models[sport].values():
                probs.append(float(model.predict_proba(x)[0,1]))
            mean_p = float(np.mean(probs))
            spread = float(max(probs)-min(probs))
            agreement = "Strong" if spread <= .08 else ("Mixed" if spread <= .16 else "Low")
            # Conservative confidence index: agreement + data availability, not a probability of winning.
            has_form = x[["home_form","away_form"]].notna().all(axis=1).iloc[0]
            completeness = 1.0 if has_form else 0.65
            confidence = max(0, min(100, (100 - spread*250) * completeness))
            # Injury reports are a human-verified input. Apply a transparent uncertainty penalty only.
            relevant = [z for z in injury_rows if str(z.get("team", "")).strip().casefold() in
                        {r["home_team"].casefold(), r["away_team"].casefold()}
                        and (not z.get("sport") or str(z.get("sport")).strip().lower() == sport)]
            unresolved = [z for z in relevant if str(z.get("status", "")).strip().lower() in
                          {"questionable", "doubtful", "game-time decision", "unknown"}]
            out_players = [z for z in relevant if str(z.get("status", "")).strip().lower() in
                           {"out", "injured", "suspended", "inactive"}]
            impact_values = pd.to_numeric(pd.Series([z.get("impact_score", 0) for z in out_players]),
                                          errors="coerce").fillna(0).clip(0, 1)
            impact = float(impact_values.sum())
            if injuries is None:
                confidence *= 0.9
            if unresolved:
                confidence *= 0.8
            # Exclude on low model agreement, missing form, or unresolved availability uncertainty.
            reasons = []
            if spread > .20: reasons.append("models disagree substantially")
            if not has_form: reasons.append("incomplete recent-form data")
            if len(unresolved) >= 2: reasons.append("multiple unresolved player-status entries")
            if injuries is None: reasons.append("player availability not verified")
            decision = "ELIGIBLE FOR RESEARCH REVIEW" if not reasons else "EXCLUDED — " + "; ".join(reasons)
            results.append({**r, "home_probability":mean_p, "away_probability":1-mean_p,
                            "agreement":agreement, "confidence":confidence, "decision":decision,
                            "model_spread":spread, "injuries_reported":len(relevant),
                            "players_out":len(out_players), "injury_impact_index":impact,
                            "availability_data":"Not supplied" if injuries is None else "Uploaded report",
                            "reason":"; ".join(reasons) if reasons else "No automatic exclusion trigger"})
        rdf = pd.DataFrame(results)
        st.subheader("Forecast results")
        view = rdf[["league","date","away_team","home_team","home_probability","away_probability",
                    "agreement","confidence","decision"]].copy()
        view["home_probability"] = view["home_probability"].map(lambda v:f"{v:.1%}" if pd.notna(v) else "—")
        view["away_probability"] = view["away_probability"].map(lambda v:f"{v:.1%}" if pd.notna(v) else "—")
        view["confidence"] = view["confidence"].map(lambda v:f"{v:.0f}/100" if pd.notna(v) else "—")
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.caption("Confidence is a model-quality index, not the probability that a forecast will be correct. 'Eligible' is not a recommendation to wager.")
        with st.expander("Player availability review"):
            if injuries is None:
                st.info("No verified injury file uploaded. Player availability is unknown, not assumed healthy.")
            else:
                st.dataframe(injuries, use_container_width=True, hide_index=True)
        st.download_button("Download daily forecast CSV", rdf.to_csv(index=False).encode(),
                           "daily_forecast_lab.csv", "text/csv")
    else:
        st.info("No fixtures returned for this date, or selected data feeds were unavailable.")

with tab_eval:
    st.subheader("Historical model evaluation")
    if bt.empty:
        st.info("Upload a historical results CSV with at least 75 chronological matches per sport to produce a basic 80/20 time-ordered backtest.")
    else:
        st.dataframe(bt.style.format({"Accuracy":"{:.1%}","Brier score":"{:.3f}","Log loss":"{:.3f}"}),
                     use_container_width=True, hide_index=True)
        st.markdown("**Interpretation:** higher accuracy is better; lower Brier score and log loss are better. Compare models on the same held-out matches.")
        st.subheader("Accuracy by sport and model")
        st.bar_chart(bt.pivot(index="Sport", columns="Model", values="Accuracy"))
        st.download_button("Download backtest report", bt.to_csv(index=False).encode(),
                           "model_backtest_report.csv", "text/csv")
    if train.empty:
        st.caption("No training data loaded.")
    else:
        st.metric("Historical matches loaded", len(train))
        st.metric("Sport-specific model sets trained", len(models))

with tab_data:
    st.subheader("Required data formats")
    st.markdown("""
**Historical results CSV**

| date | sport | home_team | away_team | home_score | away_score |
|---|---|---|---|---:|---:|
| 2025-08-10 | football | Team A | Team B | 2 | 1 |
| 2025-08-11 | basketball | Team C | Team D | 98 | 91 |

Use one consistent team name per team and one of: `football`, `basketball`, `hockey`, `baseball`.

**Player availability CSV**

| team | player | status | impact_score |
|---|---|---|---:|
| Team A | Player Name | Out | 0.8 |
| Team B | Player Name | Questionable | 0.4 |

`impact_score` is a manually supplied 0–1 importance estimate, not a medical judgement. Add `sport`, `league`, `as_of_utc`, and `notes` columns when available.

### Current limitations
- ESPN public scoreboard endpoints provide fixture discovery, not a complete, guaranteed injury feed.
- Player availability is reviewed from a verified uploaded CSV; the app does not claim to automatically know injuries.
- Models currently estimate home-win probability only. Draw, totals, player props and other markets require separate labelled historical datasets and sport-specific target definitions.
- Three algorithms are compared per sport, but they are not independent sources of truth. Model agreement does not guarantee correctness.
- The starter training features are Elo and rolling win-form features. Advanced player, lineup, travel and schedule features require reliable historical data.
- The time-ordered 80/20 backtest is a first evaluation, not proof of future performance. More seasons and rolling-window validation are recommended.
    """)
    st.info("Data quality, historical depth and correct time alignment matter more than adding a long list of weak indicators.")

st.divider()
st.caption("Forecast Lab v2.0 · Public fixture data via ESPN endpoints · Times in UTC · Educational analysis only")
