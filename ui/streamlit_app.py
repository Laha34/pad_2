"""Streamlit-дашборд: історія + прогноз попиту на 16 днів."""
import os

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:5000")
st.set_page_config(page_title="Прогноз попиту", page_icon="📦", layout="wide")
st.title("📦 Прогнозування попиту в рітейлі")


@st.cache_data(ttl=300)
def get_series():
    return requests.get(f"{API_URL}/series", timeout=10).json()


try:
    meta = get_series()
except requests.RequestException as e:
    st.error(f"API недоступне: {e}")
    st.stop()

c1, c2, c3 = st.columns(3)
store = c1.selectbox("Магазин", meta["store_nbr"])
family = c2.selectbox("Категорія", meta["family"])
promo_level = c3.number_input("Кількість товарів на промо (щодня, 0 = без акцій)", 0, 100, 0)

if st.button("Спрогнозувати", type="primary"):
    hist = requests.get(f"{API_URL}/history", params={"store_nbr": store, "family": family, "days": 90}, timeout=10).json()
    body = {"store_nbr": store, "family": family}
    if promo_level:
        body["promo"] = [promo_level] * 16
    r = requests.post(f"{API_URL}/forecast", json=body, timeout=30)
    if not r.ok:
        st.error(r.json().get("error", "Помилка API"))
        st.stop()
    out = r.json()
    h, f = pd.DataFrame(hist), pd.DataFrame(out["forecast"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["date"], y=h["sales"], name="Факт"))
    fig.add_trace(go.Scatter(x=f["date"], y=f["upper"], line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=f["date"], y=f["lower"], fill="tonexty", line=dict(width=0),
                             name="Інтервал 10–90%"))
    fig.add_trace(go.Scatter(x=f["date"], y=f["forecast"], name="Прогноз"))
    fig.update_layout(height=450, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)

    m1, m2 = st.columns(2)
    m1.metric("Сумарний прогноз на 16 днів", f"{out['total_forecast']:,.0f}")
    m2.metric("Середньодобовий", f"{out['total_forecast'] / out['horizon']:,.0f}")
    st.dataframe(f, use_container_width=True)
