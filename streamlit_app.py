import numpy as np
import pandas as pd
import streamlit as st


def read_prices(upload):
    try:
        table = pd.read_csv(upload)
    except (ValueError, UnicodeError) as error:
        st.error(f"{upload.name}: не удалось прочитать CSV ({error}).")
        st.stop()
    if "predicted_price" not in table:
        st.error(f"{upload.name}: добавьте столбец predicted_price.")
        st.stop()
    prices = pd.to_numeric(table["predicted_price"], errors="coerce")
    if prices.empty or not np.isfinite(prices).all():
        st.error(f"{upload.name}: нужны строки с числовым прогнозом цены для каждого объекта.")
        st.stop()
    return prices


st.title("Сравнение прогнозов цен Airbnb")
st.write("Загрузите два CSV со столбцом predicted_price. Одна строка соответствует одному объявлению.")
samples = {}
for label in ["Базовая выборка", "Новая выборка"]:
    upload = st.file_uploader(label, type="csv")
    if upload is not None:
        samples[label] = read_prices(upload)

if samples:
    stats = pd.DataFrame({
        label: {"Объектов": len(prices), "Средняя цена": prices.mean(),
                "Медиана": prices.median(), "Минимум": prices.min(), "Максимум": prices.max()}
        for label, prices in samples.items()
    }).T
    st.dataframe(stats.style.format({"Объектов": "{:.0f}", **{
        col: "{:.2f}" for col in stats.columns if col != "Объектов"
    }}))

if len(samples) == 2:
    edges = np.histogram_bin_edges(pd.concat(samples.values()), bins=10)
    intervals = [f"{i + 1:02d}. {a:.2f}…{b:.2f}" for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
    shares = pd.DataFrame({
        label: np.histogram(prices, bins=edges)[0] * 100 / len(prices)
        for label, prices in samples.items()
    }, index=intervals)
    st.subheader("Распределение прогнозов")
    st.bar_chart(shares, stack=False, x_label="Интервал цен", y_label="Доля объявлений, %")
    st.subheader("Квантили прогнозируемой цены")
    quantiles = pd.DataFrame({
        label: prices.quantile([0.1, 0.25, 0.5, 0.75, 0.9]) for label, prices in samples.items()
    })
    st.line_chart(quantiles, x_label="Квантиль", y_label="Цена")
