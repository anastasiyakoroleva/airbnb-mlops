import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title("Анализ предсказаний цен Airbnb")


#загрузка двух выборок
base_file = st.file_uploader("Базовая выборка", type="csv")
new_file = st.file_uploader("Новая выборка", type="csv")


if base_file is not None and new_file is not None:
    base = pd.read_csv(base_file)
    new = pd.read_csv(new_file)

    st.subheader("Кол-во объектов")

    st.write("базовая выборка:", len(base))
    st.write("новая выборка:", len(new))

    st.subheader("Статистики предсказаний")

    st.write("базовая выборка")
    st.dataframe(base["predicted_price"].describe())

    st.write("новая выборка")
    st.dataframe(new["predicted_price"].describe())


    #гистограмма распределения предсказаний
    st.subheader("Распределение предсказаний")

    fig, ax = plt.subplots()

    bins = 30
    ax.hist(base["predicted_price"], bins=bins, alpha=0.5,
            density=True, label="Базовая выборка")
    ax.hist(new["predicted_price"], bins=bins, alpha=0.5,
            density=True, label="Новая выборка")

    ax.set_xlabel("редсказанная цена")
    ax.set_ylabel("плотность")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    #сравнение выборок boxplot
    st.subheader("Сравнение выборок")

    fig, ax = plt.subplots()

    ax.boxplot([
        base["predicted_price"],
        new["predicted_price"]
    ])

    ax.set_xticks([1, 2])
    ax.set_xticklabels(["базовая", "новая"])
    ax.set_ylabel("предсказанная цена")

    st.pyplot(fig)
    plt.close(fig)

