import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL_SCORE", "http://127.0.0.1:9000")  

st.title("Одобрение кредитной карты")
st.write("Заполните короткую анкету и получите предварительное решение")

with st.form("Подать заявку"):
    age = st.number_input("Ваш возраст", min_value=18)
    income = st.number_input("Ваш доход в тысячах рублей", min_value=0)
    education = st.checkbox("У меня есть высшее образование")
    work = st.checkbox("У меня есть стабильная работа")
    car = st.checkbox("У меня есть автомобиль")
    submit = st.form_submit_button("Подать заявку")

if submit:
    data = {"age": age, "income": income, "education": education, "work": work, "car": car}
    r = requests.post(f"{API_URL}/credit_card", json=data, timeout=10)  
    r.raise_for_status()
    resp = r.json()
    if resp.get("approved"):
        st.success("Поздравляем, ваша заявка одобрена!")
    else:
        st.success("Подобрали для вас альтернативу — дебетовая карта с 3% кэшбеком.")
        





