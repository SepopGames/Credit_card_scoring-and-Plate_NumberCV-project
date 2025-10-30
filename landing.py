import streamlit as st


st.set_page_config(
    page_title="Резюме-проект",  
    page_icon="",
    layout="centered",  
    initial_sidebar_state="collapsed"  
)

st.title("ML + CV проект")

st.markdown("""
## Выберите проект:
- ### [ Кредитный скоринг](http://localhost:8502)
- ### [ Распознавание номеров авто](http://localhost:8503)
""", unsafe_allow_html=True)

st.markdown("---")
st.header("О себе")
st.write("""
- ### ФИО: Секамов И.Р
- ### ML/DS + CV 
- ### Email: ilas-68@yandex.ru
- ### TG: [t.me/ilas68](https://t.me/ilas68)
- ### Стек: PyTorch, Scikit-learn, Pandas, SQL, YOLO, NumPy, Matplotlib
""")