import os
import io
import time                                   
import requests
import streamlit as st
import streamlit.components.v1 as components  


API_URL = os.getenv("API_URL_ANPR", "http://anpr_api:8000")            
PUBLIC_API = os.getenv("PUBLIC_API_URL_ANPR", "http://localhost:8000") 

st.set_page_config(page_title="CV-распознавание номеров авто", layout="centered", page_icon="")
st.title("Распознавание номерных знаков")


def abs_url(url: str) -> str:
    if not url:
        return ""
    base = PUBLIC_API.rstrip("/")
    rel  = url if url.startswith("/") else f"/{url}"
    return f"{base}{rel}"

def load_local_video(path: str):
    if os.path.exists(path):
        with open(path, "rb") as f:
            b = f.read()
        bio = io.BytesIO(b)
        bio.name = os.path.basename(path)
        return bio
    return None

tab1, tab2 = st.tabs(["Фото", "Видео"])


with tab1:
    st.subheader("Загрузка изображения")
    img = st.file_uploader("Выберите изображение (jpg/png)", type=["jpg","jpeg","png"])
    if st.button("Распознать", type="primary", use_container_width=True):
        if not img:
            st.warning("Сначала выберите файл.")
        else:
            files = {"image": (img.name, img.getvalue(), img.type)}
            with st.spinner("Обработка..."):
                r = requests.post(f"{API_URL}/anpr/image", files=files, timeout=120)
            if not r.ok:
                st.error(f"Ошибка: {r.status_code} - {r.text}")
            else:
                data = r.json()
                url_abs = abs_url(data.get("result_url", ""))
                if url_abs:
                    st.image(url_abs, caption="Результат", use_container_width=True)
                else:
                    st.json(data)
                plate = data.get("text") or ""
                if plate:
                    st.success(f"Распознанный номер: {plate}")


with tab2:
    st.subheader("Загрузка видео")
    vid = st.file_uploader("Выберите видео (mp4)", type=["mp4"])

    col1, col2 = st.columns(2)
    with col1:
        run_own = st.button("Распознать видео", use_container_width=True)
    with col2:
        run_demo = st.button("Распознать готовое видео", use_container_width=True)

    def show_video_by_link_and_iframe(url_abs: str):
        """Надёжный показ: и кнопка-ссылка в новую вкладку, и iframe внутри страницы."""
        url_show = f"{url_abs}?t={int(time.time())}"  
        st.link_button("Открыть результат в новой вкладке", url_show, use_container_width=True)
        components.html(
            f'<iframe src="{url_show}" '
            'style="width:100%;height:480px;border:none" '
            'allow="autoplay; encrypted-media" '
            'sandbox="allow-scripts allow-same-origin allow-forms allow-presentation"></iframe>',
            height=500
        )

    if run_own:
        if not vid:
            st.warning("Сначала выберите файл.")
        else:
            files = {"video": (vid.name, vid.getvalue(), "video/mp4")}
            params = {"stride": 1}  
            with st.spinner("Обработка видео..."):
                r = requests.post(f"{API_URL}/anpr/video", files=files, params=params, timeout=600)
            if not r.ok:
                st.error(f"Ошибка: {r.status_code} - {r.text}")
            else:
                data = r.json()
                url_rel = data.get("result_url", "")
                url_abs = abs_url(url_rel)
                if url_abs:
                    show_video_by_link_and_iframe(url_abs)
                else:
                    st.json(data)


    if run_demo:
        HERE = os.path.dirname(os.path.abspath(__file__))
        demo_path = os.path.join(HERE, "test.mp4")  
        bio = load_local_video(demo_path)
        if not bio:
            st.error(f"Файл демо‑видео {demo_path} не найден.")
        else:
            files = {"video": ("test.mp4", bio.getvalue(), "video/mp4")}
            params = {"stride": 1}
            with st.spinner("Обработка демо‑видео..."):
                r = requests.post(f"{API_URL}/anpr/video", files=files, params=params, timeout=600)
            if not r.ok:
                st.error(f"Ошибка: {r.status_code} - {r.text}")
            else:
                data = r.json()
                url_rel = data.get("result_url", "")
                url_abs = abs_url(url_rel)

                if url_abs:
                    show_video_by_link_and_iframe(url_abs)
                else:
                    st.json(data)
                