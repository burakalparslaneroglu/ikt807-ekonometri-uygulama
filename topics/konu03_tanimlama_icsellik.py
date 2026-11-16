"""Konu 03: tanımlama, nedensellik ve içsellik.

Uygulama sekmesi ders notları §3.8'i Hansen'in DDK2011 verisiyle adım adım yeniden
üretir. Sezgi sekmesi bilinen bir veri üretim süreciyle dört kontrollü deney sunar.
Kendini sına sekmesi haftanın kavramlarını dört soru türüyle sınar.
"""

from __future__ import annotations

import streamlit as st

from core.labs.registry import get_lab
from core.labs.sezgi_konu03 import KONU03_EXPERIMENTS
from core.quiz.registry import get_quiz
from topics.lab_ui import render_lab
from topics.quiz_ui import render_quiz
from topics.shared import render_topic_header, topic_tabs
from topics.sim_ui import render_experiments

TOPIC_KEY = "konu03"


def render() -> None:
    render_topic_header(TOPIC_KEY)
    with st.expander("Ders akışı · Nedensel karşılaştırma ve yapısal içsellik"):
        st.markdown(
            "**I. Nedensel karşılaştırmayı kurmak (Notlar §3.1–3.8).** "
            "İki grup da örneklemdeyse sabit terimli kukla regresyonu, ortalamaları arasındaki farkı hesaplar. "
            "Atama biçimi, bu farkın hangi koşulda ortalama tedavi etkisini hedeflediğini belirler."
        )
        st.latex(r"\widehat{\delta}=\overline{Y}_{D=1}-\overline{Y}_{D=0}")
        st.caption("D ikili tedavi göstergesi, δ̂ regresyon katsayısı ve Ȳ ilgili grubun örneklem ortalamasıdır.")
        st.markdown(
            "Seçim farkını **Sezgi 1** ile inceleyin. DDK laboratuvarında **Uygulama Adım 1–3** "
            "okul düzeyinde rassal atanan tracking politikasını ele alır. **Adım 4** başlangıç "
            "başarısına göre oluşan lowstream gruplarını gösterir. Sonra koşullu bağımsızlık, "
            "ortak destek ve kontrol seçimine geçin. **Sezgi 4** yanlış kontrolün deneyde bile "
            "yanlılık yaratabileceğini gösterir. **Adım 5** ile nedensel yorumu değerlendirin."
        )
        st.markdown(
            "**II. Yapısal regresyon ve içsellik (Notlar §3.9–3.15).** "
            r"Bir ekonomik model yapısal katsayıyı tanımlar. $\mathrm{E}[Xe]\ne 0$ ise "
            "OLS'nin hedeflediği doğrusal projeksiyon katsayısı bu katsayıdan ayrılır. "
            "**Sezgi 2** ölçüm hatasını, **Sezgi 3** örneklem büyüdüğünde hangi katsayıya "
            "yaklaşıldığını gösterir."
        )
    application, intuition, self_test = topic_tabs(TOPIC_KEY)
    with application:
        render_lab(get_lab(TOPIC_KEY))
    with intuition:
        render_experiments(KONU03_EXPERIMENTS)
    with self_test:
        render_quiz(get_quiz(TOPIC_KEY))
