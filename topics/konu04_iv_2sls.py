"""Konu 04: araçsal değişkenler ve 2SLS.

Uygulama sekmesi ders notları §4.17'yi Hansen'in Card1995 verisiyle adım adım yeniden
üretir. Sezgi sekmesi bilinen bir veri üretim süreciyle üç kontrollü deney sunar.
Kendini sına sekmesi haftanın kavramlarını dört soru türüyle sınar.
"""

from __future__ import annotations

import streamlit as st

from core.labs.registry import get_lab
from core.labs.sezgi_konu04 import KONU04_EXPERIMENTS
from core.quiz.registry import get_quiz
from topics.lab_ui import render_lab
from topics.quiz_ui import render_quiz
from topics.shared import render_topic_header, topic_tabs
from topics.sim_ui import render_experiments

TOPIC_KEY = "konu04"


def render() -> None:
    render_topic_header(TOPIC_KEY)
    with st.expander("§4.1–4.5 · İçsellikten IV oranına"):
        st.markdown(
            "İçsellik yanlılığı, OLS'nin olasılık limiti ile hedeflenen yapısal katsayının "
            "arasındaki farktır. Örneğin yetenek hem eğitimi hem ücreti artırıyorsa "
            "eğitim politikasının getirisini olduğundan büyük gösterebilir. "
            "Bir teşvikin kurayla dağıtılması, atamayı yetenek ve aile geçmişinden ayırır. "
            "Dışlama için teşvikin ücreti hangi kanallardan etkilediği ayrıca açıklanır."
        )
        st.latex(r"\beta^*-\beta=\{\mathbb E[XX']\}^{-1}\mathbb E[Xe],\qquad \mathbb E[Ze]=0")
        st.markdown(
            r"Tek araç ve tek endojen regresörde, aynı $W$ ile katsayı bağıntısı $\lambda=\pi\beta$ olur. "
            r"Örneğin araç başına 6 birim sonuç ve 2 birim regresör değişimi, regresör başına 3 birim sonuç "
            r"değişimidir. Aynı örneklemde iki OLS eğiminin oranı dolaylı EKK'dır. İkili araç ve yalnız "
            r"sabit terimde grup ortalaması farklarının oranına Wald tahmin edicisi denir. Sabit terimli "
            r"tek araç moment oranında sonuç, endojen regresör ve araç ayrı ayrı merkezlenir."
        )
    with st.expander("§4.6–4.8 · Sayı ve rank, 2SLS ve standart hatalar"):
        st.markdown(
            r"$X_1$ ortak dışsal kontroller, $X_2$ endojen regresörler ve $Z_2$ dışlanmış araçlar olsun. "
            r"$X_2=\boldsymbol\Gamma_{12}'X_1+\boldsymbol\Gamma_{22}'Z_2+u_2$ ilk aşamalarından $\lambda_2=\boldsymbol\Gamma_{22}\beta_2$ elde edilir."
        )
        st.latex(r"\ell_2\geq k_2,\qquad \operatorname{rank}(\boldsymbol\Gamma_{22})=k_2")
        st.markdown(
            r"İlk koşul denklem sayısını, ikincisi bağımsız bilgiyi sayar. İki araç iki regresörü "
            r"$(1,2)$ ve $(2,4)$ oranlarında değiştiriyorsa yalnızca bir bağımsız hareket vardır. Tam rankta "
            r"$\ell_2=k_2$ tam tanımlı, $\ell_2>k_2$ aşırı tanımlıdır. 2SLS doğrudan yapısal $\beta$'yı hedefler."
        )
        st.latex(r"\widehat e_i=Y_i-X_i'\widehat\beta_{2SLS},\qquad \boldsymbol A=\widehat{\boldsymbol X}'\widehat{\boldsymbol X}")
        st.markdown(
            r"Dayanıklı kovaryansta orta terim $\sum_i\widehat X_i\widehat X_i'\widehat e_i^2$ ve iki "
            r"yandaki çarpan $\boldsymbol A^{-1}$'dir. Homoskedastik sürüm $\widehat\sigma^2\boldsymbol A^{-1}$ olur. "
            r"Her ikisi için yapısal artık gözlenen $X_i$ ile hesaplanır. Uygulama Adım 4, katsayılar "
            r"eşitken sıradan ikinci aşama standart hatasının neden ayrıştığını gösterir."
        )
    with st.expander("§4.9–4.11 · Hangi test hangi hipotezi sınar?"):
        st.markdown(
            r"**İlk aşama.** $H_0:\pi=0$ sıfır ilişki testidir. Stock–Yogo, homoskedastik modelde "
            r"yanlılık veya test boyutu için bir toleransa bağlı zayıflığı değerlendirir. Montiel Olea–Pflueger "
            r"tek endojen regresörde dayanıklı etkin $F$ kullanır. Anderson–Rubin, $Y-b_0X$ denklemindeki "
            r"araç katsayılarıyla doğrudan $H_0:\beta=b_0$'ı sınar."
        )
        st.markdown(
            r"**Aşırı tanımlama.** $H_0$, ortak bir $\beta$'nın bütün araç momentlerini sağlamasıdır. Sargan, "
            r"homoskedastik durumda 2SLS yapısal artıklarının araç projeksiyonunu kullanır. Hansen $J$, "
            r"etkin ağırlık altında minimize edilen moment ölçütünün $n$ katıdır. Her ikisi için "
            r"güçlü tanımlama altında asimptotik referans $\chi^2_{\ell-k}$ ve reddetme üst kuyruktadır."
        )
        st.markdown(
            r"**İçsellik.** Geçerli ve yeterince güçlü araçlar kabul edilerek $H_0:\mathbb E[X_2e]=0$ sınanır. "
            r"İlk aşama artıklarını yapısal regresyona ekleyip katsayılarına dayanıklı ortak Wald testi uygulayın. "
            r"$H_0$ altında asimptotik referans $\chi^2_{k_2}$ ve reddetme üst kuyruktadır. "
            r"Klasik Durbin–Wu–Hausman ailesi yanında, ek $X_2e$ momentlerini sınayan artımlı $C$ testi de vardır."
        )
    with st.expander("§4.12–4.13 · LATE ve Card'da etki kimin için?"):
        st.markdown(
            "LATE (Local Average Treatment Effect), yerel ortalama tedavi etkisidir. İkili araç ve ikili "
            "tedavide, bağımsızlık, dışlama, ilk aşama ve monotonluk altında araç nedeniyle tedavi "
            "kararı değişen uyumluların ortalama etkisini verir. Sezgi 3 bu grubu anakütleyle karşılaştırır."
        )
        st.markdown(
            "Card örneğinde sonuç log ücret, endojen regresör eğitim yılı ve araç dört yıllık kolej yakınlığıdır. "
            "Yakınlık eğitim maliyetini düşürebilir. Ailelerin yer seçimi ve yerel iş piyasası doğrudan "
            "ücret kanalları yaratabilir. Eğitim yılı çok değerli olduğundan ikili tedavinin LATE formülü "
            "bu uygulamaya doğrudan taşınmaz. Uygulama Adım 2–3, oran hesabını ve bu yorum sınırlarını ayırır."
        )
    with st.expander("§4.15 · İki adımlı GMM ağırlığı"):
        st.markdown(
            r"1. Tutarlı bir 2SLS tahmininden yapısal artık $\widetilde e_i$ alın." "\n"
            r"2. Bağımsız gözlemlerde $\widetilde g_i=Z_i\widetilde e_i$ ile moment kovaryansını tahmin edin." "\n"
            "3. Ters kovaryansı sabit ağırlık olarak kullanıp GMM ölçütünü yeniden minimize edin."
        )
        st.latex(r"\widehat{\boldsymbol\Omega}=n^{-1}\sum_i\widetilde g_i\widetilde g_i',\qquad"
                 r"\widehat{\boldsymbol W}=\widehat{\boldsymbol\Omega}^{-1}")
        st.markdown(
            "Tam tanımlı modelde momentler tam sıfırlanabilir ve nokta tahmini ağırlıktan bağımsızdır. "
            "Aşırı tanımlı modelde ters kovaryans, momentlerin gürültüsünü ve birbirleriyle ilişkisini hesaba katar."
        )
    application, intuition, self_test = topic_tabs(TOPIC_KEY)
    with application:
        render_lab(get_lab(TOPIC_KEY))
    with intuition:
        render_experiments(KONU04_EXPERIMENTS)
    with self_test:
        render_quiz(get_quiz(TOPIC_KEY))
