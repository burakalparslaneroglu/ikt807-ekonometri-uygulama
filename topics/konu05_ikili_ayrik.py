"""Konu 05: ikili ve ayrık sonuç modelleri.

Uygulama sekmesi ders notları §5.15'i Hansen'in cps09mar verisiyle adım adım yeniden
üretir. Sezgi sekmesi bilinen bir veri üretim süreciyle üç kontrollü deney sunar.
Kendini sına sekmesi haftanın kavramlarını dört soru türüyle sınar.
"""

from __future__ import annotations

import streamlit as st

from core.labs.registry import get_lab
from core.labs.sezgi_konu05 import KONU05_EXPERIMENTS
from core.quiz.registry import get_quiz
from topics.lab_ui import render_lab
from topics.quiz_ui import render_quiz
from topics.shared import render_topic_header, topic_tabs
from topics.sim_ui import render_experiments

TOPIC_KEY = "konu05"


def render() -> None:
    render_topic_header(TOPIC_KEY)
    with st.expander("§5.3–5.7 · Bernoulli varyansı, skor ve MLE"):
        st.markdown(
            r"**LPM.** $Y^2=Y$ ve $X'\beta$, $X$ verildiğinde sabit olduğundan "
            r"$\operatorname{Var}(Y-X'\beta\mid X)=p(X)\{1-p(X)\}$. "
            r"Doğru LPM'de $p(X)=X'\beta$. Varyans tipik olarak $X$'e bağlıdır."
        )
        st.markdown(
            r"**Odds ve odds oranı (§5.4.2).** Bir profilin odds'u $o=p/(1-p)$. "
            r"$a$ referans, $b$ karşılaştırılan profil olsun. Logit'te $\log o=x'\beta$ "
            r"olduğundan iki profilin log-odds farkının üsteli odds oranını verir."
        )
        st.latex(
            r"r=\operatorname{OR}_{b:a}=\frac{o_b}{o_a}="
            r"\exp\{(x^{(b)}-x^{(a)})'\beta\},\qquad "
            r"p_b=\frac{r p_a}{1-p_a+r p_a}."
        )
        st.markdown(
            r"Toplamsal $X_j$'de bir birim artış için $r=e^{\beta_j}$. "
            r"Referans ters çevrilirse oran $1/r$ olur. $r=2$ ise başlangıç olasılığı "
            r"%20 olan profilde yeni olasılık %33,3, %50 olan profilde %66,7'dir. "
            "Olasılık farkları sırasıyla 13,3 ve 16,7 yüzde puandır. "
            "CPS'de yaş için odds oranı yaklaşık 1,242, AME ise 4,4 yüzde puandır."
        )
        st.markdown(
            r"**Logit skoru (5.15).** $p_i=\Lambda(X_i'\beta)$. Bernoulli log-olabilirliğini "
            r"türetirken $Y_i/p_i-(1-Y_i)/(1-p_i)$, $p_i(1-p_i)X_i$ ile çarpılır."
        )
        st.latex(
            r"\boldsymbol s_i(\beta)=X_i(Y_i-p_i),\qquad"
            r"\sqrt n(\widehat\beta-\beta)\simeq\boldsymbol Q^{-1}n^{-1/2}\sum_i\boldsymbol s_i(\beta)"
        )
        st.markdown(
            r"**Sandviç (5.17).** Taylor açılımındaki $\boldsymbol Q$ negatif beklenen Hessian'dır. "
            r"$\boldsymbol\Omega$ skorun varyansıdır. Büyük sayılar yasası ve merkezi limit teoremi "
            r"limit kovaryansı $\boldsymbol Q^{-1}\boldsymbol\Omega\boldsymbol Q^{-1}$'i verir. Doğru belirtimde $\boldsymbol Q=\boldsymbol\Omega$."
        )
        st.markdown(
            r"**Yanlış belirtim örneği.** $T=-1,0,1$ eşit olasılıklı ve gerçek başarı "
            r"olasılıkları $(0{,}2,0{,}8,0{,}2)$ olsun. $T^2$ dışarıda bırakılınca "
            r"logit her profilde $p=0{,}4$ verir. Eğim için $Q_{TT}=0{,}16$ ve "
            r"$\Omega_{TT}=2/15$. Dayanıklı kovaryans bu sözde-gerçek hedefin "
            "belirsizliğini ölçer."
        )
    with st.expander("§5.8 · AME, MEM ve sonlu farkın standart hatası"):
        st.markdown(
            r"**AME ve MEM.** Sürekli değişkende önce her gözlem için türev alıp ortalamak "
            r"AME'dir. MEM, türevi tek bir noktada, $\overline X$'te alır. "
            "Ayrık değişkende iki uygulanabilir tasarım için olasılıkların farkını alın."
        )
        st.latex(
            r"\widehat{\mathrm{AME}}_j=\frac1n\sum_i \widehat\beta_jg(X_i'\widehat\beta),"
            r"\qquad \widehat{\mathrm{MEM}}_j=\widehat\beta_jg(\overline X'\widehat\beta)"
        )
        st.markdown(
            r"**Delta yöntemi.** $h(\widehat\beta)$ bir etki tahmini olsun. "
            r"$h(\widehat\beta)-h(\beta)\simeq a'(\widehat\beta-\beta)$ açılımından "
            r"$se=\sqrt{\widehat a'\widehat{\boldsymbol V}_{\widehat\beta}\widehat a}$ elde edilir. "
            r"AME için $e_j$, $j$'inci birim vektördür. Ayrık değişken için $X_i(1)$ ve "
            r"$X_i(0)$, aynı gözlemin iki uygulanabilir tasarımıdır."
        )
        st.latex(
            r"\begin{aligned}"
            r"a_{\mathrm{AME}}(b)&=\frac1n\sum_i\{e_jg(X_i'b)+b_jg'(X_i'b)X_i\},\\"
            r"a_{\mathrm{fark}}(b)&=\frac1n\sum_i"
            r"\{g(X_i(1)'b)X_i(1)-g(X_i(0)'b)X_i(0)\}."
            r"\end{aligned}"
        )
        st.markdown(
            "Uygulama Adım 4'te CPS tablosunun standart hataları bu gradyanlardan ve "
            "dayanıklı katsayı kovaryansından gelir. Tablo, etki hesabında gözlenen "
            "profilleri sabit tutar. Anakütle AME'sinin çıkarımı kovaryat dağılımının "
            "örnekleme değişkenliğini de içerir."
        )
    with st.expander("§5.10–5.12 · Çok kategorili, sıralı ve sayım sonuçları"):
        st.markdown(
            "Her birey otomobil, otobüs veya tren gibi sırasız seçeneklerden birini seçer. "
            "Kategori kodları seçenekler arasında mesafe göstermez. Model seçim olasılıklarını "
            "birlikte belirler ve toplamları birdir. Örneğin otomobil olasılığı 0,50, otobüs "
            "olasılığı 0,30 ise tren olasılığı 0,20'dir. Gizli fayda yorumunda birey, "
            "gözlenen ve gözlenmeyen bileşenleri olan faydası en yüksek seçeneği seçer."
        )
        st.markdown(
            r"**Sırasız kategoriler.** $V_j=x'\beta_j$ alternatif indeksidir. Multinomial "
            r"Logit'te $P_j=e^{V_j}/\sum_m e^{V_m}$ ve $P_j/P_m=e^{V_j-V_m}$ (IIA). "
            r"Multinomial Probit normal fayda hataları kullanır. Genel model, baz alternatife "
            "göre fayda farklarının hata kovaryansını modelleyerek yakın ikamelere izin verir."
        )
        st.latex(
            r"P_j(x)=\int_{-\infty}^{\infty}\phi(u)"
            r"\prod_{m\ne j}\Phi(u+V_j-V_m)\,du\quad"
            r"\text{(bağımsız standart normal fayda hataları)}"
        )
        st.markdown(
            r"**Sıralı kategoriler.** $P_j(x)=G(\alpha_j-x'\beta)-G(\alpha_{j-1}-x'\beta)$. "
            "Eşik ve eğim birlikte tahmin edilir. Pozitif bir eğim alt kategori olasılığını "
            "azaltır, üst kategori olasılığını artırır. Orta kategorinin etkisi profile bağlıdır."
        )
        st.markdown(
            r"**Sayım.** PPML, $X_i\{Y_i-\lambda(X_i)\}$ skorunu kullanır. "
            r"Koşullu ortalama $\lambda(X)=\exp(X'\beta)$ doğruysa, varyans farklı "
            r"olduğunda da ortalama eğimleri tahmin edilebilir. Bir birimlik değişimde "
            r"beklenen sayı oranı $e^{\beta_j}$, maruziyet $T_i$ ile ortalama "
            r"$T_i\exp(X_i'\beta)$ olur."
        )
    application, intuition, self_test = topic_tabs(TOPIC_KEY)
    with application:
        render_lab(get_lab(TOPIC_KEY))
    with intuition:
        render_experiments(KONU05_EXPERIMENTS)
    with self_test:
        render_quiz(get_quiz(TOPIC_KEY))
