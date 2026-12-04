"""Konu 04: araçsal değişkenler ve 2SLS.

Uygulama sekmesi ders notları §4.13'yi Hansen'in Card1995 verisiyle adım adım yeniden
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
    with st.expander("§4.9 · GMM tahmini ve iki adımlı etkin ağırlık"):
        st.markdown(
            r"2SLS, örneklem momentlerini $\boldsymbol W=(\boldsymbol Z'\boldsymbol Z/n)^{-1}$ "
            r"ağırlığıyla birleştirir. GMM aynı momentleri kullanır ve ağırlık matrisinin seçimine izin verir."
        )
        st.latex(
            r"\widehat{\boldsymbol g}(b)=n^{-1}\sum_i Z_i(Y_i-X_i'b),\qquad"
            r"Q_n(b;\boldsymbol W)=\widehat{\boldsymbol g}(b)'\boldsymbol W\widehat{\boldsymbol g}(b)"
        )
        st.markdown(
            r"GMM, $Q_n(b;\boldsymbol W)$ ölçütünü minimize eden katsayıyı seçer. "
            r"Etkin ağırlığı şu adımlarla tahmin edin."
        )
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
    with st.expander("§4.10–4.12 · Hangi test hangi hipotezi sınar?"):
        st.markdown(
            r"**Üç ayrı soru (§4.10).** Sıfır ilişki testi $H_0:\pi=0$ der. "
            r"Zayıf araç tanısı, ilk aşamadaki ilişkinin yeterli olup olmadığını sınar. "
            r"Anderson–Rubin ise yapısal katsayı için $H_0:\beta=b_0$'ı sınar."
        )
        st.markdown(
            r"**Tek endojen regresör ve tek araç · Stock–Yogo.** "
            r"İlk aşama $X_i=\pi Z_i+W_i'\delta+v_i$ olsun. "
            r"$q_Z$ arındırılmış araç varyansı ve $\sigma_v^2$ ilk aşama hata varyansıdır."
        )
        st.latex(
            r"\mu^2=\frac{n\pi^2q_Z}{\sigma_v^2},\qquad "
            r"H_0:\mu^2\leq\mu_\star^2,\qquad H_a:\mu^2>\mu_\star^2."
        )
        st.markdown(
            r"1. **Hipotez.** $H_0$ ilk aşama gücünün eşikte veya altında olduğunu söyler. "
            r"Her aday $\mu^2$ için, gerçek $H_0:\beta=b_0$ altında nominal %5'lik yapısal Wald "
            r"testinin yanlış ret olasılığı hesaplanır ve hata korelasyonu $\rho=\operatorname{Corr}(e,v)$ "
            r"üzerinden en kötü durum alınır. Bu olasılığı %10'a indiren güç $\mu_\star^2\simeq5{,}8$'dir."
            "\n"
            r"2. **İstatistik.** $X$'i yalnız kontrollere ve ardından aynı kontrollerle araca regres edin. "
            r"Klasik kısmi $F=t_\pi^2$'dir. $t_\pi=\widehat\pi/se_{\mathrm{klasik}}(\widehat\pi)$, "
            r"ilk aşama katsayısını standart hata biriminde ölçer. $se$ standart hatadır."
            "\n"
            r"3. **Referans.** Zayıf araç limitinde $t_\pi$'nin işaretli ortalama kaymasının karesi "
            r"$\mu^2$'dir. Dolayısıyla $F$'nin limiti $\chi^2_1(\mu^2)$ olur. %5 düzeyinde, "
            r"$H_0$ sınırındaki $\chi^2_1(\mu_\star^2)$'nin %95 kantili tablodan 16,38'dir."
            "\n"
            r"4. **Karar.** $F>16{,}38$ ise zayıflığı reddedin. $F=14$ ve hata serbestlik derecesi 100 "
            r"olduğunda $\pi=0$ reddedilir ($14>3{,}94$), zayıflık reddedilemez."
            "\n"
            r"5. **Yorum.** İlk aşamada ilişki olduğuna dair kanıt var. Seçilen Wald toleransı için "
            r"yeterli güç gösterilemedi. $\beta$ hakkındaki karar ayrı bir testin konusudur."
            "\n\n"
            "Klasik tablo koşullu sabit hata kovaryansı ve seri korelasyonsuzluk gerektirir. "
            "Heteroskedastisite, ilk aşama ve yapısal Wald testinin kalibrasyonunu değiştirebilir. "
            "HC Wald veya Kleibergen–Paap çıktısı bu tabloyla karşılaştırılmaz. "
            "Göreli yanlılık ölçütü ayrı bir tablo kullanır. $F>10$ kaba bir ön taramadır."
        )
        st.markdown(
            "**Tek endojen regresör ve tek araç · Montiel Olea–Pflueger**\n\n"
            "1. **Hipotez.** Nagar yanlılığı, 2SLS'nin zayıf araç limitindeki tahmin hatasının "
            "ikinci mertebe Taylor teriminin ortalamasıdır. Basitleştirilmiş 2SLS testinde "
            r"referansa göre en kötü yaklaşık yanlılığı $1/\mu_{\mathrm{eff}}^2$ üstten sınırlar. "
            r"$\mu_{\mathrm{eff}}^2$, ilk aşama sinyalini dayanıklı tahmin gürültüsüne göre "
            r"ölçekleyen güçtür. $H_0:\mu_{\mathrm{eff}}^2\leq1/\tau$ ve "
            r"$H_a:\mu_{\mathrm{eff}}^2>1/\tau$."
            "\n"
            r"2. **İstatistik.** Tek araçta $\widehat F_{\mathrm{eff}}="
            r"(\widehat\pi/se_{\mathrm{day}}(\widehat\pi))^2$. Standart hata veri yapısına "
            "göre HC, HAC veya küme kovaryansından gelir.\n"
            r"3. **Referans.** Yanlılık toleransı $\tau=0{,}10$ ise güç sınırı "
            r"$1/0{,}10=10$'dur. Tek araçta %5 düzeyindeki kritik değer, "
            r"$\chi^2_1(10)$ dağılımının %95 kantili olan 23,11'dir."
            "\n"
            r"4. **Karar.** Etkin $F$ 23,11'i aşarsa reddedin. Card'da "
            r"$\widehat F_{\mathrm{eff}}=t_{\mathrm{HC1}}^2=14{,}14$ ile zayıflığı reddedemeyiz."
            "\n"
            "5. **Yorum.** Ret, yaklaşık yanlılık toleransı için yeterli gücü destekler. "
            "Basitleştirilmiş test üst sınır kullandığı için ihtiyatlı olabilir.\n\n"
            "Az sayıda kümede veya kısa seride kovaryans tahmini kırılganlaşabilir. Tek endojen "
            "regresör ve birden fazla araç olduğunda etkin $F$, notlardaki iz formülüyle hesaplanır. "
            "Dayanıklı ortak Wald $F$ genellikle farklı bir sayı verir."
        )
        st.markdown(
            "**Birden fazla endojen regresör · Cragg–Donald**\n\n"
            "İki ilk aşamanın her birinde aynı kontrolleri ve iki aracı kullanın."
        )
        st.latex(
            r"\begin{aligned}"
            r"X_{2,1i}&=W_i'\delta_1+\pi_{11}Z_{1i}+\pi_{12}Z_{2i}+U_{2,1i},\\"
            r"X_{2,2i}&=W_i'\delta_2+\pi_{21}Z_{1i}+\pi_{22}Z_{2i}+U_{2,2i}."
            r"\end{aligned}"
        )
        st.markdown(
            r"Örneğin $\pi_{11}=\pi_{21}$ ise $Z_1$ iki regresörü aynı miktarda hareket ettirir "
            r"ve $X_{2,1}-X_{2,2}$ farkında katkısı silinir."
            "\n\n"
            r"1. **Hipotez.** En zayıf doğrusal bileşimin gücü $g_{\min}$ için "
            r"$H_0:g_{\min}\leq g_\star$ ve $H_a:g_{\min}>g_\star$. Eşik $g_\star$, "
            "model boyutuna ve seçilen Wald toleransına bağlıdır.\n"
            r"2. **İstatistik.** $X_i(a)=a_1X_{2,1i}+a_2X_{2,2i}$'yi önce $W_i$, sonra "
            r"$W_i,Z_{1i},Z_{2i}$ üzerine regres edin. Kısmi $F(a)$ değerlerinin en küçüğü "
            r"$F_{\mathrm{CD}}=\min_{a\ne0}F(a)$'dır."
            "\n"
            "3. **Referans.** Klasik hata koşullarında Stock–Yogo Tablo 5.2. İki endojen regresör, "
            "iki araç ve en çok %10 yapısal Wald yanlış ret toleransı için %5 kritik değer 7,03.\n"
            r"4. **Karar.** $F_{\mathrm{CD}}>7{,}03$ ise zayıflığı reddedin. Örnekte iki ayrı "
            r"$F$ de 15, farkın $F$'si 1. Tüm bileşimlerin minimumu en fazla 1 olduğu için reddedemeyiz."
            "\n"
            "5. **Yorum.** İki regresörün birlikte hareket etmesi yeterli değildir. "
            "İki ayrı etkiyi öğrenmek için ayrıştıkları bileşimlerde de araç bilgisi gerekir."
        )
        st.markdown(
            r"**Anderson–Rubin (§4.10.3).** $H_0:\beta=b_0$ için her gözlemde $Y_i-b_0X_i$ oluşturulur. "
            r"$b_0$ doğruysa geriye $W_i'\gamma+e_i$ kalır. Yardımcı regresyonda $W$ serbest kalır ve yalnız "
            r"dışlanmış araçların katsayıları birlikte sıfıra karşı sınanır."
        )
        st.latex(r"c=\lambda-b_0\pi=(\beta-b_0)\pi")
        st.markdown(
            r"Örneğin araç $X$'i 2, $Y$'yi 6 birim değiştiriyorsa $b_0=3$ için geriye 0, "
            r"$b_0=2$ için 2 kalır. Test bu farkı örnekleme belirsizliğiyle değerlendirir. "
            r"Hesap ilk aşama katsayısına bölme içermez."
        )
        st.markdown(
            r"**Aşırı tanımlama · §4.11.** $H_0$, ortak bir $\beta$'nın bütün araç momentlerini sağlamasıdır. Sargan, "
            r"homoskedastik durumda 2SLS yapısal artıklarının araç projeksiyonunu kullanır. Hansen $J$, "
            r"§4.9’daki iki adımlı etkin GMM ölçütünün minimumunu kullanır: $J=nQ_n(\widehat\beta_E;\widehat{\boldsymbol\Omega}^{-1})$. Her ikisi için "
            r"güçlü tanımlama altında asimptotik referans $\chi^2_{\ell-k}$ ve reddetme üst kuyruktadır."
        )
        st.markdown(
            r"**İçsellik · §4.12.** Geçerli ve güçlü araçlar $\mathbb E[Ze]=0$ kabul edilerek "
            r"$H_0:\mathbb E[X_2e]=0$, $H_a:\mathbb E[X_2e]\ne0$ sınanır. "
            r"İlk aşama artıkları $\widehat u_2$, araçlarla açıklanamayan regresör kısmıdır. "
            r"Bu artıkların eklendiği kontrol fonksiyonu / genişletilmiş regresyon testi DWH ailesindendir "
            r"(Durbin, Wu ve Hausman)."
        )
        st.latex(r"Y_i=X_{1i}'b_1+X_{2i}'b_2+\widehat u_{2i}'a+\nu_i,\qquad H_0:a=0")
        st.markdown(
            r"**Klasik Wu–Hausman F.** Kısıtlı model özgün OLS, kısıtsız model artık eklenen regresyondur. "
            r"$q=k_2$ kısıt ve $p=k_1+2k_2$ katsayı için:"
        )
        st.latex(r"F_{WH}=\frac{(SSE_R-SSE_U)/q}{SSE_U/(n-p)}")
        st.markdown(
            r"$H_0$ altında koşullu normal, homoskedastik modelde referans tam $F_{q,n-p}$'dir. "
            r"Üst kritik değer aşılırsa veya $p$-değeri anlamlılık düzeyinden küçükse dışsallık reddedilir."
        )
        st.markdown(
            r"**Dayanıklı alternatif.** Aynı regresyonda $\widehat a$'nın HC / küme kovaryans bloğunu kullanın:"
        )
        st.latex(r"T_{\mathrm{HC}}=\widehat a'\widehat{\boldsymbol V}_{a,\mathrm{HC}}^{-1}\widehat a"
                 r"\ \xrightarrow{d}\ \chi^2_q\quad(H_0)")
        st.markdown(
            r"Büyük örneklemde üst kuyrukta reddedilir; küme sürümü yeterince çok bağımsız küme gerektirir. "
            r"HC kullanmak tam F dağılımı sağlamaz. Reddedememek dışsallığı kanıtlamaz."
        )
        st.markdown(
            r"**Hausman farkı.** $d=\widehat\beta_{2,2SLS}-\widehat\beta_{2,OLS}$ için "
            r"genel kovaryans $\boldsymbol V_d=\boldsymbol V_I+\boldsymbol V_O-\boldsymbol C-\boldsymbol C'$'dir. "
            r"Klasik $H_0$ altında etkin OLS ile fark ilişkisiz olduğundan $\boldsymbol C=\boldsymbol V_O$ "
            r"ve $\boldsymbol V_d=\boldsymbol V_I-\boldsymbol V_O$ olur. OLS ile 2SLS bağımsız değildir."
        )
        st.latex(r"H=d'(\widehat{\boldsymbol V}_I-\widehat{\boldsymbol V}_O)^{-1}d"
                 r"\ \xrightarrow{d}\ \chi^2_q\quad(H_0)")
        st.markdown(
            r"Aynı örneklem ve ortak klasik varyans tahminiyle $H=qF_{WH}$; hesap farklı, hipotez aynıdır. "
            r"Heteroskedastisitede çapraz kovaryans sadeleşmez; iki ayrı HC matrisini çıkarmak yerine "
            r"artık ekleme regresyonunun dayanıklı Wald testi kullanılabilir. "
        )
        st.markdown(
            r"**Artımlı $C$ testi · §4.12.4.** $Z$ momentleri korunur. "
            r"$H_0:\mathbb E[X_2e]=0$ hipotezi için geniş kümeye $X_2e$ momentlerini ekleriz. "
            r"Her aday $b$ için $e_i(b)=Y_i-X_i'b$ olsun."
        )
        st.latex(
            r"\widehat{\boldsymbol g}_d(b)=n^{-1}\sum_i Z_i e_i(b),\qquad"
            r"\widehat{\boldsymbol g}_g(b)=\begin{pmatrix}\widehat{\boldsymbol g}_d(b)\\"
            r"n^{-1}\sum_i X_{2i}e_i(b)\end{pmatrix}"
        )
        st.markdown(
            r"Yalnız $Z$ ile elde edilen başlangıç 2SLS artıklarıyla geniş moment kovaryansını "
            r"$\widehat{\boldsymbol\Omega}_g$ hesaplayın. Dar problem için bu kovaryansın "
            r"$\widehat{\boldsymbol\Omega}_{dd}$ bloğunu alın ve sonra tersini hesaplayın. "
            r"İki GMM ölçütünü kendi ağırlıklarıyla ayrı ayrı minimize edin."
        )
        st.latex(
            r"\begin{aligned}"
            r"J_{\text{dar}}&=n\min_b\widehat{\boldsymbol g}_d(b)'"
            r"\widehat{\boldsymbol\Omega}_{dd}^{-1}\widehat{\boldsymbol g}_d(b),\\"
            r"J_{\text{geniş}}&=n\min_b\widehat{\boldsymbol g}_g(b)'"
            r"\widehat{\boldsymbol\Omega}_g^{-1}\widehat{\boldsymbol g}_g(b),\\"
            r"C&=J_{\text{geniş}}-J_{\text{dar}}\xrightarrow{d}\chi^2_{k_2}\quad(H_0)."
            r"\end{aligned}"
        )
        st.markdown(
            r"Ortak kovaryansla geniş ölçüt, dar ölçüte negatif olmayan bir ek uyumsuzluk "
            r"terimi getirir. Bu yüzden $C\geq0$. Güçlü tanımlamada serbestlik derecesi, "
            r"eklenen bağımsız momentlerin sayısı $k_2$'dir. Örneğin $k_2=1$ ve "
            r"$C=5{,}5-1=4{,}5>3{,}84$ ise %5 düzeyinde dışsallığı reddederiz. "
            r"Yorum, başlangıçtaki $Z$ momentlerinin geçerliliğine koşulludur."
        )
    with st.expander("§4.13 · Card vaka çalışması ve yazılımla yeniden üretim"):
        st.markdown(
            "Eğitim yılının log ücret üzerindeki etkisini inceliyoruz. Yetenek ve aile koşulları "
            "hem eğitim süresini hem ücreti etkileyebilir. Dört yıllık kolej yakınlığı ulaşım ve taşınma "
            "maliyetlerini düşürerek eğitimi değiştirebilir. Ailelerin yer seçimi dışsallığı, "
            "yerel iş olanakları ise dışlama kısıtını tartışmayı gerektirir."
        )
        st.markdown(
            "Uygulama Adım 1–3'te aynı örneklem ve kontrollerle üç denklemi kurup sonuç tablosunu "
            "ve araç varsayımlarını okuyun. Adım 4'te aynı katsayıyı yazılımın IV komutu ve elle "
            "ikinci aşamayla karşılaştırın. Adım 5, sonuçların bir IV tablosunda nasıl raporlanacağını gösterir."
        )
    application, intuition, self_test = topic_tabs(TOPIC_KEY)
    with application:
        render_lab(get_lab(TOPIC_KEY))
    with intuition:
        render_experiments(KONU04_EXPERIMENTS)
    with self_test:
        render_quiz(get_quiz(TOPIC_KEY))
