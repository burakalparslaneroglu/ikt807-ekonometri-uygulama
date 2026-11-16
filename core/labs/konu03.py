"""Konu 3 uygulama laboratuvarı: rastgele atama ile seçilmiş alt grubu ayırmak.

Ders notları §3.8'in (Adım 1–4 ve §3.8.5) birebir karşılığıdır. Veri: Hansen'in
DDK2011 dosyası (Duflo, Dupas ve Kremer 2011, Kenya okul deneyi). Her ``Check`` notlarda
basılı bir sayıdır; p-değerleri notlardaki gibi normal yaklaşımla hesaplanır.
"""

from __future__ import annotations

from core.labs.spec import (
    OLS,
    Check,
    CoefTarget,
    DropMissing,
    EffectTable,
    LabSpec,
    LabStep,
    LoadHansen,
    ModelTarget,
    NoteRef,
    ReproClass,
    StatTarget,
)

SECTION = "3.8"
FRAME = "ddk"
CLUSTER = "schoolid"
CONTROLS = ("std_mark", "girl", "agetest", "sbm", "etpteacher")
BALANCE = (
    ("std_mark", "Başlangıç standart puanı", -0.0314, 0.0140, 0.024),
    ("girl", "Kadın öğrenci", 0.0225, 0.0128, 0.079),
    ("agetest", "Test yaşı", 0.1820, 0.0850, 0.032),
    ("sbm", "Okul yönetim komitesi (SBM)", 0.0150, 0.0924, 0.871),
    ("etpteacher", "Ek öğretmen", -0.0217, 0.0119, 0.067),
)

P_VALUE_NOTE = (
    "p-değerleri notlardaki gibi normal yaklaşımla hesaplanır: $2\\Phi(-|t|)$. Stata `estimates table` "
    "küme-dayanıklı SH için t(G−1) dağılımını (G = okul sayısı), R `coeftest` ise t(n−k) dağılımını "
    "kullanır; bu yüzden yazılım tablolarındaki p-değerleri üçüncü basamakta farklı görünebilir "
    "(ör. ham fark için Stata 0,076). Kontrol satırları üç dilde de normal yaklaşımı kullanır. Küme "
    "düzeltmesi $G/(G-1)\\cdot(N-1)/(N-K)$ üç dilde aynıdır; standart hatalar birebir tutar."
)


def _coef(model: str, term: str, expected: float, label: str, quantity: str = "coef", decimals: int = 4) -> Check:
    return Check(label, CoefTarget(model, term, quantity), expected, decimals)


def _balance_model(variable: str) -> OLS:
    return OLS(f"d_{variable}", FRAME, variable, ("tracking",), vcov="cluster", cluster=CLUSTER)


STEPS = (
    LabStep(
        number=1,
        title="Araştırma sorusu ve atama birimi",
        note=NoteRef(SECTION, 1),
        explanation=(
            "Her okul öğrencileri iki şubeye ayırır. **Tracking** okullarında şubeler başlangıç "
            "puanına göre, diğer okullarda ise kurayla oluşturulur. Hangi kuralın uygulanacağı "
            "**okul düzeyinde** rassal atanır. Gözlem birimi öğrencidir. Aynı okul içindeki bağımlılık "
            "için okul-kümeli standart hata kullanılır."
        ),
        operations=(
            LoadHansen("ddk2011", "DDK2011.dta", FRAME),
            DropMissing(FRAME, ("totalscore", "tracking", CLUSTER),
                        "Analiz örneklemi: toplam puanı, tedavi durumu ve okulu gözlenen öğrenciler"),
        ),
        checks=(Check("Analiz örneklemi (N)", StatTarget(FRAME, "totalscore", "count"), 5795, decimals=0),),
        takeaway=(
            "Sorumuz, başarıya göre gruplama kuralına atanmanın öğrencinin dönem sonu puanına ortalama etkisidir. "
            "Nedensel yorumu okulların kurayla iki kurala ayrılması destekler. Önce oluşan grupların "
            "gözlenen özelliklerini karşılaştıracağız."
        ),
        code_note=(
            "Hansen'in DDK2011 dosyası toplam puanı eksik öğrencileri zaten dışarıda bırakır; eksik değer "
            "ayıklaması burada analiz örneklemini açıkça tanımlamak için yazılmıştır (0 gözlem çıkar)."
        ),
    ),
    LabStep(
        number=2,
        title="Denge tablosunu mekanik bir sınav gibi okumamak",
        note=NoteRef(SECTION, 2, ("Tablo 3.1",)),
        explanation=(
            "Bu adımda sonuç puanının yerine tabloda adı verilen özelliği koyuyoruz. "
            "$x_i=\\alpha+\\delta\\,tracking_i+e_i$ regresyonunda $\\hat\\delta$, tracking okullarındaki "
            "öğrenci ortalamasından diğer okullardaki öğrenci ortalamasının çıkarılmasıdır. "
            "Her satır o özelliğin gözlendiği öğrencileri kullanır."
        ),
        operations=tuple(_balance_model(variable) for variable, *_ in BALANCE)
        + (
            EffectTable(
                tuple((label, f"d_{variable}", "tracking") for variable, label, *_ in BALANCE),
                "tablo_31",
                title="Tablo 3.1: tracking grupları arasında seçilmiş özelliklerin farkları",
                se_label="Küme SH",
            ),
        ),
        checks=tuple(
            check
            for variable, label, difference, se, p in BALANCE
            for check in (
                _coef(f"d_{variable}", "tracking", difference, f"{label}: fark"),
                _coef(f"d_{variable}", "tracking", se, f"{label}: küme SH", "se"),
                _coef(f"d_{variable}", "tracking", p, f"{label}: p-değeri", "p", 3),
            )
        ),
        reproducibility=ReproClass.CONVENTION,
        takeaway=(
            "Başlangıç standart puanı farkı −0,0314 ve p=0,024. İlk sayı farkın büyüklüğünü, p-değeri "
            "ise sıfır farka göre standart hatasıyla değerlendirildiğinde ne kadar sıra dışı göründüğünü anlatır. "
            "Okulları yeniden kurayla ayırsak başlangıç ortalamaları biraz değişirdi. Kuranın nasıl yapıldığını "
            "deney protokolünden öğreniriz. Denge tablosu gerçekleşen örneklemi betimler. Sırada aynı hesabı "
            "dönem sonu puanına uygulayacağız."
        ),
        code_note=P_VALUE_NOTE,
    ),
    LabStep(
        number=3,
        title="Ham fark ile kovaryat ayarlı tahmini karşılaştırmak",
        note=NoteRef(SECTION, 3, ("Tablo 3.2",)),
        explanation=(
            "**Ham fark:** $totalscore_i=\\alpha+\\theta\\,tracking_i+e_i$. **Kovaryat ayarlı** model başlangıç "
            "standart puanını, kadın göstergesini, test yaşını, SBM ve ek öğretmen göstergelerini ekler. İki "
            "modelde de standart hatalar okul düzeyinde kümelenir. Kovaryat ayarlı modelde yalnız bütün "
            "kontrolleri gözlenen öğrenciler kalır."
        ),
        operations=(
            OLS("ham", FRAME, "totalscore", ("tracking",), vcov="cluster", cluster=CLUSTER),
            OLS("ayarli", FRAME, "totalscore", ("tracking", *CONTROLS), vcov="cluster", cluster=CLUSTER),
            EffectTable(
                (("Ham fark", "ham", "tracking"), ("Kovaryat ayarlı", "ayarli", "tracking")),
                "tablo_32",
                title="Tablo 3.2: tracking etkisi için iki temel tahmin",
                se_label="Küme SH",
            ),
        ),
        checks=(
            _coef("ham", "tracking", 1.258, "Ham fark: τ̂", decimals=3),
            _coef("ham", "tracking", 0.704, "Ham fark: küme SH", "se", 3),
            _coef("ham", "tracking", 0.074, "Ham fark: p-değeri", "p", 3),
            Check("Ham fark: n", ModelTarget("ham", "nobs"), 5795, decimals=0),
            _coef("ayarli", "tracking", 1.375, "Kovaryat ayarlı: τ̂", decimals=3),
            _coef("ayarli", "tracking", 0.699, "Kovaryat ayarlı: küme SH", "se", 3),
            _coef("ayarli", "tracking", 0.049, "Kovaryat ayarlı: p-değeri", "p", 3),
            Check("Kovaryat ayarlı: n", ModelTarget("ayarli", "nobs"), 5135, decimals=0),
        ),
        reproducibility=ReproClass.CONVENTION,
        takeaway=(
            "Sıfır etki için çift taraflı testte tahminleri okul-kümeli standart hatalarına böleriz. "
            "Ham ve ayarlı model için oranlar yaklaşık 1,79 ve 1,97. İkincisi 1,96 eşiğini az farkla aşar. "
            "Nokta tahminleri 1,258 ve 1,375 puandır. Yaklaşık %95 güven aralıkları [−0,121; 2,637] "
            "ve [0,006; 2,745]. Eşik test kararını değiştirir. Etki büyüklüğünü nokta tahmini ve aralığıyla "
            "değerlendiririz. Hem kovaryatlar hem de örneklem değişir (5.795 → 5.135). "
            "Kovaryatların katkısını görmek için ham modeli de aynı 5.135 öğrenciyle tahmin etmek gerekir."
        ),
        code_note=P_VALUE_NOTE,
    ),
    LabStep(
        number=4,
        title="Aynı veride seçilmiş bir grubun neden nedensel karşılaştırma olmadığını görmek",
        note=NoteRef(SECTION, 4),
        explanation=(
            "İlk üç adımda okullar arası politika farkını inceledik. Şimdi yalnız tracking okullarındayız. "
            "**Alt başarı şubesi**, o okulun başlangıç sınavı sıralamasında alt yarıdaki öğrenciler için "
            "oluşturulur. **lowstream=1** alt şubeye, **lowstream=0** üst şubeye ilk atamayı gösterir. "
            "$std\\_mark_i=\\alpha+\\delta\\,lowstream_i+e_i$ regresyonuyla iki şubenin başlangıç "
            "standart puanı farkını hesaplarız."
        ),
        operations=(
            OLS("akim", FRAME, "std_mark", ("lowstream",), vcov="cluster", cluster=CLUSTER, where=("tracking", 1.0)),
            EffectTable(
                (("Tracking okullarında düşük akış (lowstream)", "akim", "lowstream"),),
                "akim_tablosu",
                title="Seçilmiş grup: düşük akıştaki öğrencilerin başlangıç puanı farkı",
                se_label="Küme SH",
            ),
        ),
        checks=(
            _coef("akim", "lowstream", -1.574, "δ̂ (lowstream)", decimals=3),
            _coef("akim", "lowstream", 0.016, "Küme SH", "se", 3),
        ),
        takeaway=(
            "Alt şube, daha başlangıçta ortalama 1,574 standartlaştırılmış puan birimi geridedir. "
            "Bu fark şubelerin oluşturulma kuralını gösterir. Dönem sonu farkı ise şubenin olası etkisini "
            "ve başlangıçtan gelen ayrışmayı birlikte yansıtabilir. Bu adımın amacı §3.3'teki seçim farkını "
            "aynı veri setinde gözle görünür kılmaktır."
        ),
        code_note=(
            "Kodda kritik satır yalnız regresyon formülü değildir: küme değişkeni (`schoolid`) atama biriminin "
            "okul olduğunu çıkarım aşamasına taşır. Tedavi okul, firma, köy veya bölge düzeyinde atanmışsa "
            "standart hata stratejisi de bu tasarımla uyumlu olmalıdır."
        ),
    ),
    LabStep(
        number=5,
        title="Makale çıktısını okurken sorulacak tanımlama soruları",
        note=NoteRef("3.8.5", 0),
        explanation=(
            "1. **Tasarım.** Hangi politika, hangi birime ve hangi kuralla atanmıştır? "
            "Denge tablosu gerçekleşen örneklem hakkında ne gösteriyor?\n"
            "2. **Tahmin ve belirsizlik.** Ham ve ayarlı modeller hangi öğrencileri kullanıyor? "
            "Kovaryatlar ne zaman ölçülmüş ve standart hatalar hangi düzeyde kümelenmiş? "
            "Katsayılar ve güven aralıkları, yüzde 5 eşiğiyle değişen test kararının yanında nasıl okunmalı?\n"
            "3. **Yorum sınırı.** Okullar arası politika farkı ile alt ve üst şube arasındaki ham fark "
            "hangi farklı soruları yanıtlıyor?"
        ),
        takeaway=(
            "Tanımlama, regresyon komutundan önce gelir. Aynı OLS komutu rastgele atanmış bir tedavi katsayısı "
            "için nedensel bir estimand'ı tahmin edebilirken, seçilmiş bir grup göstergesi için yalnız koşullu "
            "ilişkiyi özetleyebilir. Yöntemin adı değil, değişkenin veri üretim sürecindeki rolü nedensel "
            "yorumu belirler."
        ),
    ),
)


KONU03_LAB = LabSpec(
    topic_key="konu03",
    title="Rastgele Atama ile Seçilmiş Alt Grubu Ayırmak",
    dataset="ddk2011",
    note_section=SECTION,
    steps=STEPS,
    labels=(
        ("(sabit)", "Sabit"),
        ("totalscore", "Toplam test puanı"),
        ("tracking", "Tracking"),
        ("schoolid", "Okul"),
        ("std_mark", "Başlangıç standart puanı"),
        ("girl", "Kadın öğrenci"),
        ("agetest", "Test yaşı"),
        ("sbm", "Okul yönetim komitesi (SBM)"),
        ("etpteacher", "Ek öğretmen"),
        ("lowstream", "Düşük akış (lowstream)"),
        ("ham", "Ham fark"),
        ("ayarli", "Kovaryat ayarlı"),
        ("akim", "Akım karşılaştırması"),
    ),
)
