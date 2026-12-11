# -*- coding: utf-8 -*-
"""
"Kendi Haritanda Teslimat Ajanı" Dönem Projesi
Öğrenci Ad Soyad : Emir Şefik Temel
Öğrenci No       : 2322120103
Bölge            : İstanbul / Tuzla – Tuzla Marina ve Çevresi

Not: Teknik kurallar gereği hiçbir sınıf (class) yapısı kullanılmamıştır.
Yalnızca standart kütüphaneler (csv, math, heapq, random, itertools) ve
grafik çizimi için matplotlib kullanılmıştır.
"""

import csv
import heapq
import itertools
import math
import random
import matplotlib.pyplot as plt

# =============================================================================
# SABİT PARAMETRELER
# =============================================================================
POPULASYON = 50
NESIL = 200
PC = 0.9
PM = 0.1
SEED_BASLANGIC = 2322120103


# =============================================================================
# 1. VERİ OKUMA FONKSİYONLARI
# =============================================================================
def noktalari_oku(dosya_yolu):
    """
    noktalar.csv dosyasını okuyarak {nokta_adi: (enlem, boylam)} sözlüğü döndürür.
    """
    noktalar = {}
    with open(dosya_yolu, mode="r", encoding="utf-8", newline="") as dosya:
        okuyucu = csv.DictReader(dosya)
        for satir in okuyucu:
            ad = satir["ad"].strip()
            enlem = float(satir["enlem"].strip())
            boylam = float(satir["boylam"].strip())
            noktalar[ad] = (enlem, boylam)
    return noktalar


def yollari_oku(dosya_yolu):
    """
    yollar.csv dosyasını okuyarak çift yönlü komşuluk listesi (graf) ve
    kenar listesi (a, b, km) döndürür.
    """
    graf = {}
    kenarlar = []
    with open(dosya_yolu, mode="r", encoding="utf-8", newline="") as dosya:
        okuyucu = csv.DictReader(dosya)
        for satir in okuyucu:
            a = satir["a"].strip()
            b = satir["b"].strip()
            km = float(satir["km"].strip())

            graf.setdefault(a, []).append((b, km))
            graf.setdefault(b, []).append((a, km))
            kenarlar.append((a, b, km))

    # Deterministik komşu sırası için alfabetik sıralama
    for dugum in graf:
        graf[dugum].sort(key=lambda x: x[0])

    return graf, kenarlar


# =============================================================================
# 2. HAVERSINE SEZGİSEL FONKSİYONU
# =============================================================================
def haversine(enlem1, boylam1, enlem2, boylam2):
    """
    İki enlem/boylam koordinatı arasındaki kuş uçuşu mesafeyi (km) hesaplar.
    Dünya yarıçapı R = 6371.0 km olarak alınır.
    """
    R = 6371.0
    phi1 = math.radians(enlem1)
    phi2 = math.radians(enlem2)
    dphi = math.radians(enlem2 - enlem1)
    dlambda = math.radians(boylam2 - boylam1)

    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return R * c


def haversine_sezgisel_olustur(noktalar):
    """
    Verilen noktalar sözlüğü için (dugum, hedef) -> haversine_km fonksiyonu üretir.
    """
    def h_fonk(dugum, hedef):
        lat1, lon1 = noktalar[dugum]
        lat2, lon2 = noktalar[hedef]
        return haversine(lat1, lon1, lat2, lon2)

    return h_fonk


# =============================================================================
# 3. A* (A-YILDIZ) ALGORİTMASI
# =============================================================================
def a_yildiz(graf, baslangic, hedef, h_fonk=None):
    """
    A* en kısa yol arama algoritması.
    - Değerlendirme fonksiyonu: f(n) = g(n) + h(n)
    - Öncelik kuyruğu: heapq
    - Hedef testi: düğüm kuyruktan çıkarılırken (pop) yapılır.
    - Eşitlik bozma: f değeri eşitse düğüm adına göre alfabetik sıra uygulanır.
    - h_fonk None verilirse h = 0 (bilgisiz arama / Uniform Cost Search) çalışır.

    Döndürür: (yol_listesi, toplam_mesafe_km, acilan_dugumler_listesi)
    """
    h_baslangic = 0.0 if h_fonk is None else float(h_fonk(baslangic, hedef))

    # Kuyruk elemanı: (f_yuvarlanmis, dugum_adi, g_maliyeti, yol)
    # Kayan nokta birikme hatalarını önlemek için f 9 ondalık basamağa yuvarlanır.
    kuyruk = [(round(h_baslangic, 9), baslangic, 0.0, [baslangic])]
    en_iyi_g = {baslangic: 0.0}
    kapali = set()
    acilan_dugumler = []

    while kuyruk:
        _, mevcut, g_mevcut, yol = heapq.heappop(kuyruk)

        # Daha önce açılmış bir düğümün eski kuyruk kaydı ise atla
        if mevcut in kapali:
            continue

        kapali.add(mevcut)
        acilan_dugumler.append(mevcut)

        # Hedef testi düğüm kuyruktan çıkarıldığında (pop) yapılır
        if mevcut == hedef:
            return yol, g_mevcut, acilan_dugumler

        # Komşuları genişlet
        for komsu, kenar_km in graf.get(mevcut, []):
            if komsu in kapali:
                continue

            yeni_g = g_mevcut + kenar_km
            if yeni_g < en_iyi_g.get(komsu, float("inf")):
                en_iyi_g[komsu] = yeni_g
                h_komsu = 0.0 if h_fonk is None else float(h_fonk(komsu, hedef))
                f_komsu = yeni_g + h_komsu
                heapq.heappush(
                    kuyruk,
                    (round(f_komsu, 9), komsu, yeni_g, yol + [komsu]),
                )

    return None, float("inf"), acilan_dugumler


# =============================================================================
# 4. SİMETRİK MESAFE MATRİSİ OLUŞTURMA
# =============================================================================
def mesafe_matrisi_olustur(graf, dugumler, h_fonk=None):
    """
    Verilen düğüm listesindeki tüm ikili çiftler için A* algoritması ile
    gerçek yol mesafelerini hesaplar ve simetrik mesafe matrisi döndürür.
    """
    matris = {u: {v: 0.0 for v in dugumler} for u in dugumler}

    # Yönsüz graf olduğundan yalnızca üst üçgendeki (n*(n-1)/2) çift hesaplanır
    n = len(dugumler)
    for i in range(n):
        for j in range(i + 1, n):
            u = dugumler[i]
            v = dugumler[j]
            _, mesafe, _ = a_yildiz(graf, u, v, h_fonk=h_fonk)
            matris[u][v] = mesafe
            matris[v][u] = mesafe

    return matris


# =============================================================================
# 5. GENETİK ALGORİTMA (TSP TESLİMAT TURU OPTİMİZASYONU)
# =============================================================================
def tur_uzunlugu_hesapla(depo, sira, matris):
    """
    Depodan başlayıp 'sira' listesindeki tüm adresleri ziyaret ederek
    depoya dönen toplam tur uzunluğunu (km) hesaplar.
    """
    toplam = matris[depo][sira[0]]
    for i in range(len(sira) - 1):
        toplam += matris[sira[i]][sira[i + 1]]
    toplam += matris[sira[-1]][depo]
    return toplam


def rulet_secimi(populasyon, uygunluklar):
    """
    Uygunluk değerleriyle orantılı rulet tekerleği seçimi yapar ve
    bir ebeveyn bireyin kopyasını döndürür.
    """
    toplam_uygunluk = sum(uygunluklar)
    esik = random.uniform(0.0, toplam_uygunluk)
    birikimli = 0.0
    for birey, uyg in zip(populasyon, uygunluklar):
        birikimli += uyg
        if birikimli >= esik:
            return birey[:]
    return populasyon[-1][:]


def order_crossover(ebeveyn1, ebeveyn2):
    """
    Permütasyon kodlama için Order Crossover (OX) operatörü.
    İki rastgele kesim noktası arasındaki gen segmentini korur,
    kalan genleri diğer ebeveyndeki sırasına göre yerleştirir.
    """
    n = len(ebeveyn1)
    if n < 2:
        return ebeveyn1[:], ebeveyn2[:]

    p1, p2 = sorted(random.sample(range(n), 2))

    def cocuk_uret(e1, e2):
        cocuk = [None] * n
        cocuk[p1 : p2 + 1] = e1[p1 : p2 + 1]
        mevcut_genler = set(cocuk[p1 : p2 + 1])

        # p2+1'den başlayarak dairesel sırada eksik genleri e2'den al
        eklenecekler = []
        for k in range(n):
            gen = e2[(p2 + 1 + k) % n]
            if gen not in mevcut_genler:
                eklenecekler.append(gen)

        ek_indeks = 0
        for k in range(n):
            konum = (p2 + 1 + k) % n
            if cocuk[konum] is None:
                cocuk[konum] = eklenecekler[ek_indeks]
                ek_indeks += 1
        return cocuk

    return cocuk_uret(ebeveyn1, ebeveyn2), cocuk_uret(ebeveyn2, ebeveyn1)


def swap_mutasyonu(birey, pm):
    """
    Verilen mutasyon olasılığı (pm) ile bireydeki iki rastgele genin yerini değiştirir.
    """
    yeni_birey = birey[:]
    if len(yeni_birey) >= 2 and random.random() < pm:
        i, j = random.sample(range(len(yeni_birey)), 2)
        yeni_birey[i], yeni_birey[j] = yeni_birey[j], yeni_birey[i]
    return yeni_birey


def genetik_algoritma(
    depo,
    adresler,
    matris,
    populasyon_boyutu=POPULASYON,
    nesil_sayisi=NESIL,
    pc=PC,
    pm=PM,
    seed=None,
):
    """
    Teslimat turu için Genetik Algoritma:
    - Permütasyon kodlama (adresler)
    - Uygunluk fonksiyonu: f = 1 / tur_uzunlugu
    - Rulet seçimi
    - Order Crossover (OX, olasılık = pc)
    - Swap mutasyonu (olasılık = pm)
    - Elitizm: her neslin en iyi 1 bireyi doğrudan sonraki nesle aktarılır.

    Döndürür: (en_iyi_birey, en_iyi_mesafe, en_iyi_gecmisi, ortalama_gecmisi)
    """
    if seed is not None:
        random.seed(seed)

    # Başlangıç popülasyonunu rastgele permütasyonlarla oluştur
    populasyon = []
    for _ in range(populasyon_boyutu):
        birey = list(adresler)
        random.shuffle(birey)
        populasyon.append(birey)

    en_iyi_gecmisi = []
    ortalama_gecmisi = []
    genel_en_iyi_birey = None
    genel_en_iyi_mesafe = float("inf")

    for _ in range(nesil_sayisi):
        # Mevcut popülasyonun tur uzunluklarını ve uygunluklarını hesapla
        mesafeler = [tur_uzunlugu_hesapla(depo, b, matris) for b in populasyon]
        uygunluklar = [1.0 / m for m in mesafeler]

        # Neslin en iyi ve ortalama değerlerini kaydet
        en_iyi_indeks = min(range(populasyon_boyutu), key=lambda idx: mesafeler[idx])
        nesil_en_iyi_mesafe = mesafeler[en_iyi_indeks]
        nesil_en_iyi_birey = populasyon[en_iyi_indeks][:]
        nesil_ortalama = sum(mesafeler) / populasyon_boyutu

        en_iyi_gecmisi.append(nesil_en_iyi_mesafe)
        ortalama_gecmisi.append(nesil_ortalama)

        if nesil_en_iyi_mesafe < genel_en_iyi_mesafe:
            genel_en_iyi_mesafe = nesil_en_iyi_mesafe
            genel_en_iyi_birey = nesil_en_iyi_birey[:]

        # Elitizm: en iyi 1 bireyi değiştirmeden yeni nesle aktar
        yeni_populasyon = [nesil_en_iyi_birey[:]]

        # Popülasyon dolana kadar seçim, çaprazlama ve mutasyon uygula
        while len(yeni_populasyon) < populasyon_boyutu:
            ebeveyn1 = rulet_secimi(populasyon, uygunluklar)
            ebeveyn2 = rulet_secimi(populasyon, uygunluklar)

            if random.random() < pc:
                cocuk1, cocuk2 = order_crossover(ebeveyn1, ebeveyn2)
            else:
                cocuk1, cocuk2 = ebeveyn1[:], ebeveyn2[:]

            cocuk1 = swap_mutasyonu(cocuk1, pm)
            yeni_populasyon.append(cocuk1)

            if len(yeni_populasyon) < populasyon_boyutu:
                cocuk2 = swap_mutasyonu(cocuk2, pm)
                yeni_populasyon.append(cocuk2)

        populasyon = yeni_populasyon

    return genel_en_iyi_birey, genel_en_iyi_mesafe, en_iyi_gecmisi, ortalama_gecmisi


# =============================================================================
# 6. KABA KUVVET (EXHAUSTIVE SEARCH) - GERÇEK GLOBAL OPTİMUM (8! = 40.320)
# =============================================================================
def kaba_kuvvet_optimum_bul(depo, adresler, matris):
    """
    itertools.permutations ile tüm permütasyonları tarayarak
    gerçek global optimum turu ve uzunluğunu bulur.
    """
    en_iyi_sira = None
    en_iyi_mesafe = float("inf")
    taranan_sayisi = 0

    for perm in itertools.permutations(adresler):
        taranan_sayisi += 1
        mesafe = tur_uzunlugu_hesapla(depo, perm, matris)
        if mesafe < en_iyi_mesafe:
            en_iyi_mesafe = mesafe
            en_iyi_sira = list(perm)

    return en_iyi_sira, en_iyi_mesafe, taranan_sayisi


# =============================================================================
# 7. GRAFİK ÇİZİM FONKSİYONLARI
# =============================================================================
def nesil_grafigi_ciz(en_iyi_gecmisi, ortalama_gecmisi, global_opt_km, seed, dosya_adi):
    """
    İlk çalıştırma (seed = 2322120103, pm = 0.1) için nesillere göre
    en iyi ve ortalama tur uzunluğunu çizip PNG olarak kaydeder.
    """
    nesiller = list(range(1, len(en_iyi_gecmisi) + 1))

    plt.figure(figsize=(10, 6))
    plt.plot(
        nesiller,
        en_iyi_gecmisi,
        color="#D62728",
        linewidth=2.2,
        label="En İyi Tur Uzunluğu (km)",
    )
    plt.plot(
        nesiller,
        ortalama_gecmisi,
        color="#1F77B4",
        linewidth=1.8,
        alpha=0.85,
        label="Popülasyon Ortalaması (km)",
    )
    plt.axhline(
        y=global_opt_km,
        color="#2CA02C",
        linestyle="--",
        linewidth=1.5,
        label=f"Gerçek Global Optimum ({global_opt_km:.2f} km)",
    )

    plt.title(
        f"Genetik Algoritma Yakınsama Grafiği (Tuzla Marina)\n"
        f"POP={POPULASYON}, NESİL={NESIL}, pc={PC}, pm={PM}, seed={seed}",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlabel("Nesil", fontsize=11)
    plt.ylabel("Tur Uzunluğu (km)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="center right", fontsize=10)
    plt.tight_layout()
    plt.savefig(dosya_adi, dpi=150)
    plt.close()


def harita_rota_ciz(noktalar, kenarlar, graf, depo, en_iyi_sira, en_iyi_mesafe, h_fonk, dosya_adi):
    """
    Tüm 12 noktayı, gri mevcut yolları ve GA'nın bulduğu en iyi teslimat turunu
    (duraklar arası gerçek A* yolları kırmızı çizgiyle, ziyaret sıra numaralarıyla)
    çizip PNG olarak kaydeder.
    """
    plt.figure(figsize=(11, 8))

    # 1) Mevcut tüm yolları gri çizgi ile çiz
    for idx, (a, b, km) in enumerate(kenarlar):
        lat1, lon1 = noktalar[a]
        lat2, lon2 = noktalar[b]
        plt.plot(
            [lon1, lon2],
            [lat1, lat2],
            color="#B0B0B0",
            linewidth=1.5,
            zorder=1,
            label="Mevcut Yollar" if idx == 0 else None,
        )

    # 2) En iyi teslimat turunun duraklar arası gerçek A* yollarını kırmızı çizgi ile çiz
    tam_tur = [depo] + list(en_iyi_sira) + [depo]
    ilk_rota_cizimi = True
    for i in range(len(tam_tur) - 1):
        u = tam_tur[i]
        v = tam_tur[i + 1]
        yol, _, _ = a_yildiz(graf, u, v, h_fonk=h_fonk)
        for j in range(len(yol) - 1):
            p1 = yol[j]
            p2 = yol[j + 1]
            lat1, lon1 = noktalar[p1]
            lat2, lon2 = noktalar[p2]
            plt.plot(
                [lon1, lon2],
                [lat1, lat2],
                color="#D62728",
                linewidth=2.8,
                alpha=0.85,
                zorder=3,
                label="GA En İyi Teslimat Turu (A* Yolları)" if ilk_rota_cizimi else None,
            )
            ilk_rota_cizimi = False

    # Ziyaret sırasını haritada göstermek için sözlük: {adres: sira_no}
    ziyaret_sirasi = {adres: idx + 1 for idx, adres in enumerate(en_iyi_sira)}

    # 3) Noktaları türlerine göre çiz (Depo, Teslimat Adresleri, Kavşaklar)
    depo_cizildi = False
    adres_cizildi = False
    kavsak_cizildi = False

    for ad, (enlem, boylam) in noktalar.items():
        if ad == depo:
            plt.scatter(
                boylam,
                enlem,
                s=190,
                color="#2CA02C",
                marker="s",
                edgecolors="black",
                linewidths=1.2,
                zorder=5,
                label="Depo (D)" if not depo_cizildi else None,
            )
            depo_cizildi = True
            etiket = f"{ad} (Depo)"
            plt.annotate(
                etiket,
                (boylam, enlem),
                textcoords="offset points",
                xytext=(7, -14),
                fontsize=9.5,
                fontweight="bold",
                color="#145A32",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#2CA02C", alpha=0.85),
                zorder=6,
            )
        elif ad.startswith("A"):
            plt.scatter(
                boylam,
                enlem,
                s=130,
                color="#1F77B4",
                marker="o",
                edgecolors="black",
                linewidths=1.0,
                zorder=5,
                label="Teslimat Adresleri (A1-A8)" if not adres_cizildi else None,
            )
            adres_cizildi = True
            sira_no = ziyaret_sirasi.get(ad, "")
            etiket = f"{ad} (#{sira_no})"
            # Etiket çakışmasını azaltmak için küçük konum ayarları
            ofsetler = {
                "A1": (6, -14),
                "A2": (-46, -14),
                "A3": (6, 6),
                "A4": (7, 5),
                "A5": (-48, 6),
                "A6": (-20, 9),
                "A7": (7, -12),
                "A8": (7, 6),
            }
            dx, dy = ofsetler.get(ad, (6, 6))
            plt.annotate(
                etiket,
                (boylam, enlem),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=9,
                fontweight="bold",
                color="#0B3C5D",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#1F77B4", alpha=0.85),
                zorder=6,
            )
        else:
            plt.scatter(
                boylam,
                enlem,
                s=95,
                color="#FF7F0E",
                marker="D",
                edgecolors="black",
                linewidths=0.9,
                zorder=4,
                label="Kavşak Noktaları (K1-K3)" if not kavsak_cizildi else None,
            )
            kavsak_cizildi = True
            ofsetler_k = {
                "K1": (-30, 8),
                "K2": (-28, -14),
                "K3": (-28, 7),
            }
            dx, dy = ofsetler_k.get(ad, (6, 6))
            plt.annotate(
                ad,
                (boylam, enlem),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=8.5,
                fontweight="bold",
                color="#9C4A00",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#FF7F0E", alpha=0.8),
                zorder=6,
            )

    rota_metni = " -> ".join(tam_tur)
    plt.title(
        f"İstanbul / Tuzla Marina Teslimat Haritası ve En İyi Rota\n"
        f"Tur: {rota_metni}  |  Toplam: {en_iyi_mesafe:.2f} km",
        fontsize=11,
        fontweight="bold",
    )
    plt.xlabel("Boylam (Longitude)", fontsize=10.5)
    plt.ylabel("Enlem (Latitude)", fontsize=10.5)
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend(loc="upper left", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(dosya_adi, dpi=150)
    plt.close()


# =============================================================================
# 8. ANA PROGRAM AKIŞI
# =============================================================================
def ana_program():
    print("=" * 85)
    print("KENDİ HARİTANDA TESLİMAT AJANI - İSTANBUL / TUZLA MARİNA VE ÇEVRESİ")
    print("Öğrenci: Emir Şefik Temel | Öğrenci No: 2322120103")
    print(
        f"Parametreler: POP={POPULASYON}, NESİL={NESIL}, "
        f"PC={PC}, PM={PM}, SEED_BASLANGIC={SEED_BASLANGIC}"
    )
    print("=" * 85)

    # Verileri oku
    noktalar = noktalari_oku("noktalar.csv")
    graf, kenarlar = yollari_oku("yollar.csv")
    h_fonk = haversine_sezgisel_olustur(noktalar)

    depo = "D"
    adresler = ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]
    dokuz_nokta = [depo] + adresler

    # -------------------------------------------------------------------------
    # A) A* KARŞILAŞTIRMALI TABLO: D -> A1..A8 (Gerçek h vs h = 0)
    # -------------------------------------------------------------------------
    print("\n[1] A* KARŞILAŞTIRMA TABLOSU: D -> A1..A8 (Gerçek h vs h = 0)")
    print("-" * 105)
    print(
        f"{'Hedef':<6} | {'A* (Gerçek h) Yol':<24} | {'km':>6} | {'Açılan':>6} | "
        f"{'A* (h = 0) Yol':<24} | {'km':>6} | {'Açılan':>6}"
    )
    print("-" * 105)

    toplam_acilan_h = 0
    toplam_acilan_h0 = 0
    for hedef in adresler:
        yol_h, km_h, acilan_h = a_yildiz(graf, depo, hedef, h_fonk=h_fonk)
        yol_h0, km_h0, acilan_h0 = a_yildiz(graf, depo, hedef, h_fonk=None)
        toplam_acilan_h += len(acilan_h)
        toplam_acilan_h0 += len(acilan_h0)
        print(
            f"{hedef:<6} | {'-'.join(yol_h):<24} | {km_h:>6.2f} | {len(acilan_h):>6} | "
            f"{'-'.join(yol_h0):<24} | {km_h0:>6.2f} | {len(acilan_h0):>6}"
        )

    print("-" * 105)
    print(
        f"Toplam Açılan Düğüm -> Gerçek h: {toplam_acilan_h}  |  "
        f"h = 0 (Bilgisiz): {toplam_acilan_h0}  "
        f"(Tasarruf: {toplam_acilan_h0 - toplam_acilan_h} düğüm)"
    )

    # -------------------------------------------------------------------------
    # B) 9 NOKTA (D, A1..A8) ARASI 36 ÇİFT İÇİN SİMETRİK MESAFE MATRİSİ
    # -------------------------------------------------------------------------
    print("\n[2] SİMETRİK MESAFE MATRİSİ (D ve A1..A8 - 36 Çift, A* ile Hesaplandı)")
    matris = mesafe_matrisi_olustur(graf, dokuz_nokta, h_fonk=h_fonk)

    baslik = f"{'Nokta':<6}" + "".join(f"{n:>7}" for n in dokuz_nokta)
    print("-" * len(baslik))
    print(baslik)
    print("-" * len(baslik))
    for u in dokuz_nokta:
        satir = f"{u:<6}" + "".join(f"{matris[u][v]:>7.2f}" for v in dokuz_nokta)
        print(satir)
    print("-" * len(baslik))

    # -------------------------------------------------------------------------
    # C) EK PUAN: KABA KUVVET İLE GERÇEK GLOBAL OPTİMUM (8! = 40.320)
    # -------------------------------------------------------------------------
    print("\n[3] KABA KUVVET (EXHAUSTIVE SEARCH) - GERÇEK GLOBAL OPTİMUM")
    opt_sira, opt_mesafe, taranan = kaba_kuvvet_optimum_bul(depo, adresler, matris)
    opt_tam_tur = [depo] + opt_sira + [depo]
    print(f"Taranan permütasyon sayısı : {taranan:,}")
    print(f"Gerçek global optimum tur  : {' -> '.join(opt_tam_tur)}")
    print(f"Gerçek global optimum km   : {opt_mesafe:.2f} km")

    # -------------------------------------------------------------------------
    # D) GENETİK ALGORİTMA DENEYLERİ (10 SEED: pm = 0.1 ve pm = 0.0)
    # -------------------------------------------------------------------------
    print("\n[4] GENETİK ALGORİTMA DENEYLERİ (10 ÇALIŞTIRMA: seed = 2322120103 + i, i = 0..9)")

    ilk_en_iyi_gecmisi = None
    ilk_ortalama_gecmisi = None
    ga_en_iyi_genel_sira = None
    ga_en_iyi_genel_mesafe = float("inf")

    for pm_degeri in [PM, 0.0]:
        print(f"\n--- Deney: pm = {pm_degeri} ---")
        sonuclar = []
        optimuma_ulasan = 0

        for i in range(10):
            seed = SEED_BASLANGIC + i
            en_iyi_birey, en_iyi_km, en_iyi_gec, ort_gec = genetik_algoritma(
                depo=depo,
                adresler=adresler,
                matris=matris,
                populasyon_boyutu=POPULASYON,
                nesil_sayisi=NESIL,
                pc=PC,
                pm=pm_degeri,
                seed=seed,
            )

            # İlk çalıştırma (i = 0, pm = 0.1) verilerini grafik için sakla
            if pm_degeri == PM and i == 0:
                ilk_en_iyi_gecmisi = en_iyi_gec
                ilk_ortalama_gecmisi = ort_gec

            if pm_degeri == PM and en_iyi_km < ga_en_iyi_genel_mesafe:
                ga_en_iyi_genel_mesafe = en_iyi_km
                ga_en_iyi_genel_sira = en_iyi_birey[:]

            opt_mu = abs(en_iyi_km - opt_mesafe) < 1e-6
            if opt_mu:
                optimuma_ulasan += 1

            sonuclar.append((seed, en_iyi_km, en_iyi_birey))
            durum = "OPTİMUM" if opt_mu else f"+{en_iyi_km - opt_mesafe:.2f} km"
            tur_str = "-".join([depo] + en_iyi_birey + [depo])
            print(f"  i={i} | seed={seed} | {en_iyi_km:6.2f} km | {durum:<10} | {tur_str}")

        mesafeler_list = [s[1] for s in sonuclar]
        en_iyi_run = min(sonuclar, key=lambda x: x[1])
        en_kotu_run = max(sonuclar, key=lambda x: x[1])
        ortalama_km = sum(mesafeler_list) / len(mesafeler_list)
        oran = (optimuma_ulasan / 10.0) * 100.0

        print(f"  >> ÖZET (pm = {pm_degeri}):")
        print(
            f"     En İyi Tur        : {en_iyi_run[1]:.2f} km "
            f"({' -> '.join([depo] + en_iyi_run[2] + [depo])})"
        )
        print(f"     Ortalama Tur      : {ortalama_km:.2f} km")
        print(f"     En Kötü Tur       : {en_kotu_run[1]:.2f} km")
        print(f"     Optimuma Ulaşma   : {optimuma_ulasan}/10 (%{oran:.1f})")
        print(
            f"     Global Optimuma Göre Sapma (Ort): "
            f"+{ortalama_km - opt_mesafe:.2f} km"
        )

    # -------------------------------------------------------------------------
    # E) GRAFİKLERİN KAYDEDİLMESİ
    # -------------------------------------------------------------------------
    nesil_grafigi_ciz(
        ilk_en_iyi_gecmisi,
        ilk_ortalama_gecmisi,
        opt_mesafe,
        SEED_BASLANGIC,
        "nesil_grafigi.png",
    )
    harita_rota_ciz(
        noktalar,
        kenarlar,
        graf,
        depo,
        ga_en_iyi_genel_sira,
        ga_en_iyi_genel_mesafe,
        h_fonk,
        "harita_rota.png",
    )

    print("\n[5] GRAFİK ÇIKTILARI")
    print("  - nesil_grafigi.png kaydedildi.")
    print("  - harita_rota.png kaydedildi.")
    print("=" * 85)


if __name__ == "__main__":
    ana_program()
