# -*- coding: utf-8 -*-
"""
Örnekşehir Doğrulama Testleri
Öğrenci Ad Soyad : Emir Şefik Temel
Öğrenci No       : 2322120103

Not: Bu dosya, proje.py içindeki a_yildiz, mesafe_matrisi_olustur ve
genetik_algoritma fonksiyonlarını doğrudan import ederek test eder.
Sınıf (class) yapısı kullanılmamıştır.
"""

from proje import (
    NESIL,
    PC,
    PM,
    POPULASYON,
    SEED_BASLANGIC,
    a_yildiz,
    genetik_algoritma,
    mesafe_matrisi_olustur,
)


def orneksehir_grafi_olustur():
    """
    Örnekşehir'in 11 çift yönlü yolunu komşuluk listesi olarak oluşturur.
    """
    yollar = [
        ("S", "A", 3),
        ("S", "B", 4),
        ("A", "C", 3),
        ("B", "D", 4),
        ("C", "E", 5),
        ("D", "F", 5),
        ("F", "G", 4),
        ("E", "G", 7),
        ("A", "B", 6),
        ("C", "D", 5),
        ("D", "E", 6),
    ]

    graf = {}
    for a, b, km in yollar:
        graf.setdefault(a, []).append((b, km))
        graf.setdefault(b, []).append((a, km))

    for dugum in graf:
        graf[dugum].sort(key=lambda x: x[0])

    return graf


def testleri_calistir():
    """
    Örnekşehir üzerinde 3 doğrulama testini çalıştırır ve GEÇTİ/KALDI olarak raporlar.
    """
    graf = orneksehir_grafi_olustur()

    # Hedef G için verilen sezgisel (h) değerleri
    h_degerleri_g = {
        "S": 16,
        "A": 15,
        "B": 12,
        "C": 12,
        "D": 8,
        "E": 7,
        "F": 4,
        "G": 0,
    }

    def h_orneksehir(dugum, hedef):
        return h_degerleri_g[dugum]

    print("=" * 78)
    print("ÖRNEKŞEHİR DOĞRULAMA TESTLERİ (proje.py fonksiyonları ile)")
    print("=" * 78)

    tum_testler_gecti = True

    # -------------------------------------------------------------------------
    # TEST 1: A* (gerçek h) -> S-B-D-F-G, 17 km, açılan düğümler S B D F G (5)
    # -------------------------------------------------------------------------
    yol_1, km_1, acilan_1 = a_yildiz(graf, "S", "G", h_fonk=h_orneksehir)
    beklenen_yol_1 = ["S", "B", "D", "F", "G"]
    beklenen_km_1 = 17.0
    beklenen_acilan_1 = ["S", "B", "D", "F", "G"]

    test1_gecti = (
        yol_1 == beklenen_yol_1
        and abs(km_1 - beklenen_km_1) < 1e-6
        and acilan_1 == beklenen_acilan_1
    )
    tum_testler_gecti = tum_testler_gecti and test1_gecti

    print("\n[Test 1] A* (gerçek h): S -> G")
    print(f"  Bulunan yol    : {'-'.join(yol_1)} (Beklenen: S-B-D-F-G)")
    print(f"  Toplam mesafe  : {km_1:.0f} km (Beklenen: 17 km)")
    print(
        f"  Açılan düğümler: {' '.join(acilan_1)} ({len(acilan_1)} düğüm) "
        f"(Beklenen: S B D F G, 5 düğüm)"
    )
    print(f"  Sonuç          : {'GEÇTİ' if test1_gecti else 'KALDI'}")

    # -------------------------------------------------------------------------
    # TEST 2: A* (h = 0) -> S-B-D-F-G, 17 km, açılan düğümler S A B C D E F G (8)
    # -------------------------------------------------------------------------
    yol_2, km_2, acilan_2 = a_yildiz(graf, "S", "G", h_fonk=None)
    beklenen_yol_2 = ["S", "B", "D", "F", "G"]
    beklenen_km_2 = 17.0
    beklenen_acilan_2 = ["S", "A", "B", "C", "D", "E", "F", "G"]

    test2_gecti = (
        yol_2 == beklenen_yol_2
        and abs(km_2 - beklenen_km_2) < 1e-6
        and acilan_2 == beklenen_acilan_2
    )
    tum_testler_gecti = tum_testler_gecti and test2_gecti

    print("\n[Test 2] A* (h = 0): S -> G")
    print(f"  Bulunan yol    : {'-'.join(yol_2)} (Beklenen: S-B-D-F-G)")
    print(f"  Toplam mesafe  : {km_2:.0f} km (Beklenen: 17 km)")
    print(
        f"  Açılan düğümler: {' '.join(acilan_2)} ({len(acilan_2)} düğüm) "
        f"(Beklenen: S A B C D E F G, 8 düğüm)"
    )
    print(f"  Sonuç          : {'GEÇTİ' if test2_gecti else 'KALDI'}")

    # -------------------------------------------------------------------------
    # TEST 3: GA (depo S; adresler A, B, F, G; h = 0) -> 35 km
    #         (S-A-G-F-B-S veya S-B-F-G-A-S)
    # -------------------------------------------------------------------------
    depo = "S"
    adresler = ["A", "B", "F", "G"]
    dugumler = [depo] + adresler

    matris = mesafe_matrisi_olustur(graf, dugumler, h_fonk=None)
    en_iyi_birey, en_iyi_km, _, _ = genetik_algoritma(
        depo=depo,
        adresler=adresler,
        matris=matris,
        populasyon_boyutu=POPULASYON,
        nesil_sayisi=NESIL,
        pc=PC,
        pm=PM,
        seed=SEED_BASLANGIC,
    )

    bulunan_tur = [depo] + en_iyi_birey + [depo]
    gecerli_turlar = [
        ["S", "A", "G", "F", "B", "S"],
        ["S", "B", "F", "G", "A", "S"],
    ]

    test3_gecti = abs(en_iyi_km - 35.0) < 1e-6 and bulunan_tur in gecerli_turlar
    tum_testler_gecti = tum_testler_gecti and test3_gecti

    print("\n[Test 3] GA (depo S; adresler A, B, F, G; h = 0)")
    print(
        f"  Bulunan tur    : {'-'.join(bulunan_tur)} "
        f"(Beklenen: S-A-G-F-B-S veya S-B-F-G-A-S)"
    )
    print(f"  Toplam mesafe  : {en_iyi_km:.0f} km (Beklenen: 35 km)")
    print(f"  Sonuç          : {'GEÇTİ' if test3_gecti else 'KALDI'}")

    print("\n" + "=" * 78)
    print(
        f"GENEL TEST SONUCU: {'TÜM TESTLER GEÇTİ (3/3)' if tum_testler_gecti else 'BAZI TESTLER KALDI'}"
    )
    print("=" * 78)

    if not tum_testler_gecti:
        raise SystemExit(1)


if __name__ == "__main__":
    testleri_calistir()
