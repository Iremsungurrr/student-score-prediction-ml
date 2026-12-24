"""Öğrencilerin dönem sonu notunu (G3, 0-20) tahmin eden proje.

Adımlar: veriyi temizle -> yeni özellikler üret -> modelleri karşılaştır
-> notu en çok etkileyen faktörleri bul.
"""
import matplotlib
matplotlib.use("Agg")  # grafikleri ekrana değil dosyaya çiziyoruz
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

RENK = "#2a78d6"


def veriyi_temizle(yol):
    df = pd.read_csv(yol, sep=";")
    df = df.drop_duplicates().dropna()
    # Final notu 0 olanların hiçbirinde devamsızlık kaydı yok; büyük ihtimalle
    # sınava girmediler. Başarıyı ölçmediği için bu satırları çıkarıyoruz.
    df = df[df["G3"] > 0].copy()
    # yes/no sütunlarını 1/0 yapıyoruz
    for sutun in df.columns:
        if set(df[sutun].unique()) <= {"yes", "no"}:
            df[sutun] = (df[sutun] == "yes").astype(int)
    return df


def ozellik_uret(df):
    """Ham sütunlardan daha anlamlı özellikler üretir."""
    df = df.copy()
    df["previous_grade_avg"] = (df["G1"] + df["G2"]) / 2     # önceki notların ortalaması
    df["grade_trend"] = df["G2"] - df["G1"]                  # not yükseliyor mu?
    df["parent_education"] = (df["Medu"] + df["Fedu"]) / 2   # anne-baba eğitim ortalaması
    df["weekly_alcohol"] = (5 * df["Dalc"] + 2 * df["Walc"]) / 7
    return df


OZELLIKLER = [
    "previous_grade_avg", "grade_trend", "studytime", "failures", "absences",
    "parent_education", "weekly_alcohol", "goout", "schoolsup", "higher", "internet", "age",
]
# Önceki notlar olmadan: davranış ve aile etkisini görmek için
NOTSUZ = [o for o in OZELLIKLER if o not in ("previous_grade_avg", "grade_trend")]


def en_iyi_model(X_egitim, y_egitim):
    """Modelleri çapraz doğrulama ile karşılaştırır, hatası en düşük olanı döndürür."""
    modeller = {
        "Baseline (mean)": DummyRegressor(),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42),
    }
    hatalar = {}
    for ad, model in modeller.items():
        # 5 parçalı çapraz doğrulama: tek bir şanslı bölünmeye güvenmemek için
        hatalar[ad] = -cross_val_score(model, X_egitim, y_egitim, cv=5,
                                       scoring="neg_mean_absolute_error").mean()
        print(f"  {ad:<20} CV MAE = {hatalar[ad]:.2f}")
    secilen = min(hatalar, key=hatalar.get)
    return secilen, modeller[secilen]


def onem_grafigi(model, X_test, y_test, baslik, dosya):
    # Bir sütunu karıştırınca hata ne kadar artıyor? Çok artıyorsa o sütun önemlidir.
    sonuc = permutation_importance(model, X_test, y_test, n_repeats=30, random_state=42,
                                   scoring="neg_mean_absolute_error")
    onem = pd.Series(sonuc.importances_mean, index=X_test.columns).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    onem.plot.barh(ax=ax, color=RENK)
    ax.set_title(baslik, loc="left")
    ax.set_xlabel("Increase in error when the feature is shuffled (grade points)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(dosya, dpi=150)
    plt.close(fig)
    return onem.sort_values(ascending=False)


def main():
    df = ozellik_uret(veriyi_temizle("data/student-mat.csv"))
    print(f"Temizlik sonrası öğrenci sayısı: {len(df)}")

    for baslik, sutunlar, dosya in [
        ("With previous grades", OZELLIKLER, "charts/importance_with_grades.png"),
        ("Without previous grades", NOTSUZ, "charts/importance_without_grades.png"),
    ]:
        print(f"\n{baslik}")
        X_egitim, X_test, y_egitim, y_test = train_test_split(
            df[sutunlar], df["G3"], test_size=0.2, random_state=42)
        model_adi, model = en_iyi_model(X_egitim, y_egitim)
        model.fit(X_egitim, y_egitim)
        tahmin = model.predict(X_test)
        print(f"  Seçilen model: {model_adi}, test MAE = {mean_absolute_error(y_test, tahmin):.2f}, "
              f"R2 = {r2_score(y_test, tahmin):.2f}")
        print("  En etkili 3 faktör:",
              ", ".join(onem_grafigi(model, X_test, y_test, baslik, dosya).head(3).index))


if __name__ == "__main__":
    main()
