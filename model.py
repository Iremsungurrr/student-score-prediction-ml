import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Çalışma süresi ile sınav notu arasında ilişki var mı diye test etmek istedim

veri = {
    "calisma_saati": [1,2,3,4,5,6,7,8,2,3,5,6,7,9,10],
    "sinav_notu": [30,35,50,55,65,70,80,90,40,48,68,72,85,95,100]
}

df = pd.DataFrame(veri)

# Bağımsız ve bağımlı değişkenleri ayırıyorum
X = df[["calisma_saati"]]
y = df["sinav_notu"]

# Veriyi eğitim ve test olarak bölüyorum
X_egitim, X_test, y_egitim, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Linear regression modeli oluşturuyorum
model = LinearRegression()
model.fit(X_egitim, y_egitim)

# Test verisi ile tahmin yapıyorum
tahminler = model.predict(X_test)

print("Gerçek Notlar:", y_test.values)
print("Model Tahminleri:", tahminler)

# Model performansını ölçüyorum
mse = mean_squared_error(y_test, tahminler)
r2 = r2_score(y_test, tahminler)

print("Hata (MSE):", mse)
print("Başarı Oranı (R2):", r2)

# Grafik çizdiriyorum
plt.scatter(X, y)
plt.plot(X, model.predict(X), color="red")
plt.xlabel("Çalışma Saati")
plt.ylabel("Sınav Notu")
plt.title("Çalışma Süresi ve Not İlişkisi")
plt.show()

# Kullanıcıdan veri alıp tahmin yaptırıyorum
kullanici_saat = float(input("Kaç saat çalıştın? "))
tahmini_not = model.predict([[kullanici_saat]])

print("Tahmini Not:", tahmini_not[0])

