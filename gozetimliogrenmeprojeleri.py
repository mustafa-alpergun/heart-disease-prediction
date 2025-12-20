import pandas as pd #veri işleme için kütüphane
import numpy as np # sayısal işlemler için 

#veri setinin bulunduğu site
url = "https://raw.githubusercontent.com/kb22/Heart-Disease-Prediction/master/dataset.csv"

df =pd.read_csv(url)
print("veri setinin ilk 5 satırı: ")

display = (df.head())

print(display)
print(f"\nveri seti boyutu: {df.shape}")

import seaborn as sns
import matplotlib.pyplot as plt

print("--------boş veri kontrolü---------")
print(df.isnull().sum())
print("-" * 30)

plt.figure(figsize=(6,4))
sns.countplot(x = "target",data=df,palette="coolwarm")
plt.title("hasta(1) ve sağlıklı (0) dağılımı")
plt.xlabel("durum(0: sağlıklı,1:hasta)")
plt.ylabel("kişi sayısı")
plt.show()

plt.figure(figsize=(10,8))

corr_matrix = df.corr()

sns.heatmap(corr_matrix, annot=True , cmap="blues",fmt=".1f")
plt.title("özellikler arası ilişki haritası")
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


X = df.drop(columns='target', axis=1)

y = df['target']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=2)

print(f"Toplam Veri Sayısı: {X.shape[0]}")
print(f"Eğitim İçin Ayrılan: {X_train.shape[0]}")
print(f"Test İçin Ayrılan: {X_test.shape[0]}")


model = LogisticRegression(max_iter=1000) 

model.fit(X_train, y_train)
print("\n--- Model Başarıyla Eğitildi! ---")


X_train_prediction = model.predict(X_train)
training_data_accuracy = accuracy_score(X_train_prediction, y_train)

X_test_prediction = model.predict(X_test)
test_data_accuracy = accuracy_score(X_test_prediction, y_test)

print(f"\nEğitim Verisi Doğruluğu: %{training_data_accuracy * 100:.2f}")
print(f"Test Verisi Doğruluğu (Gerçek Başarı): %{test_data_accuracy * 100:.2f}")


import numpy as np

# --- ÖRNEK HASTA VERİLERİ ---

input_data = (62, 0, 0, 140, 268, 0, 0, 160, 0, 3.6, 0, 2, 2)

input_data_as_numpy_array = np.asarray(input_data)

input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)


prediction = model.predict(input_data_reshaped)

print("--- TAHMİN SONUCU ---")
print(f"Tahmin Değeri: {prediction[0]}")


if (prediction[0] == 0):
  print('Sonuç: Kişi SAĞLIKLI görünüyor.')
else:
  print('Sonuç: Kişide KALP HASTALIĞI riski var.')


















































































