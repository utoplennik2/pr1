# 1.1 Змінні різних типів
integer_var = 10               # ціле число
float_var = 3.14               # дробове число
string_var = "Hello, Python!"  # рядок
list_var = [1, 2, 3, 4, 5]     # список
dict_var = {"name": "Маша", "age": 19}  # словник


print("1.1 ціле число:", integer_var)
print("1.1 дробове число:", float_var)
print("1.1 рядок:", string_var)
print("1.1 список:", list_var)
print("1.1 словник:", dict_var)


# 1.2 Перевірка на парність
num = 7
if num % 2 == 0:
   print("1.2", num, "парне")
else:
   print("1.2", num, "непарне")

# 1.3 Цикли
for item in list_var:
   print("1.3 for: елемент списку =", item)
counter = 0
while counter < 5:
   print("1.3 while: лічильник =", counter)
   counter += 1

# 1.4 Функція
def process_number(x):
   print("1.4 вхідне число:", x)
   return x + 1

result = process_number(10)
print("1.4 результат:", result)




import numpy as np

# 2.1 створення масивів різних типів
array1d = np.array([1, 2, 3, 4, 5])            # одномірний масив
array2d = np.array([[1, 2, 3], [4, 5, 6]])     # двомірний масив

print("2.1 одномірний масив:", array1d)
print("2.1 розмірність одномірного масиву:", array1d.ndim)
print("2.1 двомірний масив:\n", array2d)
print("2.1 розмірність двомірного масиву:", array2d.ndim)

# 2.2 базові арифметичні операції
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

print("2.2 додавання масивів:", a + b)
print("2.2 множення масивів:", a * b)

# 2.3 масив від 0 до 1 з кроком 0.1
array_range = np.arange(0, 1.1, 0.1)  # включає 1.0
print("2.3 масив від 0 до 1 з кроком 0.1:", array_range)

# 2.4 скалярний добуток двох одномірних масивів
x = np.array([1, 2, 3])
y = np.array([4, 5, 6])
scalar_product = np.dot(x, y)


print("2.4 скалярний добуток масивів:", scalar_product)



import numpy as np
import matplotlib.pyplot as plt


# 3.1 графік y = x^2
x = np.linspace(-10, 10, 200)  # 200 точок від -10 до 10
y = x ** 2
plt.figure()
plt.plot(x, y, label="y = x^2")
plt.title("3.1 графік y = x^2")
plt.show()

# 3.2 додавання заголовків
plt.figure()
plt.plot(x, y)
plt.xlabel("вісь x")
plt.ylabel("вісь y")
plt.title("3.2 графік функції y = x^2 з підписами")
plt.show()

# 3.3 кілька кривих на одному графіку
y2 = x ** 3
plt.figure()
plt.plot(x, y, label="y = x^2", color="blue")
plt.plot(x, y2, label="y = x^3", color="red")
plt.xlabel("вісь x")
plt.ylabel("вісь y")
plt.title("3.3 графіки y = x^2 та y = x^3")
plt.legend()
plt.show()


# 3.4 гістограма випадкових значень
random_data = np.random.randn(1000)  # 1000 випадкових чисел (нормальний розподіл)
plt.figure()
plt.hist(random_data, bins=30, color="green", edgecolor="black")
plt.title("3.4 гістограма випадкових значень")
plt.xlabel("значення")
plt.ylabel("частота")


import pandas as pd
from sklearn.datasets import load_breast_cancer


# 4.1 завантаження даних та створення DataFrame
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target  # додаємо стовпець з мітками (0 - злоякісна, 1 - доброякісна)


# 4.2 перші 5 записів
print("4.2 перші 5 записів:")
print(df.head())


# 4.3 статистична інформація
print("\n4.3 статистична інформація:")
print(df.describe())


# 4.4 кількість записів у кожному класі
print("\n4.4 кількість записів у кожному класі:")
print(df["target"].value_counts())


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer


# Завантаження даних
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target  # 0 - malignant, 1 - benign


# 5.1 Обчислення середніх значень для кожного атрибуту
mean_values = np.mean(df[data.feature_names], axis=0)
print("5.1 Середні значення атрибутів:")
for name, mean in zip(data.feature_names, mean_values):
   print(f"{name}: {mean:.3f}")


# 5.2 Гістограми для кожного атрибуту
plt.figure(figsize=(15, 10))
for i, col in enumerate(data.feature_names):
   plt.subplot(5, 6, i + 1)
   plt.hist(df[col], bins=20, color='skyblue', edgecolor='black')
   plt.title(col, fontsize=8)
   plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 5.3 Бокс-плоти для кожного атрибуту
plt.figure(figsize=(15, 8))
df[data.feature_names].boxplot(rot=90)
plt.title("5.3 Бокс-плоти атрибутів")
plt.show()


# 5.4 Порівняння розподілів між класами (наприклад, для перших 5 атрибутів)
for col in data.feature_names[:5]:
   plt.figure(figsize=(6, 4))
   df[df["target"] == 0][col].hist(alpha=0.5, label='malignant', color='red', bins=15)
   df[df["target"] == 1][col].hist(alpha=0.5, label='benign', color='green', bins=15)
   plt.title(f"5.4 Гістограма {col} за класами")
   plt.legend()
   plt.show()


# 5.5 Кореляційна матриця атрибутів
correlation_matrix = df[data.feature_names].corr()
print("5.5 Кореляційна матриця атрибутів:")
print(correlation_matrix)
