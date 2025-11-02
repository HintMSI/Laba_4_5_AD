import numpy as np
import pandas as pd
import warnings

# 1. Сгенерировать случайным образом массив numpy из 1000 значений
np.random.seed(42)  # для воспроизводимости результатов
M = 1
s = 1

data = np.random.normal(loc=M, scale=s, size=1000)
series_original = pd.Series(data)

print("1. Сгенерирован Series из 1000 значений:")
print(f"   Первые 10 значений для проверки: {series_original.head(10).values}")
print()

# 2. Доля значений в диапазоне (M-s; M+s)
lower_bound_1 = M - s  # 0
upper_bound_1 = M + s  # 2

values_in_range_1 = series_original[(series_original > lower_bound_1) & (series_original < upper_bound_1)] # Накладывается маска и выводит значения ток в этом диапазоне
proportion_1 = len(values_in_range_1) / len(series_original)

print("2. Доля значений в диапазоне (M-s; M+s):")
print(f"   Диапазон: ({lower_bound_1}; {upper_bound_1})")
print(f"   Количество значений в диапазоне: {len(values_in_range_1)}")
print(f"   Доля: {proportion_1:.4f} ({proportion_1 * 100:.2f}%)")
print()

# 3. Доля значений в диапазоне (M-3s; M+3s)
lower_bound_2 = M - 3 * s  # -2
upper_bound_2 = M + 3 * s  # 4

values_in_range_2 = series_original[(series_original > lower_bound_2) & (series_original < upper_bound_2)]
proportion_2 = len(values_in_range_2) / len(series_original)

print("3. Доля значений в диапазоне (M-3s; M+3s):")
print(f"   Диапазон: ({lower_bound_2}; {upper_bound_2})")
print(f"   Количество значений в диапазоне: {len(values_in_range_2)}")
print(f"   Доля: {proportion_2:.4f} ({proportion_2 * 100:.2f}%)")

#Теоретически для нормального распределения по правилу трёх сигм доля значений в диапазоне (M-3s; M+3s) должна составлять 99.73%
#Реальный результат хорошо соответствует теории,тк различие лишь в 0.0003,что является очень малым.

# Теоретическая доля для нормального распределения
theoretical_proportion = 0.9973  # Правило трех сигм: 99.73%
difference = abs(proportion_2 - theoretical_proportion)

print(f"   Теоретическая доля (правило 3-х сигм): {theoretical_proportion:.4f} ({theoretical_proportion * 100:.2f}%)")
print(f"   Разница между реальным и теоретическим результатом: {difference:.4f}")
print()

# 4. Замена на квадратный корень (с обработкой предупреждения)
print("4. Замена значений на квадратный корень:")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    series_root = pd.Series(np.sqrt(series_original))

    if w:
        print(f"   Возникло предупреждение: {w[0].message}")

print(f"   Количество отрицательных значений: {(series_original < 0).sum()}")
print(f"   Количество NaN в результате: {series_root.isna().sum()}") #isnull для обнаружения пропущенных значений
print("   Для отрицательных значений извлекается комплексный корень, но в pandas они заменяются на NaN")
print(f"   Пример: sqrt({series_original[series_original < 0].iloc[0]:.4f}) = NaN")
print()

#Предупреждение возникает потому, что в исходных данных присутствуют отрицательные числа,
#а квадратный корень из отрицательного числа в действительных числах не определен.
#Для отрицательных значений результат вычисления квадратного корня заменяется на NaN

# 5. Среднее арифметическое (без NaN)
valid_values = series_root.dropna() #dropna удаляет строки или столбцы с пропущенными значениями из series
mean_manual2 = valid_values.sum() / len(valid_values)

print("5. Среднее арифметическое значений квадратного корня:")
print(f"   Среднее: {mean_manual2:.4f}")
print()


# 6. Создание DataFrame
df = pd.DataFrame({'number': series_original,'root': series_root})

print("6. DataFrame с двумя столбцами (первые 6 строк):")
print(df.head(6))
print()

# 7. Поиск записей с помощью query
result_query = df.query('root >= 1.8 and root <= 1.9')

print("7. Записи, где квадратный корень в диапазоне от 1.8 до 1.9:")
print(f"   Найдено записей: {len(result_query)}")
if len(result_query) > 0:
    print(result_query.head(100500))
else:
    print(" Записей не найдено")