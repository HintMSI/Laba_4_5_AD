import pandas as pd

# 1. Загрузка данных
df = pd.read_csv('telecom_churn.csv')

print("1. Общая информация о данных:")
print("Размер данных:", df.shape)
print("\nИнформация о дата-фрейме:")
print(df.info())
print("\nПервые 5 строк для проверки:")
print(df.head())

missing_data = df.isnull().sum()
print("Пропущенные данные по столбцам:")
print(missing_data)
print(f"Всего пропущенных значений: {missing_data.sum()}")
print()

# 2. Анализ оттока клиентов
print("2. Распределение клиентов по статусу 'Churn':")
churn_counts = df['Churn'].value_counts() #подсчитывает уникальные значения в столбце Churn
churn_percent = df['Churn'].value_counts(normalize=True) * 100 #normalize=true возвращает доли

print(churn_counts)
print("\nПроцентное соотношение:")
print(churn_percent.round(2))
print()

# 3. Добавление столбца со средней продолжительностью звонка
print("3. Средняя продолжительность одного звонка:")

total_minutes = df['Total day minutes'] + df['Total eve minutes'] + df['Total night minutes']
total_calls = df['Total day calls'] + df['Total eve calls'] + df['Total night calls']

# Добавляем новый столбец
df['Average_call_duration'] = total_minutes / total_calls

top_10_duration = df.sort_values('Average_call_duration', ascending=False).head(10)
print("Топ-10 клиентов по средней продолжительности звонка:")
print(top_10_duration[['State', 'Average_call_duration', 'Total day calls', 'Total eve calls', 'Total night calls']])
print()

# 4. Сравнение средней продолжительности звонка между активными и ушедшими клиентами
print("4. Средняя продолжительность звонка для активных и ушедших клиентов:")
#здесь идет группировка по столбцу Churn и создается 2 группы F и T ,далее по каждой группе вычисляетс среднее значение столбца
duration_by_churn = df.groupby('Churn')['Average_call_duration'].mean()
print(duration_by_churn.round(2))


# 5. Сравнение количества звонков в службу поддержки
print("5. Среднее количество звонков в службу поддержки для активных и ушедших клиентов:")
service_calls_by_churn = df.groupby('Churn')['Customer service calls'].mean()
print(service_calls_by_churn.round(2))

# 6. Анализ связи между оттоком и звонками в службу поддержки
print("6. Связь между оттоком и звонками в службу поддержки:")

# Создаем таблицу сопряженности
contingency_table = pd.crosstab(df['Customer service calls'], df['Churn'], normalize='index') * 100
# Для каждого количества звонков (0,1,2,3...) показывает % клиентов с Churn=False и Churn=True
print(contingency_table.round(2))

# Находим, при каком количестве звонков отток > 40%
high_churn_calls = contingency_table[contingency_table[True] > 40] #здесь маска для фильтрации
if not high_churn_calls.empty:
    print(f"\nОтток существенно выше 40% при количестве звонков: {list(high_churn_calls.index)}")
else:
    print("\nНет случаев с оттоком выше 40%")
print()

# 7. Анализ связи между оттоком и международным роумингом
print("7. Связь между оттоком и международным роумингом:")

# Задание 7
international_churn_table = pd.crosstab(df['International plan'], df['Churn'], normalize='index') * 100 # normalize нужен для показа % по столбцам
print("Таблица сопряженности (% оттока по международному роумингу):")
print(international_churn_table.round(2))

# Сравниваем проценты оттока
churn_with_plan = international_churn_table.loc['Yes', True] #Берем процент оттока для клиентов С международным роумингом
churn_without_plan = international_churn_table.loc['No', True] #Берем процент оттока для клиентов БЕЗ международного роуминга

print(f"\nОтток с международным роумингом: {churn_with_plan:.2f}%")
print(f"Отток без международного роуминга: {churn_without_plan:.2f}%")


# 8. Прогнозирование оттока и оценка ошибок
print("8. Прогнозирование оттока и оценка ошибок:")

# Создаем прогноз
def predict_churn(row):
    #Если клиент звонил больше 3 раз в поддержду или у него есть интернац. план,то T .иначе - F
    if row['Customer service calls'] >= 4 or row['International plan'] == 'Yes':
        return True
    else:
        return False

# Добавляем прогнозируемый отток и применяем данную функ-цию к строкам
df['Predicted_Churn'] = df.apply(predict_churn, axis=1)

# Считаем ошибки
true_positive = ((df['Churn'] == True) & (df['Predicted_Churn'] == True)).sum()
false_positive = ((df['Churn'] == False) & (df['Predicted_Churn'] == True)).sum()
#Если реальной отток = F и предсказуемый отток =T,то суммируем
false_negative = ((df['Churn'] == True) & (df['Predicted_Churn'] == False)).sum()
true_negative = ((df['Churn'] == False) & (df['Predicted_Churn'] == False)).sum()

total = len(df)

print(f"Ложно-положительные(ошибка 1 рода) (False Positive): {false_positive}")
print(f"Ложно-отрицательные(ошибка 2 рода) (False Negative): {false_negative}")


# Проценты ошибок
false_positive_rate = (false_positive / (false_positive + true_negative)) * 100
false_negative_rate = (false_negative / (false_negative + true_positive)) * 100

print(f"\nПроцент ложноположительных ошибок: {false_positive_rate:.2f}%")
print(f"Процент ложноотрицательных ошибок: {false_negative_rate:.2f}%")

