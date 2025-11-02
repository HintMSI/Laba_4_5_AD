import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


plt.rcParams['figure.figsize'] = (10, 6)
columns_to_load = [
    "Местное время в Перми", "T", "Po", "U", "Ff", "N", "H", "VV"
]

new_column_names = {
    "Местное время в Перми": "time",
    "T": "temperature",
    "Po": "pressure",
    "U": "humidity",
    "Ff": "wind_speed",
    "N": "cloudiness",
    "H": "cloud_height",
    "VV": "visibility"
}

try:

    df_weather = pd.read_csv('weather1.csv', sep=';', usecols=columns_to_load)
    df_weather.rename(columns=new_column_names, inplace=True)
    print("Данные успешно загружены.")

    df_weather['time'] = pd.to_datetime(df_weather['time'], format='%d.%m.%Y %H:%M')

    df_weather['cloudiness'] = df_weather['cloudiness'].str.replace('%.', '', regex=False)
    df_weather['cloudiness'] = pd.to_numeric(df_weather['cloudiness'], errors='coerce')

    for col in ['temperature', 'pressure', 'humidity', 'wind_speed', 'visibility']:
        df_weather[col] = pd.to_numeric(df_weather[col], errors='coerce')

    print("\nТипы данных после обработки:")
    df_weather.info()

    print("\nПервые 5 строк датафрейма:")
    print(df_weather.head())

except FileNotFoundError:
    print("Ошибка: файл 'weather1.csv' не найден.")
    df_weather = pd.DataFrame()

# 2. Точечная диаграмма температуры и влажности
print("\n2. Точечная диаграмма температуры и влажности")
plt.figure(figsize=(10, 6))
plt.scatter(df_weather['temperature'], df_weather['humidity'], alpha=0.6, s=20)
plt.xlabel('Температура (°C)')
plt.ylabel('Относительная влажность (%)')
plt.title('Точечная диаграмма: Температура vs Влажность')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 3. Точечная диаграмма с цветами по облачности
print("\n3. Точечная диаграмма с выделением по облачности")
plt.figure(figsize=(10, 6))

# Разделяем данные на две группы
cloud_100 = df_weather[df_weather['cloudiness'] == 100]
cloud_other = df_weather[df_weather['cloudiness'] != 100]

plt.scatter(cloud_other['temperature'], cloud_other['humidity'],
           color='red', alpha=0.6, s=20, label='Облачность < 100%')
plt.scatter(cloud_100['temperature'], cloud_100['humidity'],
           color='blue', alpha=0.6, s=20, label='Облачность = 100%')

plt.xlabel('Температура (°C)')
plt.ylabel('Относительная влажность (%)')
plt.title('Температура vs Влажность (цветом показана облачность)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 4. Линейная диаграмма изменения температуры
print("\n4. Линейная диаграмма изменения температуры")
df_sorted = df_weather.sort_values('time')

plt.figure(figsize=(12, 6))
plt.plot(df_sorted['time'], df_sorted['temperature'], linewidth=1, alpha=0.7)
plt.xlabel('Местное время')
plt.ylabel('Температура (°C)')
plt.title('Изменение температуры в Перми')
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 5. Столбчатая диаграмма средней температуры по месяцам
print("\n5. Столбчатая диаграмма средней температуры по месяцам")

# Создаем столбец с номером месяца и извлекаем из столба time номера месяцев
df_weather['month'] = df_weather['time'].dt.month

# Группируем по месяцам и считаем среднюю температуру
monthly_temp = df_weather.groupby('month')['temperature'].mean()

# Названия месяцев для подписей
month_names = ['Янв', 'Фев', 'Мар', 'Апр', 'Май', 'Июн',
               'Июл', 'Авг', 'Сен', 'Окт', 'Ноя', 'Дек']

plt.figure(figsize=(10, 6))
plt.bar(monthly_temp.index, monthly_temp.values, color='skyblue', edgecolor='black')
plt.xlabel('Месяц')
plt.ylabel('Средняя температура (°C)')
plt.title('Среднемесячная температура в Перми')
plt.xticks(monthly_temp.index, [month_names[i-1] for i in monthly_temp.index])
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

print("Средняя температура по месяцам:")
for month, temp in monthly_temp.items():
    print(f"{month_names[month-1]}: {temp:.1f}°C")

# 6. Ленточная диаграмма по облачности
print("\n6. Ленточная диаграмма по облачности")

cloud_count = df_weather['cloudiness'].value_counts().sort_index()

plt.figure(figsize=(10, 6))
cloud_count.plot(kind='barh', color='lightgreen', edgecolor='black')
plt.xlabel('Количество наблюдений')
plt.ylabel('Облачность (%)')
plt.title('Количество наблюдений для каждого варианта облачности')
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.show()

# 7. Гистограмма частот для температуры (0.5 балла)
print("\n7. Гистограмма частот для температуры")

plt.figure(figsize=(10, 6))
plt.hist(df_weather['temperature'].dropna(), bins=10, color='orange',
         edgecolor='black', alpha=0.7)
plt.xlabel('Температура (°C)')
plt.ylabel('Частота')
plt.title('Гистограмма распределения температуры (10 диапазонов)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 8. Boxplot давления по группам видимости (1 балл)
print("\n8. Boxplot атмосферного давления по группам видимости")

# Создаем группы по дальности видимости
def categorize_visibility(w):
    if pd.isna(w):
        return 'Нет данных'
    elif w < 5:
        return 'Менее 5 км'
    elif w <= 15:
        return '5-15 км'
    else:
        return 'Более 15 км'

df_weather['visibility_group'] = df_weather['visibility'].apply(categorize_visibility)

# Убираем группу с отсутствующими данными для чистоты графика
df_clean = df_weather[df_weather['visibility_group'] != 'Нет данных']

plt.figure(figsize=(10, 6))
sns.boxplot(data=df_clean, x='visibility_group', y='pressure')
plt.xlabel('Группа горизонтальной дальности видимости')
plt.ylabel('Атмосферное давление (мм.рт.ст.)')
plt.title('Распределение атмосферного давления по группам видимости')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 9. Круговая диаграмма для высоты основания облаков
print("\n9. Круговая диаграмма для высоты основания облаков")

height_counts = df_weather['cloud_height'].value_counts()
#Считаем кол-во каждого уникального значения высоты облаков
if len(height_counts) > 5:
    top_5 = height_counts.nlargest(5)
    others = pd.Series({'Другое': height_counts.iloc[5:].sum()})
    plot_data = pd.concat([top_5, others])
else:
    plot_data = height_counts
#Если таких значений больше 5,то в top_5 заносит 5 самых частых значений,
#в others суммирает все остальное,а в plot_data объединяет все это в одну серию
#Иначе - использует все как есть

plt.pie(plot_data, labels=plot_data.index, autopct='%1.1f%%', startangle=140, pctdistance=0.85)

centre_circle = plt.Circle((0,0),0.70,fc='white')
fig = plt.gcf()
fig.gca().add_artist(centre_circle)

plt.title('Распределение высоты основания облаков', fontsize=16)
plt.axis('equal')
plt.show()