import pandas as pd
import matplotlib.pyplot as plt

# 1. Загрузка данных
df = pd.read_csv('athlete_events.csv')

print("1. Данные загружены")
print(f"Размер данных: {df.shape}")
print(f"Первые 5 строк:")
print(df.head())
print()

# 2. Количество значений каждого признака и пропущенные данные
print("2. Анализ пропущенных данных:")
print("Количество значений по каждому признаку:")
print(df.count())
print()

print("Количество пропущенных значений по каждому признаку:")
missing_data = df.isnull().sum()
print(missing_data)
print()

print("Признак с наибольшим количеством пропущенных значений:")
max_missing_feature = missing_data.idxmax()
max_missing_count = missing_data.max()
print(f"{max_missing_feature}: {max_missing_count} пропущенных значений")
print()

# 3. Статистическая информация по  возрасту, росту, весу
print("3. Статистическая информация:")
numeric_stats = df[['Age', 'Height', 'Weight']].describe()
print(numeric_stats)
print()

# 4. Ответы на вопросы
print("4. Ответы на вопросы:")

# 4.1 Самый молодой участник 1992 года
print("4.1 Самый молодой участник 1992 года:")
youngest_1992 = df[df['Year'] == 1992].nsmallest(1, 'Age') #nsmallest возвращает n наименьших значений из дата-фрейма
if not youngest_1992.empty:
    print(f"Возраст: {youngest_1992['Age'].iloc[0]} лет")
    print(f"Имя: {youngest_1992['Name'].iloc[0]}")
    print(f"Дисциплина: {youngest_1992['Event'].iloc[0]}")
    print(f"Вид спорта: {youngest_1992['Sport'].iloc[0]}")
print()

# 4.2 Список всех видов спорта
print("4.2 Все виды спорта в программе ОИ:")
sports_list = df['Sport'].unique()
print(f"Количество видов спорта: {len(sports_list)}")
print(sports_list[::])
print()

# 4.3 Средний рост теннисисток 2000 года
print("4.3 Средний рост теннисисток 2000 года:")
tennis_women_2000 = df[(df['Year'] == 2000) & (df['Sport'] == 'Tennis') & (df['Sex'] == 'F')]
if not tennis_women_2000.empty:
    avg_height = tennis_women_2000['Height'].mean()
    print(f"Средний рост: {avg_height:.2f} см")
else:
    print("Данные не найдены")
print()

# 4.4 Золотые медали Китая в настольном теннисе 2008 года
print("4.4 Золотые медали Китая в настольном теннисе 2008 года:")
china_gold_tt_2008 = df[(df['Year'] == 2008) & (df['NOC'] == 'CHN') & (df['Sport'] == 'Table Tennis') & (df['Medal'] == 'Gold')]
print(f"Количество золотых медалей: {len(china_gold_tt_2008)}")
print()

# 4.5 Изменение количества видов спорта между 1988 и 2004 годами
print("4.5 Изменение количества видов спорта:")
sports_1988 = df[(df['Year'] == 1988) & (df['Season'] == 'Summer')]['Sport'].nunique() #возвращает кол-во уникальных знач в дата-фрейме
sports_2004 = df[(df['Year'] == 2004) & (df['Season'] == 'Summer')]['Sport'].nunique()

print(f"Количество видов спорта в 1988: {sports_1988}")
print(f"Количество видов спорта в 2004: {sports_2004}")
print(f"Изменение: {sports_2004 - sports_1988}")
print()

# 4.6 Гистограмма распределения возраста керлингистов 2014 года
print("4.6 Гистограмма возраста мужчин-керлингистов 2014 года:")
curling_men_2014 = df[(df['Year'] == 2014) & (df['Sport'] == 'Curling') & (df['Sex'] == 'M')]

if not curling_men_2014.empty:
    # Извлекаем данные о возрасте и удаляем NaN
    ages = curling_men_2014['Age'].dropna()
    # Строим гистограмму через функцию hist()
    plt.figure(figsize=(10, 6))
    ages.hist(bins=15, edgecolor='black', alpha=0.7, grid=False)
    plt.title('Распределение возраста мужчин-керлингистов (ОИ 2014)', fontsize=14)
    plt.xlabel('Возраст', fontsize=12)
    plt.ylabel('Количество спортсменов', fontsize=12)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
print()

# 4.7 Группировка по странам для зимней олимпиады 2006 года
print("4.7 Страны с медалями на зимней олимпиаде 2006 года:")
winter_2006 = df[(df['Year'] == 2006) & (df['Season'] == 'Winter')]

# удаляем строки без медалей в столбце Medal
winter_2006_with_medals = winter_2006.dropna(subset=['Medal'])

medals_by_country = winter_2006_with_medals.groupby('NOC').agg({
    'Medal': 'count', #подсчитывает в агрегатной функции кол-во медалей для каждлой страны
    'Age': 'mean'     # вычисляет средний возраст спротсменов для каждой группы
}).round(2)

medals_by_country = medals_by_country.rename(columns={ #переименуем столбцы для понятности таблицыы
    'Medal': 'Total_Medals',
    'Age': 'Average_Age'
})

# Выводим только страны с хотя бы одной медалью
countries_with_medals = medals_by_country[medals_by_country['Total_Medals'] > 0]
print("Страны с медалями:")
print(countries_with_medals[::])
print()

# 8. Сводная таблица медалей по типам для зимней олимпиады 2006 года
print("8. Сводная таблица медалей по типам (зимняя олимпиада 2006):")

# Создаем сводную таблицу
pivot_medals = winter_2006_with_medals.pivot_table(
    index='NOC',
    columns='Medal',
    values='ID',
    aggfunc='count',
    fill_value=0
)

# Добавляем общее количество медалей
pivot_medals['Total_Medals'] = pivot_medals.sum(axis=1)

# Сортируем по общему количеству медалей
pivot_medals = pivot_medals.sort_values('Total_Medals', ascending=False) # по убыванию сортировка

print("Страны,завоевавшие медали:")
print(pivot_medals[::])
print()
