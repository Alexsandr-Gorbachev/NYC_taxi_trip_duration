"""
Helper functions for NYC Taxi Trip Duration prediction.
Contains only essential utility functions for feature engineering and data processing.
"""

import numpy as np
import pandas as pd
from math import radians, cos, sin, asin, sqrt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the Haversine distance between two points on Earth.
    Vectorized implementation for pandas Series.
    """
    # Convert decimal degrees to radians using numpy (vectorized)
    lat1, lon1, lat2, lon2 = np.radians(lat1), np.radians(lon1), np.radians(lat2), np.radians(lon2)
    
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    
    # Earth radius in kilometers
    r = 6371
    return c * r


def manhattan_distance(lat1, lon1, lat2, lon2):
    """
    Calculate Manhattan distance on Earth's surface.
    Vectorized implementation for pandas Series.
    """
    # Approximate conversion: 1 degree ≈ 111 km
    lat_distance = np.abs(lat2 - lat1) * 111
    lon_distance = np.abs(lon2 - lon1) * 111 * np.cos(np.radians((lat1 + lat2) / 2))
    return lat_distance + lon_distance


def add_datetime_features(df, datetime_col='pickup_datetime'):
    """
    Extract and add datetime-based features from a datetime column.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe
    datetime_col : str
        Name of the datetime column
    
    Returns:
    --------
    pandas.DataFrame
        Dataframe with added features
    
    Explanation:
    Temporal features are critical for taxi duration prediction because:
    - Hour of day affects traffic patterns (rush hour vs night)
    - Day of week shows weekly patterns (weekdays vs weekends)
    - Month captures seasonal variations (weather, holidays)
    - Cyclical encoding (sin/cos) preserves circular nature of time
    """
    df = df.copy()
    
    # Convert to datetime if needed
    if not pd.api.types.is_datetime64_any_dtype(df[datetime_col]):
        df[datetime_col] = pd.to_datetime(df[datetime_col])
    
    # Extract basic features
    df['hour'] = df[datetime_col].dt.hour
    df['day_of_week'] = df[datetime_col].dt.dayofweek
    df['month'] = df[datetime_col].dt.month
    df['day_of_month'] = df[datetime_col].dt.day
    df['minute'] = df[datetime_col].dt.minute
    
    # Create time period feature (morning, afternoon, evening, night)
    def categorize_time_period(hour):
        if 6 <= hour < 12:
            return 0  # Morning
        elif 12 <= hour < 17:
            return 1  # Afternoon
        elif 17 <= hour < 22:
            return 2  # Evening
        else:
            return 3  # Night
    
    df['time_period'] = df['hour'].apply(categorize_time_period)
    
    # Cyclical encoding for hour (24-hour cycle)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    
    # Cyclical encoding for day of week (7-day cycle)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # Cyclical encoding for month (12-month cycle)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    return df


def add_distance_features(df):
    """
    Add distance-based features using Haversine and Manhattan distances.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe with latitude/longitude columns
    
    Returns:
    --------
    pandas.DataFrame
        Dataframe with added distance features
    
    Explanation:
    Distance features are the most important predictors because:
    - Direct distance (Haversine) correlates with actual trip duration
    - Manhattan distance better represents city street layout
    - Both provide complementary information about trip complexity
    """
    df = df.copy()
    
    # Calculate Haversine distance (great-circle distance)
    df['haversine_distance'] = haversine_distance(
        df['pickup_latitude'],
        df['pickup_longitude'],
        df['dropoff_latitude'],
        df['dropoff_longitude']
    )
    
    # Calculate Manhattan distance
    df['manhattan_distance'] = manhattan_distance(
        df['pickup_latitude'],
        df['pickup_longitude'],
        df['dropoff_latitude'],
        df['dropoff_longitude']
    )
    
    # Calculate ratio (shows how "direct" the route might be)
    df['distance_ratio'] = (df['manhattan_distance'] + 1e-5) / (df['haversine_distance'] + 1e-5)
    
    return df


def add_location_features(df):
    """
    Add location-based features (geographic quadrants).
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe with latitude/longitude columns
    
    Returns:
    --------
    pandas.DataFrame
        Dataframe with added location features
    
    Explanation:
    NYC location features help model learn regional patterns:
    - Different neighborhoods have different traffic patterns
    - Manhattan vs outer boroughs have different infrastructure
    - Clustering locations captures neighborhood characteristics
    """
    df = df.copy()
    
    # NYC approximate bounds
    min_lat, max_lat = 40.5, 40.9
    min_lon, max_lon = -74.3, -73.7
    
    # Create quadrants
    lat_mid = (min_lat + max_lat) / 2
    lon_mid = (min_lon + max_lon) / 2
    
    df['pickup_quadrant'] = (
        (df['pickup_latitude'] > lat_mid).astype(int) * 2 +
        (df['pickup_longitude'] > lon_mid).astype(int)
    )
    
    df['dropoff_quadrant'] = (
        (df['dropoff_latitude'] > lat_mid).astype(int) * 2 +
        (df['dropoff_longitude'] > lon_mid).astype(int)
    )
    
    # Is same quadrant
    df['same_quadrant'] = (df['pickup_quadrant'] == df['dropoff_quadrant']).astype(int)
    
    return df


def remove_outliers(df, target_col='trip_duration', method='iqr', threshold=1.5):
    """
    Remove outliers from the dataset using IQR method.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe
    target_col : str
        Column to use for outlier detection
    method : str
        Method for outlier detection ('iqr' or 'zscore')
    threshold : float
        IQR multiplier or z-score threshold
    
    Returns:
    --------
    pandas.DataFrame
        Dataframe with outliers removed
    
    Explanation:
    Removing outliers is important because:
    - Taxi duration has extreme values (very long rides, data errors)
    - Outliers can dominate regression models and inflate errors
    - For trip duration, we focus on typical rides (most of the distribution)
    - IQR method is robust and interpretable
    """
    df = df.copy()
    
    if method == 'iqr':
        Q1 = df[target_col].quantile(0.25)
        Q3 = df[target_col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        mask = (df[target_col] >= lower_bound) & (df[target_col] <= upper_bound)
        
    elif method == 'zscore':
        z_scores = np.abs((df[target_col] - df[target_col].mean()) / df[target_col].std())
        mask = z_scores < threshold
    
    return df[mask]


def create_lag_features(df, col, lags=[1, 2, 3, 6, 12]):
    """
    Create lag features for time series data.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe (should be time-indexed and sorted)
    col : str
        Column to create lags for
    lags : list
        List of lag values to create
    
    Returns:
    --------
    pandas.DataFrame
        Dataframe with lag features
    
    Explanation:
    Lag features capture temporal dependencies by including previous values.
    For taxi data, this helps model learn time series patterns.
    """
    df = df.copy()
    
    for lag in lags:
        df[f'{col}_lag_{lag}'] = df[col].shift(lag)
    
    return df


def encode_categorical(df, categorical_cols, method='onehot'):
    """
    Encode categorical variables.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe
    categorical_cols : list
        List of categorical column names
    method : str
        Encoding method ('onehot', 'label')
    
    Returns:
    --------
    pandas.DataFrame
        Dataframe with encoded categorical variables
    
    Explanation:
    Categorical encoding converts text/category variables to numeric form.
    One-hot encoding creates binary columns for each category (useful for trees).
    """
    df = df.copy()
    
    if method == 'onehot':
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    return df

def filter_nyc_coordinates(df, df_name='DataFrame'):
    """
    Удаляет координаты вне границ NYC.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Датафрейм с координатами
    df_name : str
        Название датафрейма для вывода
    
    Returns:
    --------
    pandas.DataFrame
        Отфильтрованный датафрейм
    """
    nyc_bounds_lat = (40.5, 40.9)
    nyc_bounds_lon = (-74.3, -73.7)
    
    before_count = len(df)
    
    valid_mask = (
        (df['pickup_latitude'] >= nyc_bounds_lat[0]) & 
        (df['pickup_latitude'] <= nyc_bounds_lat[1]) &
        (df['pickup_longitude'] >= nyc_bounds_lon[0]) & 
        (df['pickup_longitude'] <= nyc_bounds_lon[1]) &
        (df['dropoff_latitude'] >= nyc_bounds_lat[0]) & 
        (df['dropoff_latitude'] <= nyc_bounds_lat[1]) &
        (df['dropoff_longitude'] >= nyc_bounds_lon[0]) & 
        (df['dropoff_longitude'] <= nyc_bounds_lon[1])
    )
    
    removed_coords = (~valid_mask).sum()
    df_filtered = df[valid_mask]
    
    print(f"После удаления координат вне NYC ({df_name}): {len(df_filtered):,} (удалено {removed_coords:,} строк, {removed_coords/before_count*100:.2f}%)")
    
    return df_filtered

def filter_zero_passengers(df, df_name='DataFrame'):
    """
    Удаляет строки с passenger_count = 0.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Датафрейм с колонкой passenger_count
    df_name : str
        Название датафрейма для вывода
    
    Returns:
    --------
    pandas.DataFrame
        Отфильтрованный датафрейм
    """
    removed = (df['passenger_count'] == 0).sum()
    df_filtered = df[df['passenger_count'] > 0]
    
    print(f"После удаления passenger_count=0 ({df_name}): {len(df_filtered):,} (удалено {removed:,} строк, {removed/(len(df_filtered)+removed)*100:.2f}%)")
    
    return df_filtered

def check_data_quality(df):
    """
    Проверяет качество данных: координаты, пассажиры, vendor, временной период.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Датафрейм с данными поездок
    """
    
    print("="*70)
    print("ПРОВЕРКА КАЧЕСТВА ДАННЫХ")
    print("="*70)
    
    # ===== КООРДИНАТЫ =====
    nyc_bounds = {'lat': (40.5, 40.9), 'lon': (-74.3, -73.7)}
    
    print(f"\n🗺️ КООРДИНАТЫ:")
    print(f"\n  Pickup (начало):")
    print(f"    Широта:  {df['pickup_latitude'].min():.4f} - {df['pickup_latitude'].max():.4f}")
    print(f"    Долгота: {df['pickup_longitude'].min():.4f} - {df['pickup_longitude'].max():.4f}")
    
    print(f"\n  Dropoff (конец):")
    print(f"    Широта:  {df['dropoff_latitude'].min():.4f} - {df['dropoff_latitude'].max():.4f}")
    print(f"    Долгота: {df['dropoff_longitude'].min():.4f} - {df['dropoff_longitude'].max():.4f}")
    
    print(f"\n  📌 NYC границы (эталон):")
    print(f"    Широта:  {nyc_bounds['lat'][0]} - {nyc_bounds['lat'][1]}")
    print(f"    Долгота: {nyc_bounds['lon'][0]} - {nyc_bounds['lon'][1]}")
    
    # Проверка выбросов
    invalid_coords = (
        (df['pickup_latitude'] < nyc_bounds['lat'][0]) | (df['pickup_latitude'] > nyc_bounds['lat'][1]) |
        (df['pickup_longitude'] < nyc_bounds['lon'][0]) | (df['pickup_longitude'] > nyc_bounds['lon'][1]) |
        (df['dropoff_latitude'] < nyc_bounds['lat'][0]) | (df['dropoff_latitude'] > nyc_bounds['lat'][1]) |
        (df['dropoff_longitude'] < nyc_bounds['lon'][0]) | (df['dropoff_longitude'] > nyc_bounds['lon'][1])
    )
    invalid_pct = invalid_coords.sum() / len(df) * 100
    
    print(f"\n  ⚠️ Вне границ NYC: {invalid_coords.sum():,} ({invalid_pct:.2f}%)")
    if invalid_coords.sum() > 0:
        print(f"     → Рекомендация: удалить эти записи")
    
    # ===== ПАССАЖИРЫ =====
    print(f"\n👥 ПАССАЖИРЫ:")
    print(df['passenger_count'].value_counts().sort_index().to_string())
    print(f"\n  Медиана: {df['passenger_count'].median():.0f}")
    print(f"  Макс:    {df['passenger_count'].max():.0f}")
    
    zero_passengers = (df['passenger_count'] == 0).sum()
    extreme_passengers = (df['passenger_count'] > 6).sum()
    
    if zero_passengers > 0:
        print(f"  ⚠️ С 0 пассажиров: {zero_passengers:,} ({zero_passengers/len(df)*100:.2f}%) → удалить")
    if extreme_passengers > 0:
        print(f"  ⚠️ С >6 пассажиров: {extreme_passengers:,} ({extreme_passengers/len(df)*100:.2f}%) → проверить")
    
    # ===== VENDOR =====
    print(f"\n🚕 ТИПЫ ТАКСИ (vendor_id):")
    print(df['vendor_id'].value_counts().to_string())
    
    # ===== ВРЕМЯ =====
    df_temp = df.copy()
    df_temp['pickup_datetime'] = pd.to_datetime(df_temp['pickup_datetime'])
    
    period_days = (df_temp['pickup_datetime'].max() - df_temp['pickup_datetime'].min()).days
    
    print(f"\n⏰ ВРЕМЕННОЙ ПЕРИОД:")
    print(f"  Начало: {df_temp['pickup_datetime'].min()}")
    print(f"  Конец:  {df_temp['pickup_datetime'].max()}")
    print(f"  Период: {period_days} дней ({period_days/30:.1f} месяцев)")
    
    print("\n" + "="*70)
    
def analyze_target(df, target_col='trip_duration'):
    """
    Анализирует распределение таргета (длительность поездки).
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Датафрейм с данными
    target_col : str
        Название колонки с таргетом
    """
    print("="*70)
    print("АНАЛИЗ ТАРГЕТА")
    print("="*70)
    
    target = df[target_col]
    
    print(f"\n⏱️ СТАТИСТИКА ВРЕМЕНИ ПОЕЗДКИ ({target_col}):")
    print(f"  Среднее:    {target.mean()/60:8.1f} мин ({target.mean():.0f} сек)")
    print(f"  Медиана:    {target.median()/60:8.1f} мин ({target.median():.0f} сек)")
    print(f"  Мин:        {target.min()/60:8.2f} мин ({target.min():.0f} сек)")
    print(f"  Макс:       {target.max()/60:8.1f} мин ({target.max():.0f} сек)")
    print(f"  Std:        {target.std()/60:8.1f} мин ({target.std():.0f} сек)")
    print(f"  Асимметрия: {target.skew():8.3f} {'⚠️ Сильная!' if abs(target.skew()) > 1 else '✓'}")
    print(f"  Эксцесс:    {target.kurtosis():8.3f} {'⚠️ Выбросы!' if target.kurtosis() > 3 else ''}")
    
    # Перцентили
    print(f"\n📊 ПЕРЦЕНТИЛИ:")
    for p in [25, 50, 75, 90, 95, 99]:
        val = target.quantile(p/100)
        print(f"  {p:2d}%: {val/60:7.1f} мин ({val:.0f} сек)")
    
    print("\n" + "="*70)
    
def analyze_distances(df, distance_cols=None):
    """
    Анализирует статистику расстояний (haversine, manhattan и др.).
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Датафрейм с данными
    distance_cols : list or None
        Список колонок с расстояниями. Если None, автоопределение.
    """
    print("="*70)
    print("АНАЛИЗ РАССТОЯНИЙ")
    print("="*70)
    
    # Автоопределение колонок с расстояниями
    if distance_cols is None:
        distance_cols = [col for col in df.columns if 'distance' in col.lower()]
    
    for col in distance_cols:
        data = df[col]
        
        # Определяем иконку и единицу измерения
        if 'ratio' in col.lower():
            icon = '📐'
            unit = ''  # безразмерная величина
        elif 'haversine' in col.lower():
            icon = '🌍'
            unit = ' км'
        elif 'manhattan' in col.lower():
            icon = '🏙️'
            unit = ' км'
        else:
            icon = '📏'
            unit = ' км'
        
        print(f"\n{icon} {col.upper().replace('_', ' ')}:")
        print(f"  Среднее: {data.mean():8.4f}{unit}")
        print(f"  Медиана: {data.median():8.4f}{unit}")
        print(f"  Мин:     {data.min():8.4f}{unit}")
        print(f"  Макс:    {data.max():8.2f}{unit}")
        print(f"  Std:     {data.std():8.4f}{unit}")
        
        # Перцентили
        print(f"  Перцентили: 25%={data.quantile(0.25):.2f} | 75%={data.quantile(0.75):.2f} | 95%={data.quantile(0.95):.2f}")
        
        # Проверка на проблемы
        zero_dist = (data == 0).sum()
        negative_dist = (data < 0).sum()
        
        if zero_dist > 0:
            print(f"  ⚠️ Нулевых значений: {zero_dist:,} ({zero_dist/len(df)*100:.2f}%)")
        if negative_dist > 0:
            print(f"  ⚠️ Отрицательных: {negative_dist:,} ({negative_dist/len(df)*100:.2f}%)")
    
    print("\n" + "="*70)
    
    
def analyze_quadrants(df, quadrant_col='pickup_quadrant', target_col='trip_duration'):
    """
    Анализирует распределение поездок по квадрантам NYC.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Датафрейм с данными поездок
    quadrant_col : str
        Название колонки с квадрантами (по умолчанию 'pickup_quadrant')
    target_col : str
        Название колонки с длительностью (по умолчанию 'trip_duration')
    
    Returns:
    --------
    pandas.DataFrame
        Агрегированная статистика по квадрантам
    """
    # Проверка наличия колонки квадрантов
    if quadrant_col not in df.columns:
        print(f"⚠️ Колонка '{quadrant_col}' не найдена. Добавьте её через add_location_features()")
        return None
    
    print("="*70)
    print("📍 АНАЛИЗ ПО КВАДРАНТАМ NYC")
    print("="*70)
    
    # Названия квадрантов
    quad_names = {
        0: 'SW (Южный Запад)', 
        1: 'SE (Южный Восток)', 
        2: 'NW (Северный Запад)', 
        3: 'NE (Северный Восток)'
    }
    
    # Агрегация
    quad_stats = df.groupby(quadrant_col).agg({
        target_col: ['mean', 'median', 'count', 'std']
    }).round(2)
    
    # Вывод статистики
    for quad in sorted(df[quadrant_col].unique()):
        quad_data = df[df[quadrant_col] == quad]
        count = len(quad_data)
        pct = count / len(df) * 100
        avg_time = quad_data[target_col].mean()
        median_time = quad_data[target_col].median()
        std_time = quad_data[target_col].std()
        
        print(f"\n{quad_names.get(quad, f'Квадрант {quad}')}:")
        print(f"  Поездок:      {count:,} ({pct:.1f}%)")
        print(f"  Среднее:      {avg_time/60:.2f} мин ({avg_time:.0f} сек)")
        print(f"  Медиана:      {median_time/60:.2f} мин ({median_time:.0f} сек)")
        print(f"  Std:          {std_time/60:.2f} мин")
    
    print("\n" + "="*70)
    
    return quad_stats

# Функция для добавления минимальных признаков
def prepare_baseline_features(df):
    """
    Добавляем минимум критичных признаков для baseline.
    ЗАЧЕМ:
    - Модель должна работать с минимумом данных
    - Baseline показывает базовую способность
    """
    df = df.copy()
    
    # Конвертируем время
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
    
#     # РАССТОЯНИЯ - самые важные признаки!
#     df['haversine_distance'] = haversine_distance(
#         df['pickup_latitude'],
#         df['pickup_longitude'],
#         df['dropoff_latitude'],
#         df['dropoff_longitude']
#     )
    
#     df['manhattan_distance'] = (
#         np.abs(df['dropoff_latitude'] - df['pickup_latitude']) +
#         np.abs(df['dropoff_longitude'] - df['pickup_longitude'])
#     )
    
    # БАЗОВЫЕ ВРЕМЕННЫЕ ПРИЗНАКИ
    df['hour'] = df['pickup_datetime'].dt.hour
    df['day_of_week'] = df['pickup_datetime'].dt.dayofweek
    df['month'] = df['pickup_datetime'].dt.month
    
    # ПРОСТЫЕ ПРИЗНАКИ
    df['passenger_count'] = df['passenger_count'].fillna(1)
    df['vendor_id'] = df['vendor_id'].astype(int)
    
    return df


def check_data_quality(X, y, X_test=None):
    """
    Проверяет качество обучающих данных перед обучением модели.
    
    Parameters:
    -----------
    X : pandas.DataFrame
        Матрица признаков для обучения
    y : pandas.Series
        Таргет для обучения
    X_test : pandas.DataFrame, optional
        Матрица признаков для теста (опционально)
    
    Returns:
    --------
    dict
        Словарь с результатами проверки
    """
    import pandas as pd
    import numpy as np
    
    print("="*80)
    print("ПРОВЕРКА КАЧЕСТВА ДАННЫХ")
    print("="*80)
    
    # ===== NaN В X_TRAIN =====
    print(f"\n📊 NaN значения в X_train ({X.shape[1]} признаков):")
    nan_counts = X.isnull().sum()
    
    if nan_counts.sum() == 0:
        print("  ✓ Нет NaN значений")
    else:
        print(nan_counts[nan_counts > 0])
        print(f"  ⚠️ Всего NaN: {nan_counts.sum():,}")
    
    # ===== NaN В Y_TRAIN =====
    print(f"\n🎯 NaN значения в y_train:")
    y_nan_count = y.isnull().sum()
    
    if y_nan_count == 0:
        print("  ✓ Нет NaN значений")
    else:
        print(f"  ⚠️ NaN: {y_nan_count:,}")
    
    # ===== СТАТИСТИКА ТАРГЕТА =====
    print(f"\n📈 СТАТИСТИКА ТАРГЕТА (trip_duration):")
    print(f"  Среднее:     {y.mean():8.0f} сек ({y.mean()/60:6.1f} мин)")
    print(f"  Медиана:     {y.median():8.0f} сек ({y.median()/60:6.1f} мин)")
    print(f"  Std:         {y.std():8.0f} сек ({y.std()/60:6.1f} мин)")
    print(f"  Мин:         {y.min():8.0f} сек ({y.min()/60:6.2f} мин)")
    print(f"  Макс:        {y.max():8.0f} сек ({y.max()/3600:6.1f} часов)")
    print(f"  Q1 (25%):    {y.quantile(0.25):8.0f} сек ({y.quantile(0.25)/60:6.1f} мин)")
    print(f"  Q3 (75%):    {y.quantile(0.75):8.0f} сек ({y.quantile(0.75)/60:6.1f} мин)")
    print(f"  IQR:         {y.quantile(0.75) - y.quantile(0.25):8.0f} сек")
    
    # ===== ИНФО О ПРИЗНАКАХ =====
    print(f"\n🔍 ИНФОРМАЦИЯ О ПРИЗНАКАХ:")
    print(f"  Всего признаков: {X.shape[1]}")
    print(f"  Всего строк:     {X.shape[0]:,}")
    
    # Типы данных
    dtypes = X.dtypes.value_counts()
    for dtype, count in dtypes.items():
        print(f"    {str(dtype):15s}: {count} признаков")
    
    # Дубликаты
    duplicates = X.duplicated().sum()
    if duplicates > 0:
        print(f"\n  ⚠️ Дубликаты: {duplicates:,} строк ({duplicates/len(X)*100:.2f}%)")
    else:
        print(f"\n  ✓ Дубликаты: нет")
    
    # ===== X_TEST (если есть) =====
    if X_test is not None:
        print(f"\n📊 ПРОВЕРКА X_TEST:")
        print(f"  Строк: {X_test.shape[0]:,}")
        print(f"  Столбцов: {X_test.shape[1]}")
        
        # Проверка совпадения признаков
        missing_cols = set(X.columns) - set(X_test.columns)
        extra_cols = set(X_test.columns) - set(X.columns)
        
        if missing_cols:
            print(f"  ⚠️ Признаков в test, но не в train: {missing_cols}")
        if extra_cols:
            print(f"  ⚠️ Признаков в train, но не в test: {extra_cols}")
        
        if not missing_cols and not extra_cols:
            print(f"  ✓ Признаки совпадают с train")
        
        # NaN в test
        test_nan = X_test.isnull().sum()
        if test_nan.sum() > 0:
            print(f"  ⚠️ NaN в test: {test_nan.sum():,}")
        else:
            print(f"  ✓ NaN в test: нет")
    
    # ===== ИТОГ =====
    print(f"\n{'='*80}")
    print("✓ ДАННЫЕ ГОТОВЫ К ОБУЧЕНИЮ" if y_nan_count == 0 and nan_counts.sum() == 0 else "⚠️ ЕСТЬ ПРОБЛЕМЫ С ДАННЫМИ")
    print(f"{'='*80}\n")
    
    return {
        'X_shape': X.shape,
        'y_shape': y.shape,
        'X_nan': nan_counts.sum(),
        'y_nan': y_nan_count,
        'duplicates': duplicates
    }

def add_improved_features(df, fit_kmeans=True, kmeans_model=None):
    """
    Добавляем улучшенные признаки.
    
    ПАРАМЕТРЫ:
    - fit_kmeans: если True, обучаем KMeans на train
    - kmeans_model: если не None, используем обученный KMeans
    
    ПОЧЕМУ ОТДЕЛЬНЫЕ FIT:
    - KMeans требует обучения на train данных
    - На test применяем уже обученный KMeans
    - Это предотвращает утечку информации
    """
    df = df.copy()
    
    # Конвертируем время
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
    
    # ===== РАССТОЯНИЯ =====
    df['haversine_distance'] = haversine_distance(
        df['pickup_latitude'], df['pickup_longitude'],
        df['dropoff_latitude'], df['dropoff_longitude']
    )
    
    df['manhattan_distance'] = (
        np.abs(df['dropoff_latitude'] - df['pickup_latitude']) +
        np.abs(df['dropoff_longitude'] - df['pickup_longitude'])
    )
    
    # Нелинейные расстояния
    df['haversine_distance_squared'] = df['haversine_distance'] ** 2
    df['manhattan_distance_squared'] = df['manhattan_distance'] ** 2
    df['distance_ratio'] = (df['manhattan_distance'] + 1e-5) / (df['haversine_distance'] + 1e-5)
    
    # ===== ФЛАГ НУЛЕВЫХ РАССТОЯНИЙ =====
    df['is_zero_distance'] = (df['haversine_distance'] == 0).astype(int)
    df['is_very_short_trip'] = (df['haversine_distance'] < 0.1).astype(int)  # < 100м
    
    # ===== ВРЕМЕННЫЕ ПРИЗНАКИ =====
    df['hour'] = df['pickup_datetime'].dt.hour
    df['day_of_week'] = df['pickup_datetime'].dt.dayofweek
    df['month'] = df['pickup_datetime'].dt.month
    df['day_of_month'] = df['pickup_datetime'].dt.day
    df['minute'] = df['pickup_datetime'].dt.minute
    
    # Циклические кодирования
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    # Период дня
    def time_period(hour):
        if 6 <= hour < 12: return 0  # Утро
        elif 12 <= hour < 17: return 1  # День
        elif 17 <= hour < 22: return 2  # Вечер
        else: return 3  # Ночь
    
    df['time_period'] = df['hour'].apply(time_period)
    
    # ===== ГЕОГРАФИЧЕСКИЕ ПРИЗНАКИ =====
    df['pickup_lat_rounded'] = (df['pickup_latitude'] * 10).astype(int) / 10
    df['pickup_lon_rounded'] = (df['pickup_longitude'] * 10).astype(int) / 10
    df['dropoff_lat_rounded'] = (df['dropoff_latitude'] * 10).astype(int) / 10
    df['dropoff_lon_rounded'] = (df['dropoff_longitude'] * 10).astype(int) / 10
    
    # ===== K-MEANS КЛАСТЕРИЗАЦИЯ =====
    if fit_kmeans:
        # Обучаем KMeans на координатах пикапа
        pickup_coords = df[['pickup_latitude', 'pickup_longitude']].values
        kmeans_pickup = KMeans(n_clusters=10, random_state=42, n_init=10)
        df['pickup_cluster'] = kmeans_pickup.fit_predict(pickup_coords)
        
        # Обучаем KMeans на координатах дропоффа
        dropoff_coords = df[['dropoff_latitude', 'dropoff_longitude']].values
        kmeans_dropoff = KMeans(n_clusters=10, random_state=42, n_init=10)
        df['dropoff_cluster'] = kmeans_dropoff.fit_predict(dropoff_coords)
        
        # Сохраняем модели для использования на test
        df._kmeans_pickup = kmeans_pickup
        df._kmeans_dropoff = kmeans_dropoff
        
    elif kmeans_model is not None:
        # Применяем уже обученный KMeans
        pickup_coords = df[['pickup_latitude', 'pickup_longitude']].values
        df['pickup_cluster'] = kmeans_model['pickup'].predict(pickup_coords)
        
        dropoff_coords = df[['dropoff_latitude', 'dropoff_longitude']].values
        df['dropoff_cluster'] = kmeans_model['dropoff'].predict(dropoff_coords)
    
    df['same_cluster'] = (df['pickup_cluster'] == df['dropoff_cluster']).astype(int)
    
    # ===== ВЗАИМОДЕЙСТВИЯ =====
    df['distance_hour_interaction'] = df['haversine_distance'] * df['hour']
    df['distance_dow_interaction'] = df['haversine_distance'] * df['day_of_week']
    
    return df