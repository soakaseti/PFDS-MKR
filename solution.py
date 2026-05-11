"""МКР з Python for Data Science — наскрізний кейс «Метеослужба».

Перед запуском скрипта підніміть СВІЙ Docker-контейнер з MySQL:
    docker pull asterindex/pfds-mkr-g1-02:latest
    docker run -d -p 3306:3306 --name mkr asterindex/pfds-mkr-g1-02:latest
"""

# ====================================================================
# Прізвище, ім'я, по батькові: Боровий Андрій Володимирович
# Група:                       1 (Номер у журналі: 02)
# Дата виконання:              травень 2026
# ====================================================================

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

DB_USER = "student"
DB_PASSWORD = "student"
DB_HOST = "localhost"
DB_PORT = 3306
DB_NAME = "meteo"

PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def load_observations(retries: int = 15, delay: float = 3.0) -> pd.DataFrame:
    """Підключитися до MySQL і завантажити таблицю observations."""
    url = (
        f"mysql+mysqlconnector://{DB_USER}:{DB_PASSWORD}"
        f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )
    engine = create_engine(url)
    for attempt in range(1, retries + 1):
        try:
            df = pd.read_sql("SELECT * FROM observations", engine)
            print(f"Підключено до MySQL з {attempt}-ї спроби. Рядків: {len(df)}")
            return df
        except OperationalError:
            if attempt == retries:
                raise
            print(f"  MySQL ще не готова (спроба {attempt}/{retries})...")
            time.sleep(delay)
    raise RuntimeError("Unreachable")


# ====================================================================
# БЛОК 1. NumPy (15 балів)
# ====================================================================

def block_1_numpy(df_raw: pd.DataFrame) -> None:
    section("БЛОК 1. NumPy")

    # Перетворюємо в numpy масиви для розрахунків
    t = df_raw['temperature_c'].to_numpy()
    rh = df_raw['humidity_pct'].to_numpy()
    ws = df_raw['wind_speed_ms'].to_numpy()

    # 1) Побудувати np.array apparent temperature
    apparent = t - (100 - rh) / 5
    # Виключаємо NaN для пошуку min/max
    valid_app = apparent[~np.isnan(apparent)]
    print(f"1) T_app: len={len(apparent)}, min={np.min(valid_app):.2f}, max={np.max(valid_app):.2f}")

    # 2) Замінити викидні значення на np.nan
    temperature_clean = np.where((t > 60) | (t < -60), np.nan, t)
    wind_clean = np.where(ws > 100, np.nan, ws)

    t_outliers_count = np.sum((t > 60) | (t < -60))
    ws_outliers_count = np.sum(ws > 100)
    print(f"2) Викидів температури замінено: {t_outliers_count}")
    print(f"   Викидів вітру замінено:       {ws_outliers_count}")

    # 3) Порахувати mean / median / std температури ВРУЧНУ
    valid_t = temperature_clean[~np.isnan(temperature_clean)]
    mean_t = np.nansum(valid_t) / len(valid_t)
    median_t = np.nanmedian(valid_t)
    std_t = np.sqrt(np.nansum((valid_t - mean_t) ** 2) / len(valid_t))
    print(f"3) mean={mean_t:.3f}  median={median_t:.3f}  std={std_t:.3f}")

    # 4) Маска: скільки спостережень "морозних" і "жарких"
    n_frost = np.sum(valid_t < 0)
    n_hot = np.sum(valid_t > 30)
    print(f"4) морозних: {n_frost}    жарких: {n_hot}")

    # 5) argmax / argmin температури
    idx_max = np.nanargmax(temperature_clean)
    idx_min = np.nanargmin(temperature_clean)

    row_max = df_raw.iloc[idx_max]
    row_min = df_raw.iloc[idx_min]

    print(f"5) Max temp: {temperature_clean[idx_max]:.1f}°C (ID: {row_max['obs_id']}, Date: {row_max['datetime']})")
    print(f"   Min temp: {temperature_clean[idx_min]:.1f}°C (ID: {row_min['obs_id']}, Date: {row_min['datetime']})")


# ====================================================================
# БЛОК 2. Pandas — очищення (20 балів)
# ====================================================================

def block_2_cleaning(df_raw: pd.DataFrame) -> pd.DataFrame:
    section("БЛОК 2. Pandas — очищення")

    rows_before = len(df_raw)
    df = df_raw.copy()

    # 1) Перевірка типів та статистики (виводимо частину, щоб не смітити в консоль)
    print("1) Інформація про датафрейм:")
    df.info(verbose=False, memory_usage="deep")

    # 2) Перевести datetime у тип datetime та зробити індексом
    df['datetime'] = pd.to_datetime(df['datetime'])
    df.set_index('datetime', inplace=True)

    # 3) Видалити повні дублі рядків
    n_dups = df.duplicated().sum()
    df.drop_duplicates(inplace=True)
    print(f"\n2) drop_duplicates: видалено {n_dups}")

    # 4) Заповнити NaN у humidity_pct медіаною по місяцю в межах міста
    n_missing_rh_before = df['humidity_pct'].isna().sum()
    df['month'] = df.index.month
    df['humidity_pct'] = df.groupby(['city', 'month'])['humidity_pct'].transform(lambda s: s.fillna(s.median()))
    df.drop(columns=['month'], inplace=True)  # Прибираємо допоміжну колонку
    n_filled = n_missing_rh_before - df['humidity_pct'].isna().sum()
    print(f"3) Заповнено NaN humidity_pct: {n_filled}")

    # 5) Прибрати фізичні викиди
    rows_before_outliers = len(df)

    # Маска для температури
    valid_temp = (df['temperature_c'] >= -60) & (df['temperature_c'] <= 60)
    # Маска для вітру (NaN дозволяємо, інше в межах 0-60)
    valid_wind = df['wind_speed_ms'].isna() | ((df['wind_speed_ms'] >= 0) & (df['wind_speed_ms'] <= 60))

    df = df[valid_temp & valid_wind]
    n_outliers = rows_before_outliers - len(df)
    print(f"4) Видалено фізичних викидів (повних рядків): {n_outliers}")

    # 6) Звіт очищення
    print(f"\n   Звіт: {rows_before} → {len(df)} рядків")

    return df


# ====================================================================
# БЛОК 3. Pandas — аналітика (30 балів)
# ====================================================================

def block_3_analytics(df: pd.DataFrame) -> dict:
    section("БЛОК 3. Pandas — аналітика")

    # 1) Середня температура по містах
    by_city_temp = df.groupby('city')['temperature_c'].mean().sort_values()
    print("1) Середня T по містах:")
    print(by_city_temp.round(2).to_string())

    # 2) Сумарні опади по містах
    by_city_precip = df.groupby('city')['precipitation_mm'].sum().sort_values(ascending=False)
    print("\n2) Сумарні опади по містах:")
    print(by_city_precip.round(1).to_string())

    # 3) Місячна середня температура (resample)
    try:
        monthly_mean = df.resample('ME')['temperature_c'].mean()
    except ValueError:
        monthly_mean = df.resample('M')['temperature_c'].mean()  # Для старіших версій pandas

    print(f"\n3) Місячна середня T ({len(monthly_mean)} точок):")
    print(monthly_mean.round(2).to_string())

    # 4) Pivot: місто × місяць
    pivot = df.pivot_table(values='temperature_c', index='city', columns=df.index.month, aggfunc='mean')
    print("\n4) Pivot місто × місяць:")
    print(pivot.round(1).to_string())

    # 5) Кількість днів з опадами > 5 мм
    # Спочатку денні суми
    daily_precip = df.groupby(['city', df.index.date])['precipitation_mm'].sum()
    # Потім рахуємо, де сума > 5
    rainy_days = daily_precip[daily_precip > 5].groupby('city').count().sort_values(ascending=False)
    print("\n5) Дні з опадами > 5 мм:")
    print(rainy_days.to_string())

    # 6) Знайти аномальний місяць
    # Норма по кожному з 12 місяців за весь період
    monthly_normals = df.groupby(df.index.month)['temperature_c'].mean()

    # Фактична середня температура кожного конкретного (рік, місяць)
    actual_monthly = df.groupby([df.index.year, df.index.month])['temperature_c'].mean()

    max_dev = 0
    anomaly_month = None

    for (year, month), temp in actual_monthly.items():
        normal = monthly_normals[month]
        dev = temp - normal
        if abs(dev) > abs(max_dev):
            max_dev = dev
            anomaly_month = f"{year}-{month:02d}"

    print(f"\n6) Аномальний місяць: {anomaly_month}  відхилення = {max_dev:+.2f}°C")

    return {
        "by_city_temp": by_city_temp,
        "by_city_precip": by_city_precip,
        "monthly_mean": monthly_mean,
        "pivot": pivot,
    }


# ====================================================================
# БЛОК 4. Matplotlib + інтерпретація (35 балів)
# ====================================================================

def block_4_plots(df: pd.DataFrame, analytics: dict) -> None:
    section("БЛОК 4. Matplotlib")

    # Обираємо 3 міста для графіка
    cities = df['city'].unique()
    target_cities = cities[:3] if len(cities) >= 3 else cities

    # Графік 1: line
    fig, ax = plt.subplots(figsize=(11, 5))
    for city in target_cities:
        city_data = df[df['city'] == city]
        try:
            monthly_city = city_data.resample('ME')['temperature_c'].mean()
        except ValueError:
            monthly_city = city_data.resample('M')['temperature_c'].mean()
        ax.plot(monthly_city.index, monthly_city.values, marker='o', label=city)

    ax.set_title("Місячна динаміка температури")
    ax.set_xlabel("Дата")
    ax.set_ylabel("Середня температура (°C)")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.7)
    fig.savefig(PLOTS_DIR / "01_monthly_temperature_lines.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 2: bar
    fig, ax = plt.subplots(figsize=(8, 5))
    precip = analytics['by_city_precip']
    ax.bar(precip.index, precip.values, color='skyblue', edgecolor='black')
    ax.set_title("Сумарні опади по містах")
    ax.set_xlabel("Місто")
    ax.set_ylabel("Опади (мм)")
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    fig.autofmt_xdate()
    fig.savefig(PLOTS_DIR / "02_precipitation_by_city.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 3: hist
    fig, ax = plt.subplots(figsize=(9, 5))
    temp_data = df['temperature_c'].dropna()
    ax.hist(temp_data, bins=40, color='lightgreen', edgecolor='black')

    mean_val = temp_data.mean()
    median_val = temp_data.median()
    ax.axvline(mean_val, color='red', linestyle='dashed', linewidth=2, label=f'Mean ({mean_val:.1f}°C)')
    ax.axvline(median_val, color='blue', linestyle='solid', linewidth=2, label=f'Median ({median_val:.1f}°C)')

    ax.set_title("Розподіл температур")
    ax.set_xlabel("Температура (°C)")
    ax.set_ylabel("Частота")
    ax.legend()
    fig.savefig(PLOTS_DIR / "03_temperature_histogram.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 4: heatmap
    fig, ax = plt.subplots(figsize=(11, 5))
    pivot = analytics['Map_Pivot'] if 'Map_Pivot' in analytics else analytics['pivot']
    cax = ax.imshow(pivot.values, cmap='coolwarm', aspect='auto')

    fig.colorbar(cax, ax=ax, label="Температура (°C)")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticklabels(pivot.index)
    ax.set_title("Теплова карта середньої температури (Місто х Місяць)")
    ax.set_xlabel("Місяць")
    ax.set_ylabel("Місто")

    # Додаємо текстові значення у клітинки
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.iloc[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", color="black" if -5 < val < 20 else "white")

    fig.savefig(PLOTS_DIR / "04_city_month_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"4 графіки збережені в {PLOTS_DIR}/")


# ====================================================================

def main() -> None:
    df_raw = load_observations()
    print(f"Завантажено: shape={df_raw.shape}")

    block_1_numpy(df_raw)
    df_clean = block_2_cleaning(df_raw)
    analytics = block_3_analytics(df_clean)
    block_4_plots(df_clean, analytics)


if __name__ == "__main__":
    main()

"""
ВИСНОВКИ (5–8 речень).

ВИСНОВКИ:
За результатами аналізу даних метеоспостережень, найтеплішим містом виявилося Дніпро із середньою температурою 12.49 °C. Найхолоднішим містом стала Одеса з показником 8.16 °C. Аналіз виявив яскраво виражений аномальний місяць — серпень 2023 року (2023-08), під час якого зафіксовано хвилю нетипової спеки з відхиленням температури від багаторічної норми на +3.89 °C. Саме в цей період, 9 серпня 2023 року, було зафіксовано абсолютний максимум температури: 37.5 °C.

Щодо опадів, найбільш вологим містом став Харків: там випало найбільше опадів (664.2 мм) та зафіксовано найбільше днів з інтенсивними дощами понад 5 мм (38 днів). Найменше опадів отримало місто Дніпро (224.6 мм, лише 8 днів з опадами > 5 мм).

Практичні рекомендації: > 1. Логістичні центри, що потребують потужних систем охолодження, найефективніше (з точки зору економії електроенергії) розміщувати в Одесі (найнижча середня температура 8.16 °C).
2. При проєктуванні відкритих складських приміщень у місті Харків слід закладати підвищені вимоги до дренажних та зливових систем через найбільшу кількість інтенсивних опадів (38 днів > 5 мм).
