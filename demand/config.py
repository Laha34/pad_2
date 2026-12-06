"""Спільна конфігурація проєкту."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
ARTIFACTS_PATH = MODELS_DIR / "artifacts.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42

# Горизонт прогнозу (днів). Як у змаганні Kaggle Store Sales: 16 днів.
HORIZON = 16

# Лаги ОБОВ'ЯЗКОВО >= HORIZON: при прямому (direct) прогнозуванні на H днів
# уперед ми знаємо продажі лише до дня відсічки, тому лаг менший за H був би
# витоком майбутнього (data leakage). 364 = 52 тижні (той самий день тижня торік).
LAGS = [16, 21, 28, 35, 42, 364]
ROLL_WINDOWS = [7, 14, 28]

# Дні тижня сезонного наївного бейзлайну: середнє продажів у ті самі дні тижня
SNAIVE_LAGS = [21, 28, 35]

HOLIDAY_TYPES = {"Holiday", "Transfer", "Additional", "Bridge"}

CATEGORICAL = ["store_nbr", "family"]
