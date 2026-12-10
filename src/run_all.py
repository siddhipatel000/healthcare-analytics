"""Run the whole pipeline: data -> database + SQL -> analysis -> ML models -> forecasts -> dashboard."""
import runpy
from pathlib import Path

HERE = Path(__file__).parent
for step in ["generate_data", "build_db", "analysis", "ml_models", "forecast_staffing", "dashboard"]:
    print(f"\n=== {step} ===")
    runpy.run_path(str(HERE / f"{step}.py"), run_name="__main__")
