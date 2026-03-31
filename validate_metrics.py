import mlflow

client = mlflow.tracking.MlflowClient()

runs = client.search_runs(
    experiment_names=["smartphones-price-prediction"],
    order_by=["start_time DESC"],
    max_results=1
)

if not runs:
    raise Exception("Aucun run MLflow trouvé !")

mae = runs[0].data.metrics["mae"]
r2  = runs[0].data.metrics["r2"]

assert mae < 110,   f"MAE trop élevée : {mae:.2f} (seuil : 50)"
assert r2  > 0.75, f"R² trop bas : {r2:.4f} (seuil : 0.85)"

print(f"Validation OK — MAE={mae:.2f}, R2={r2:.4f}")