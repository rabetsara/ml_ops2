import mlflow

client = mlflow.tracking.MlflowClient()

# Cibler uniquement les versions pas encore promues
versions = client.get_latest_versions(
    "smartphones_price_model",
    stages=["None"]
)

if not versions:
    raise Exception("Aucune version en attente de promotion !")

latest = versions[-1].version

client.transition_model_version_stage(
    name="smartphones_price_model",
    version=latest,
    stage="Production"
)

print(f"Modèle v{latest} promu en Production ✅")