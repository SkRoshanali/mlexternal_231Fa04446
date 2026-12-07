from prefect import flow, task

from tasks import (
    validate_data_task,
    feature_store_task,
    train_model_task,
    evaluate_model_task,
)


@task(name="Validate datasets", retries=1, retry_delay_seconds=2)
def validate_data():
    return validate_data_task()


@task(name="Generate feature store")
def generate_features():
    return feature_store_task()


@task(name="Train and register model")
def train_model():
    return train_model_task()


@task(name="Evaluate locked test datasets")
def evaluate_model():
    return evaluate_model_task()


@flow(name="Thermal Excursion MLOps Pipeline")
def thermal_excursion_pipeline():
    print("Starting Thermal Excursion MLOps Pipeline")

    validate_data()
    generate_features()
    train_model()
    evaluate_model()

    print("Pipeline completed successfully.")


if __name__ == "__main__":
    thermal_excursion_pipeline()