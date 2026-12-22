from src.preprocessing import run_preprocessing
from src.feature_engineering import run_feature_engineering
from src.data_split import run_data_split
from src.window_generator import run_window_generator
from src.train_models import run_training


def main():

    run_preprocessing()

    run_feature_engineering()

    run_data_split()

    run_window_generator()

    run_training()


if __name__ == "__main__":
    main()