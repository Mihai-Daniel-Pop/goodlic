zfrom src.data_loader import DataLoader
from src.preprocessor import DataPreprocessor
from src.model import PredictorAgent


def main():

    loader = DataLoader(ticker="AAPL", start_date="2020-01-01", end_date="2023-12-31")
    raw_data = loader.get_data()

    processor = DataPreprocessor(raw_data)
    processor.add_technical_indicators()
    X, y = processor.prepare_data_for_training()

    agent = PredictorAgent()
    agent.train(X, y)


if __name__ == "__main__":
    main()