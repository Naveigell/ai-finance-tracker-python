import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier

from core.model import Model
from core.parsers.token import TokenParser


class NeuralNetworkModel(Model):
    def __init__(self, dataset, seed, token_parser: TokenParser):
        super(NeuralNetworkModel, self).__init__(dataset, seed, token_parser)

        self.x_test_tfidf = None
        self.x_train_tfidf = None
        self.x_test_scaled = None
        self.x_train_scaled = None
        self.model = None
        self.vectorizer = None

    def prepare(self):
        self.x_train = self.x_train.apply(lambda text: self.token_parser.parse(text))
        self.x_test = self.x_test.apply(lambda text: self.token_parser.parse(text))

        self.vectorizer = TfidfVectorizer(max_features=2500)
        self.x_train_tfidf = self.vectorizer.fit_transform(self.x_train)
        self.x_test_tfidf = self.vectorizer.transform(self.x_test)

    def load_model(self):
        self.model = MLPClassifier(
            random_state=self.seed,
            max_iter=200,
            hidden_layer_sizes=(64, 32),
            activation='relu',
            solver='adam',
        )

    def get_predicted_x(self):
        return self.x_test_tfidf

    def train(self):
        self.model.fit(self.x_train_tfidf, self.y_train)

    def predict(self, texts):
        return self.model.predict(texts)

    def export_artifacts(self, model_path: str = 'model.pkl', vectorizer_path: str = 'vectorizer.pkl'):
        if not self.has_been_run:
            raise ValueError("Please run the model first before exporting artifacts")

        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)

        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)

        print(f"Model exported to {model_path}")
        print(f"Vectorizer exported to {vectorizer_path}")

    def load_from_disk(self, model_path: str = 'model.pkl', vectorizer_path: str = 'vectorizer.pkl'):
        if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
            return False

        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)

        with open(vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)

        self.has_been_run = True
        print(f"Model loaded from {model_path}")
        print(f"Vectorizer loaded from {vectorizer_path}")
        return True