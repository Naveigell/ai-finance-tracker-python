from sklearn.model_selection import train_test_split

from core.parsers.token import TokenParser


class Model:
    def __init__(self, dataset, seed, token_parser: TokenParser):
        self.dataset = dataset
        self.token_parser = token_parser

        self.seed = seed

        self.x_train = None
        self.x_test = None
        self.x_val = None
        self.y_val = None
        self.y_train = None
        self.y_test = None

        self.has_been_run = False
        self.load_from_trained_model = False

    def run(self):
        self.split_dataset()
        self.prepare()
        self.load_model()
        self.train()

        self.has_been_run = True

    def split_dataset(self):
        self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(
            self.dataset['text'], self.dataset['label'], test_size=0.2, random_state=self.seed, stratify=self.dataset['label'],
        )

    def load_from_trained_model(self):
        self.load_from_trained_model = True

    def get_predicted_x(self):
        return self.x_test

    def predict(self, texts: list[str]):
        raise NotImplementedError

    def train(self):
        raise NotImplementedError

    def load_model(self):
        raise NotImplementedError

    def prepare(self):
        raise NotImplementedError

    def save_model(self):
        raise NotImplementedError