from sklearn.metrics import accuracy_score, classification_report

from core.model import Model


class Trainer:
    def __init__(self, model: Model):
        self.model = model
        self.predictions = None

    def run(self):
        self.model.run()

    def predict(self, texts):

        if not self.model.has_been_run:
            raise ValueError("Please run the model first")

        texts = [texts] if isinstance(texts, str) else texts

        self.predictions = self.model.predict(texts)

        return self.predictions

    def save(self):
        return self.model.save_model()

    def create_report(self):

        if self.predictions is None or not self.model.has_been_run:
            raise ValueError("Please run the model first")

        print("--- Model Evaluation ---")
        print(f"Accuracy: {accuracy_score(self.model.y_test, self.predictions):.2%}\n")
        print("Classification Report:")
        print(classification_report(self.model.y_test, self.predictions))