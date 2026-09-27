import json
import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from core.model import Model
from core.parsers.token import TokenParser


class SVMModel(Model):

    def __init__(self, dataset, seed, token_parser: TokenParser):
        super(SVMModel, self).__init__(dataset, seed, token_parser)

        self.text_clf = None

    def prepare(self):
        self.x_train = self.x_train.apply(lambda text: self.token_parser.parse(text))
        self.x_test = self.x_test.apply(lambda text: self.token_parser.parse(text))

    def load_model(self):
        self.text_clf = Pipeline([
            ('tfidf', TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=5000,
            )),
            ('svm', LinearSVC(
                C=1.0,
                random_state=self.seed
            ))
        ])

    def save_model(self):
        tfidf = self.text_clf.named_steps["tfidf"]
        svm   = self.text_clf.named_steps["svm"]

        model_name = svm.__class__.__name__

        output_directory = 'models/svm'

        os.makedirs('models/svm', exist_ok=True)

        pkl_path = os.path.join(
            output_directory,
            f"{model_name}_model.pkl",
        )

        with open(pkl_path, "wb") as f:
            pickle.dump(self.text_clf, f)

        model_data = {
            "version": "1.0.0",
            "model": {
                "type": "LinearSVC",
                "C": svm.C,
                "coef": svm.coef_.tolist(),
                "intercept": svm.intercept_.tolist(),
                "classes": svm.classes_.tolist(),
                "n_features": int(svm.n_features_in_),
                "class_weight": svm.class_weight,
                "fit_intercept": svm.fit_intercept,
                "multi_class": svm.multi_class,
            },
            "tfidf": {
                "type": "TfidfVectorizer",
                "vocabulary": tfidf.vocabulary_,
                "idf": tfidf.idf_.tolist(),
                "ngram_range": list(tfidf.ngram_range),
                "max_features": tfidf.max_features,
                "lowercase": tfidf.lowercase,
                "norm": tfidf.norm,
                "sublinear_tf": tfidf.sublinear_tf,
                "use_idf": tfidf.use_idf,
                "smooth_idf": tfidf.smooth_idf,
                "binary": tfidf.binary,
                "dtype": str(tfidf.dtype),
            },
            "preprocessing": {
                "token_parser": self.token_parser.__class__.__name__,
            },
            "training": {
                "seed": self.seed,
                "train_samples": len(self.x_train),
                "test_samples": len(self.x_test),
            }
        }

        json_path = os.path.join(output_directory, f"{model_name}_model.json")

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(model_data, f, ensure_ascii=False, indent=2, default=self.convert_numpy)

        print(f"Model saved to: {pkl_path}")
        print(f"Mobile model saved to: {json_path}")

        return pkl_path, json_path

    @staticmethod
    def convert_numpy(obj):
        if hasattr(obj, "tolist"):
            return obj.tolist()

        if hasattr(obj, "item"):
            return obj.item()

        raise TypeError(f"Object of type {type(obj).__name__} " "is not JSON serializable")

    def train(self):
        self.text_clf.fit(self.x_train, self.y_train)

    def predict(self, texts):
        return self.text_clf.predict(texts)