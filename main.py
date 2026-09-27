import os
from dotenv import load_dotenv

from utils import warning

warning.hide()

import pandas as pd

from core.parsers.token import TokenParser
from modules.google_drive import GoogleDrive
from trainer.models.svm import SVMModel
from trainer.trainer import Trainer
from utils.args import Args

load_dotenv()

DATASET_PATH = os.getenv("DATASET_PATH", "dataset")

class Main:
    def train(self):
        data = pd.read_json(os.path.join(DATASET_PATH, "dataset.jsonl"), lines=True)

        masking = ['<DATE>', '<AMOUNT>']

        token_parser = TokenParser(masking=masking)

        pkl_paths  = []
        json_paths = []

        for seed in Args.objects.seeds:
            print(f"Using seed : {seed}")
            model = SVMModel(data, seed, token_parser)

            trainer = Trainer(model=model)
            trainer.run()

            trainer.predict(model.get_predicted_x())
            trainer.create_report()

            pkl_path, json_path = trainer.save()

            pkl_paths.append(pkl_path)
            json_paths.append(json_path)

        return pkl_paths, json_paths

if __name__ == "__main__":
    Args.parse()

    main = Main()
    pkl_paths, json_paths = main.train()

    google_drive = GoogleDrive('AI Finance Tracker Project')
    google_drive.setup()
    google_drive.add_files(pkl_paths)
    google_drive.add_files(json_paths)
    google_drive.upload()