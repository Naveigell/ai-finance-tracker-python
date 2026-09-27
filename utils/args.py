import argparse
import os


class Args:

    objects = {
        "dataset_path": os.getenv("DATASET_PATH", "dataset"),
        "seeds": [42],
    }

    @staticmethod
    def parse():
        def int_list(string):
            if not string.strip():
                return [42]

            return [int(x) for x in string.split(",")]

        args = argparse.ArgumentParser(description='Parameter that will be used for training')

        args.add_argument("--dataset_path", type=str, default=os.getenv("DATASET_PATH", "dataset"), help="Path to the dataset")
        args.add_argument("--seeds", type=int_list, default=[42], help="List of seeds")

        Args.objects = args.parse_args()