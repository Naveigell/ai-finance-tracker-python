class File:
    def driver(self):
        raise NotImplementedError

    def download(self):
        raise NotImplementedError

    def upload(self):
        raise NotImplementedError

    def setup(self):
        raise NotImplementedError