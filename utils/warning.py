import os
import sys
import warnings

warnings.filterwarnings('ignore', message='.*urllib3 v2 only supports OpenSSL.*')
os.environ['PYTHONWARNINGS'] = 'ignore::urllib3.exceptions.NotOpenSSLWarning'


def hide():
    import urllib3

    warnings.filterwarnings('ignore')
    warnings.filterwarnings('ignore', category=FutureWarning)
    warnings.filterwarnings('ignore', category=UserWarning)
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    warnings.filterwarnings('ignore', category=RuntimeWarning)

    warnings.filterwarnings("ignore", module="urllib3")
    warnings.filterwarnings("ignore", category=FutureWarning, module="google.*")

    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

