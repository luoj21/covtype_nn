import pandas as pd
import time

from ucimlrepo import fetch_ucirepo

def fetch_transform(data_path: str):
    """Extracts covertype data from 
    UCI Machine Learning Repository
    
    Inputs:
        - data_path: Directory to store the data .csv file"""

    # fetch dataset 
    start_time = time.perf_counter()
    covertype = fetch_ucirepo(id=31) 
    elapsed = time.perf_counter() - start_time
    print(f"Extracted data in {elapsed} seconds", "\n")
    
    # data (as pandas dataframes) 
    Features = covertype.data.features 
    targets = covertype.data.targets 

    targets = targets - 1 # lablels now go from 0-6

    raw_data = pd.concat([Features, targets], axis = 1)
    raw_data.to_csv(f'{data_path}/raw/raw.csv', index = False)

    return Features, targets