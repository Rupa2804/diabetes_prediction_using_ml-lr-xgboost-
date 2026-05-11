import pandas as pd
import numpy as np
import os

print("Starting test...")
try:
    print(f"Pandas version: {pd.__version__}")
    print(f"Numpy version: {np.__version__}")
    
    with open("test_output.txt", "w") as f:
        f.write("Test successful")
    print("Wrote test_output.txt")
    
    if os.path.exists("brfss.csv"):
        print("brfss.csv found")
        # Read 10000 rows to get a good sample
        df = pd.read_csv("brfss.csv", nrows=10000, encoding='latin-1')
        with open("debug_values.txt", "w") as f:
            f.write(f"cholchk:\n{df['cholchk'].value_counts()}\n\n")
            f.write(f"income2:\n{df['income2'].value_counts()}\n\n")
        print(f"Values written to debug_values.txt")
    else:
        print("brfss.csv NOT found")
        
except Exception as e:
    print(f"Error: {e}")
