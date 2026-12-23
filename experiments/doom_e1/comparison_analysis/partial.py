"""The original interim InJEPA subset of 54 sites."""
import pandas as pd
from pathlib import Path
d=pd.read_csv("reference/paper/injepa/replay/selected90.csv").iloc[:54].copy()
d.site=d.site.str.removeprefix("test_")
d.rename(columns={"hits4096":"hits"})[["site","hit","hits","ms","unique"]].to_csv(Path(__file__).with_name("injepa54.csv"),index=False)
