import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # pyright: ignore[reportMissingModuleSource]
matplotlib.use("svg")
import matplotlib.pyplot as plt  # pyright: ignore[reportMissingModuleSource]
import xml.etree.ElementTree as ET

fig, ax = plt.subplots()
ax.set_title("bad char")
fig.savefig("out.svg")
ET.parse("out.svg")
print("valid")